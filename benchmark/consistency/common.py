"""What every stage's comparison uses alike: verdicts and judging, adding up sums, writing tables and numbers, and the
pieces of the page images. Only general things: anything about what a stage measures belongs to its own module."""
import csv
import glob
import json
import math
import os

import numpy as np

ALL = 'all'  # the page list row of all compared pages (each page once); the only row that can fail

PASS, WARN, HEAVY, EXPECTED, FAIL = 'PASS', 'WARN', 'HEAVY', 'EXPECTED', 'FAIL'
RANK = {PASS: 0, WARN: 1, HEAVY: 2, EXPECTED: 3, FAIL: 4}  # HEAVY: only a page (a stage's HEAVY_PAGE_LIMITS)


# Judging

def over(key, value, limit, lower_is_worse):
    """Whether value is past limit: above it, below it for the measures in lower_is_worse."""
    return limit is not None and (value < limit if key in lower_is_worse else value > limit)


def judge(row, tolerances, lower_is_worse, can_fail=True):
    """(verdict, the measures over their limits) of a row against tolerances {measure: (warn, fail)}; a row that cannot
    fail (a page list, a page) at most warns."""
    worst, why = PASS, []
    for key, (warn, fail) in tolerances.items():
        value = row.get(key)
        if value is None or value == '':
            continue
        if over(key, value, fail, lower_is_worse):
            worst = FAIL if can_fail else max(worst, WARN, key=RANK.get)
            why.append(key)
        elif over(key, value, warn, lower_is_worse):
            worst = max(worst, WARN, key=RANK.get)
            why.append(key)
    return worst, ' '.join(why)


def heavy(row, limits, lower_is_worse):
    """The measures of a page over limits {measure: (limit, (size, least))}: a limit applies only to a page with at
    least `least` of `size` (None: any page)."""
    def big_enough(least):
        return not least or float(row.get(least[0]) or 0) >= least[1]
    return [k for k, (limit, least) in limits.items()
            if row.get(k) not in (None, '') and big_enough(least) and over(k, row[k], limit, lower_is_worse)]


# Adding up

def add(total, sums, sum_max=()):
    """Adds a page's (or a line's) sums to total: summed, the largest for the keys in sum_max."""
    for k, v in sums.items():
        if v is None:
            total.setdefault(k, None)
        elif k in sum_max:
            total[k] = v if total.get(k) is None else max(total[k], v)
        else:
            total[k] = total.get(k, 0) + v


def ratio(a, b):
    return round(a / b, 6) if b else (0.0 if not a else 1.0)


def rounded(sums):
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in sums.items()}


# Reading and writing

def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_tsv(path, rows, first=()):
    if not rows:
        open(path, 'w').close()
        return
    # a leading _: an intermediate sum, not written; nor a column empty in every row (e.g. GPU memory of the cropper)
    present = {k for r in rows for k, v in r.items() if not k.startswith('_') and v not in (None, '')}
    keys = [k for k in first if k in present] + [k for r in rows for k in r if k not in first and k in present]
    keys = list(dict.fromkeys(keys))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, keys, delimiter='\t', lineterminator='\n', extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: ('' if r.get(k) is None else r.get(k)) for k in keys})


def extreme(rows, key, lowest=False):
    """The largest (lowest: smallest) value of key over the rows that have one; None if none has."""
    values = [r[key] for r in rows if r.get(key) not in (None, '')]
    return (min if lowest else max)(values) if values else None


def fmt_all(*values, digits=3):
    """Values for one cell of summary.md: 'a / b / c'; '–' when none of them is known."""
    if all(v in (None, '') for v in values):
        return '–'
    return ' / '.join(fmt(v, digits) for v in values)


def fmt(v, digits=3):
    if v is None or v == '':
        return '–'
    if isinstance(v, float) and 0.99 <= v < 1:  # a share close to 1 (covered): its distance to 1 matters
        digits = max(digits, 5)
    if isinstance(v, float):
        if v and abs(v) < 1:  # a ratio: its significant digits, never an exponent (0.000066, not 6.6e-05)
            digits = min(max(digits, digits - 1 - math.floor(math.log10(abs(v)))), 10)
        return f'{v:.{digits}f}'.rstrip('0').rstrip('.') or '0'
    return str(v)


# The pieces of the page images

IMAGE_EXT = '.jpg'         # the images of the pages that differ: JPEG, a sixth of PNG's size, the outlines still clear
JPEG_QUALITY = 90
PANEL_HEIGHT = 1600        # an image of a page: each side scaled down to this height, never up, ...
TEXT_HEIGHT = 24           # ... but not so far that its median text line gets below this (px): a large page of small text
PANEL_MAX = 12000          # ... nor any side longer than this (px): a huge page shrinks its text below TEXT_HEIGHT


def panel_scale(img, heights):
    """The scale of one side of a page's image (img; heights: the heights of its lines or words in px): down to
    PANEL_HEIGHT, but keeping the median text at least TEXT_HEIGHT high; never above 1 nor making a side longer than
    PANEL_MAX."""
    heights = [h for h in heights if h > 0]
    scale = PANEL_HEIGHT / img.shape[0]
    if heights:
        scale = max(scale, TEXT_HEIGHT / float(np.median(heights)))
    return min(1.0, scale, PANEL_MAX / max(img.shape[:2]))


def write_image(path, img):
    """An image of a page that differs, at path + IMAGE_EXT."""
    import cv2
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path + IMAGE_EXT, img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])


def to_bgr(img):
    import cv2
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img[:, :, :3] if img.shape[2] == 4 else img


def caption(width, text, height=22):
    """A white bar with text, at least width wide and as wide as its text."""
    import cv2
    width = max(width, cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0] + 8)
    bar = np.full((height, width, 3), 255, np.uint8)
    cv2.putText(bar, text, (4, height - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return bar


def stack(blocks, width):
    """The blocks one under another, padded to width with white."""
    rows = []
    for b in blocks:
        if b.shape[1] < width:
            b = np.hstack([b, np.full((b.shape[0], width - b.shape[1], 3), 255, np.uint8)])
        rows.append(b)
    return np.vstack(rows)


def page_image(dataset, page):
    """The page's image from the benchmark data, None without it."""
    import cv2
    if not dataset:
        return None
    for f in sorted(glob.glob(os.path.join(dataset, 'images', glob.escape(page) + '.*'))):
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        if img is not None:
            return img
    return None
