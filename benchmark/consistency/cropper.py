"""LINE_CROPPER: the comparison of two croppers' line crops, its measures, limits, report columns and page images."""
import os

import numpy as np

from common import caption, fmt, ratio, stack, to_bgr

STAGES = ('LINE_CROPPER',)
CROPS = 'crops.png.lmdb'

# {measure: (warn above, fail above)} (see consistency.py, TOLERANCES). The cropper got the same layout: a crop cut by
# one side only means it failed or refused a line. A change of libraries loses or adds no crop and changes a few per
# cent of the pairs by a few grey levels
TOLERANCES = {
    'LINE_CROPPER': {
        'lost_added_crops_ratio': (None, 0),   # crops cut by one side only / base lines
        'crops_drifted_ratio': (0.05, None),   # pairs of crops that drifted (see CROP_DRIFT_LEVELS) / pairs
    },
}
LOWER_IS_WORSE = set()

# {measure: (limit, (size, least))} (see consistency.py, HEAVY_PAGE_LIMITS). 5 % of the page's lines cropped by one side
# only, on a page of at least 20 base lines, where it takes two crops (each one already fails the unit: this tells on
# which pages); a third of its pairs of crops changed visibly, on a page of at least 10 pairs
HEAVY_PAGE_LIMITS = {
    'LINE_CROPPER': {
        'lost_added_crops_ratio': (0.05, ('base_lines', 20)),
        'crops_visible_ratio': (0.33, ('crop_pairs', 10)),
    },
}

# Added up over pages as the largest, not summed
SUM_MAX = {'crop_drift_max', 'crop_visible_max'}
# infer.py's per page differences not written: the count of the lines cropped (lost_added_crops_ratio tells which)
INFER_DROP = {'lines_diff'}

# Comparing two different engines (see consistency.py, --base-unit): the measures that compare an engine's internals
# (none), and those that rank the pages shown, worst first, each (measure, lower is worse): a page is shown for a
# measure when it differs at all (above 0)
ENGINE_INTERNAL = {'LINE_CROPPER': set()}
SHOW_BY = {'LINE_CROPPER': [('crops_drifted_ratio', False), ('lost_added_crops_ratio', False)]}

# A crop drifted (can influence OCR) when more than CROP_PIXEL_SHARE of its pixels differ by more than
# CROP_DRIFT_LEVELS grey levels, and changed visibly (a person can tell) when by more than CROP_VISIBLE_LEVELS (about 6 %
# of the range). A change of libraries leaves pixels off by 1-2 levels of rounding, often many of a crop's pixels:
# hence a crop drifts only beyond 2 levels.
CROP_DRIFT_LEVELS = 2
CROP_VISIBLE_LEVELS = 16
CROP_PIXEL_SHARE = 0.01


def compare_crops_page(page, base_rows, new_rows, base_txn, new_txn):
    import cv2
    a = base_rows.get(page, {})
    # summed over pages for the ratios (leading _: not written)
    sums = dict(base_lines=int(a.get('lines') or 0), _crops_lost_added=0, crop_pairs=0, _crops_height_changed=0, _crops_width_changed=0, _crops_differing=0,
                _crops_drifted=0, _crops_visible=0, crop_drift_max=0.0, crop_visible_max=0.0)
    drawn = []  # the drifted pairs and the lost and added crops, for the page's image
    if base_txn is None or new_txn is None:
        return sums, drawn

    def count(key, kind, drift, visible):
        if drift > CROP_PIXEL_SHARE:
            drawn.append((key, kind, drift, visible))
        sums['_crops_differing'] += 1
        sums['_crops_drifted'] += drift > CROP_PIXEL_SHARE
        sums['_crops_visible'] += visible > CROP_PIXEL_SHARE
        sums['crop_drift_max'] = max(sums['crop_drift_max'], round(drift, 4))
        sums['crop_visible_max'] = max(sums['crop_visible_max'], round(visible, 4))

    prefix = (page + '/').encode()
    keys_a = {k for k, _ in base_txn.cursor() if k.startswith(prefix)}
    keys_b = {k for k, _ in new_txn.cursor() if k.startswith(prefix)}
    # lost and added crops: their own measure (lost_added_crops_ratio), drawn but not in the measures of the pairs
    for k in sorted(keys_a ^ keys_b):
        sums['_crops_lost_added'] += 1
        drawn.append((k, 'lost' if k in keys_a else 'added', 1.0, 1.0))
    sums['crop_pairs'] = len(keys_a & keys_b)
    for k in sorted(keys_a & keys_b):
        pa, pb = base_txn.get(k), new_txn.get(k)
        if pa == pb:
            continue
        ia = cv2.imdecode(np.frombuffer(pa, np.uint8), cv2.IMREAD_UNCHANGED)
        ib = cv2.imdecode(np.frombuffer(pb, np.uint8), cv2.IMREAD_UNCHANGED)
        sums['_crops_height_changed'] += ia.shape[0] != ib.shape[0]
        sums['_crops_width_changed'] += ia.shape[1] != ib.shape[1]
        d = crop_diff(ia, ib)
        if d.any():
            count(k, 'differs' if ia.shape == ib.shape else 'resized', float((d > CROP_DRIFT_LEVELS).mean()),
                  float((d > CROP_VISIBLE_LEVELS).mean()))
    return sums, drawn


def crop_diff(ia, ib):
    """Per pixel of the larger crop (both placed at their top-left corner), the largest difference of its channels
    where both crops have it, 255 (changed) where only one has it: a crop a few pixels longer with the same content
    differs only in its extra pixels."""
    def channels(x):
        return x[..., None] if x.ndim == 2 else x
    ia, ib = channels(ia).astype(np.int16), channels(ib).astype(np.int16)
    if ia.shape[2] != ib.shape[2]:
        ia, ib = (x if x.shape[2] == 3 else np.repeat(x[..., :1], 3, axis=2) for x in (ia, ib))
    h, w = max(ia.shape[0], ib.shape[0]), max(ia.shape[1], ib.shape[1])
    oh, ow = min(ia.shape[0], ib.shape[0]), min(ia.shape[1], ib.shape[1])
    d = np.full((h, w), 255, np.int16)
    d[:oh, :ow] = np.abs(ia[:oh, :ow] - ib[:oh, :ow]).max(axis=2)
    return d


def measures(t):
    """The judged and reported measures of a row from its sums."""
    pairs = t.get('crop_pairs', 0)
    return dict(lost_added_crops_ratio=ratio(t.get('_crops_lost_added', 0), t.get('base_lines', 0)),
                crops_differing_ratio=ratio(t.get('_crops_differing', 0), pairs),
                crops_drifted_ratio=ratio(t.get('_crops_drifted', 0), pairs),
                crops_visible_ratio=ratio(t.get('_crops_visible', 0), pairs),
                crops_height_changed_ratio=ratio(t.get('_crops_height_changed', 0), pairs),
                crops_width_changed_ratio=ratio(t.get('_crops_width_changed', 0), pairs))


# A unit

class Unit:
    """A cropper unit of base and new: the pages both have rows for in their pages.tsv, their crops compared one by
    one."""

    def __init__(self, uid, base, new, base_rows, new_rows, dataset, refs):
        import lmdb
        self.base_rows, self.new_rows = base_rows, new_rows
        self.kind = None  # no logits
        envs = [lmdb.open(os.path.join(f, CROPS), readonly=True, lock=False, subdir=True)
                if os.path.isdir(os.path.join(f, CROPS)) else None for f in (base, new)]
        self.txns = tuple(e.begin() if e is not None else None for e in envs)

    def held(self):
        """(pages of base, pages of new)."""
        return set(self.base_rows), set(self.new_rows)

    def compare_page(self, page):
        """(sums, what to draw, annotated sums per test list: none)."""
        sums, drawn = compare_crops_page(page, self.base_rows, self.new_rows, *self.txns)
        return sums, drawn, {}

    def write_page_files(self, folder, row, drawn, reasons):
        """What differs on a page shown (reasons: the measures it is shown for): its drifted crops."""
        draw_crops(os.path.join(folder, DIFFER, row['page']) + '.png', row['page'], drawn, *self.txns, row)


# What differs on a WARN or HEAVY page, next to pages.tsv: an image of its crops. It shows the page's content: only for
# the private records, never referred to from summary.md.

DIFFER = 'pages_that_differ'
IMAGE_CROPS = 30          # at most this many crops on a page's image, the most drifted first


def draw_crops(path, page, drawn, base_txn, new_txn, row):
    """Per drifted crop (the most drifted first): its base and new crop and where they differ, on the base crop
    lightened: red the drifted pixels (over CROP_DRIFT_LEVELS), dark red the visibly changed (over CROP_VISIBLE_LEVELS)."""
    import cv2
    items = sorted(drawn, key=lambda d: -d[2])
    blocks = []
    for key, kind, drift, visible in items[:IMAGE_CROPS]:
        imgs = []
        for txn in (base_txn, new_txn):
            data = txn.get(key)
            imgs.append(to_bgr(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)) if data else None)
        a, b = imgs
        w = max(x.shape[1] for x in imgs if x is not None)
        h = max(x.shape[0] for x in imgs if x is not None)
        empty = np.full((h, w, 3), 235, np.uint8)
        parts = [caption(w, f"{key.decode()[len(page) + 1:]}  {kind}  drifted pixels {drift:.3f}  "
                                      f"visibly changed {visible:.3f}"),
                 a if a is not None else empty, b if b is not None else empty]
        if kind in ('differs', 'resized'):
            d = crop_diff(a, b)
            diff = np.full(d.shape + (3,), 255, np.uint8)
            diff[:a.shape[0], :a.shape[1]] = (a * 0.3 + 255 * 0.7).astype(np.uint8)
            diff[d > CROP_DRIFT_LEVELS] = (0, 0, 255)
            diff[d > CROP_VISIBLE_LEVELS] = (0, 0, 120)
            parts.append(diff)
        parts.append(np.full((8, w, 3), 255, np.uint8))
        blocks.append(stack(parts, max(p.shape[1] for p in parts)))
    head = caption(max(b.shape[1] for b in blocks), f"{page}  {row.get('verdict') or ''}  {row.get('why') or row.get('shown') or ''}  crops drifted {len(items)}"
                          + (f", the first {IMAGE_CROPS} shown" if len(items) > IMAGE_CROPS else '')
                          + f"  rows: base, new, where they differ (red: by more than {CROP_DRIFT_LEVELS} grey levels, "
                            f"dark red: by more than {CROP_VISIBLE_LEVELS})")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, stack([head] + blocks, max(b.shape[1] for b in [head] + blocks)))


def page_cell(folder, page):
    """A page in the unit's report, linking to its image when written."""
    png = os.path.join(DIFFER, page + '.png')
    return f"[`{page}`]({png})" if os.path.exists(os.path.join(folder, png)) else f"`{page}`"


# The report

MEASURE_COLS = {
    'LINE_CROPPER': [('lost_added_crops_ratio', 'lost+added crops (of base lines)'),
                     ('crops_height_changed_ratio', 'crops of another height (of pairs)'),
                     ('crops_width_changed_ratio', 'crops of another width (of pairs)'),
                     ('crops_differing_ratio', 'crops differing (of pairs)'),
                     ('crops_drifted_ratio', 'crops drifted (of pairs)'),
                     ('crops_visible_ratio', 'crops visibly changed (of pairs)'),
                     ('crop_drift_max', 'max drifted pixels in a pair'),
                     ('crop_visible_max', 'max visibly changed pixels in a pair')],
}

# The order of the columns of a unit's pages.tsv and page_lists.tsv (columns not named follow in their own order)
STAGE_COLS = {
    'LINE_CROPPER': ('base_lines', 'lost_added_crops_ratio', 'crop_pairs', 'crops_height_changed_ratio', 'crops_width_changed_ratio',
                     'crops_differing_ratio', 'crops_drifted_ratio',
                     'crops_visible_ratio', 'crop_drift_max', 'crop_visible_max'),
}


def severity(row):
    """The sort key of a page within its verdict, the worst first: the lost and added crops, the visible and drifted
    ratios."""
    def num(k, default):
        return default if row.get(k) in (None, '') else float(row[k])
    return tuple(-num(k, 0.0) for k in ('lost_added_crops_ratio', 'crops_visible_ratio', 'crops_drifted_ratio'))


def summary_diff(rows):
    """The largest difference of the stage's units, for summary.md."""
    return f"lost+added crops {fmt(max(r['lost_added_crops_ratio'] for r in rows))} (of base lines); " \
           f"crops drifted {fmt(max(r['crops_drifted_ratio'] for r in rows))}, visibly changed " \
           f"{fmt(max(r['crops_visible_ratio'] for r in rows))} (of pairs)"
