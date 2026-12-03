"""LAYOUT_PARSER: the comparison of two layouts (PAGE XML), its measures, limits, report columns and page images."""
import json
import os

import numpy as np

from common import IMAGE_EXT, caption, extreme, fmt_all, page_image, panel_scale, stack, write_image

STAGES = ('LAYOUT_PARSER',)

# {measure: (warn below, fail below)} (see consistency.py, TOLERANCES). F1 of the lines (regions) that did not move
# (see PAIR_IOU); any line that moved warns. A change of libraries moves no line (by a few px at most); one page with
# all its lines moved takes F1 below the fail limit
TOLERANCES = {
    'LAYOUT_PARSER': {
        'lines_f1': (1.0, 0.99),
        'regions_f1': (1.0, 0.98),
    },
}
LOWER_IS_WORSE = {'lines_f1', 'regions_f1'}

# {measure: (limit, (size, least))} (see consistency.py, HEAVY_PAGE_LIMITS). F1 below 0.67: about a third of the page's
# lines (regions) moved. Regions on any page: most pages have 1 to 3, and one of them moved is a large part of the page
HEAVY_PAGE_LIMITS = {
    'LAYOUT_PARSER': {
        'lines_f1': (0.67, ('base_lines', 10)),
        'regions_f1': (0.67, None),
    },
}

# Added up over pages as the largest, not summed
SUM_MAX = {'regions_hausdorff_max_rel', 'lines_drift_max_rel', 'lines_hausdorff_max_rel', 'lines_height_max_rel'}
INFER_DROP = set()  # infer.py's per page differences not written

# Comparing two different engines (see consistency.py, --base-unit): the measures that rank the pages shown, worst
# first, each (measure, lower is worse): a page is shown for a measure when it differs at all (F1 below 1)
SHOW_BY = {'LAYOUT_PARSER': [('lines_f1', True), ('regions_f1', True)]}


# Reading the layout

def page_layout(path):
    """(regions, lines) of a PAGE XML file in the order of the file: regions [(id, polygon)],
    lines [(id, polygon, baseline, heights, region id)]."""
    from lxml import etree
    from shapely.geometry import LineString, Polygon

    def child(el, name):
        return next((c for c in el if etree.QName(c).localname == name), None)

    def points(el):
        return (el.get('points') or '') if el is not None else ''

    def polygon(text):
        pts = [tuple(map(float, p.split(','))) for p in text.split()]
        poly = Polygon(pts) if len(pts) >= 3 else None
        return poly.buffer(0) if poly is not None and not poly.is_valid else poly

    def custom(el):
        try:
            return json.loads(el.get('custom') or '{}')
        except ValueError:
            return {}
    regions, lines = [], []
    for el in etree.parse(path).getroot().iter():
        tag = etree.QName(el).localname
        if tag == 'TextRegion':
            regions.append((el.get('id'), polygon(points(child(el, 'Coords')))))
        elif tag == 'TextLine':
            text = points(child(el, 'Coords'))
            bl = [tuple(map(float, p.split(','))) for p in points(child(el, 'Baseline')).split()]
            parent = el.getparent()
            lines.append((el.get('id'), polygon(text), LineString(bl) if len(bl) >= 2 else None,
                          custom(el).get('heights'), parent.get('id') if parent is not None else None))
    return regions, lines


def assign(a, b):
    """The one to one assignment of the polygons of a to those of b with the largest total IoU (each polygon of a gets
    at most one of b): ({index in a: (index in b, IoU)} of the assigned pairs, the area they share, area of a, area
    of b)."""
    from scipy.optimize import linear_sum_assignment
    from shapely.strtree import STRtree
    area_a = sum(p.area for p in a if p is not None)
    area_b = sum(p.area for p in b if p is not None)
    idx = [j for j, p in enumerate(b) if p is not None and not p.is_empty]
    if not idx or not any(p is not None and not p.is_empty for p in a):
        return {}, 0.0, area_a, area_b
    iou, shared = np.zeros((len(a), len(b))), np.zeros((len(a), len(b)))
    tree = STRtree([b[j] for j in idx])
    for i, p in enumerate(a):
        if p is None or p.is_empty:
            continue
        for k in tree.query(p):
            j = idx[int(k)]
            inter = p.intersection(b[j]).area
            if inter > 0:
                shared[i, j], iou[i, j] = inter, inter / p.union(b[j]).area
    rows, cols = linear_sum_assignment(iou, maximize=True)
    pairs = {int(i): (int(j), float(iou[i, j])) for i, j in zip(rows, cols) if iou[i, j] > 0}
    return pairs, float(sum(shared[i, j] for i, (j, _) in pairs.items())), area_a, area_b


# Precision / recall / F1. Pairs of the assignment with IoU >= PAIR_IOU are valid (the others count as no pair); a valid
# pair is a TP when it did not move substantially, measured in the size of its text, the height h (up + down) of the
# base line: its baseline drifted (mean distance of the two baselines) by at most DRIFT_REL h, no part of it (Hausdorff
# distance of the baselines: a cut or extended end) by more than HAUSDORFF_REL h, and h changed by at most HEIGHT_REL.
# A region (no baseline, no heights): the Hausdorff distance of the outlines by at most REGION_HAUSDORFF_REL of the
# median h of its lines (of the page's lines when it has none). FN: base lines without a TP (moved or without a valid
# pair), FP: only new lines without a valid pair (elsewhere on the page): a moved line is not an FP, it just did not
# pass as a TP. P = TP / (TP + FP), R = TP / base, F1 = 2PR / (P + R). IoU alone would not do: a fragment of a line
# 25 px long falls under IoU 0.95 when it moves by 2 px. First guesses, to be tuned.
PAIR_IOU = 0.5
DRIFT_REL = 0.05
HAUSDORFF_REL = 0.5
HEIGHT_REL = 0.05
REGION_HAUSDORFF_REL = 0.5
SAMPLE_PX = 2.0  # the step of the points sampled along a baseline or outline


def distances(a, b):
    """(mean, max) distance between two curves: of points sampled every SAMPLE_PX along each to the other, both
    directions together (the max is the Hausdorff distance)."""
    import shapely
    d = []
    for x, y in ((a, b), (b, a)):
        steps = np.append(np.arange(0.0, x.length, SAMPLE_PX), x.length)
        d.append(shapely.distance(shapely.line_interpolate_point(x, steps), y))
    d = np.concatenate(d)
    return float(d.mean()), float(d.max())


def outline(p):
    """The outer boundary of a polygon (of its largest part when buffer(0) split it)."""
    return (max(p.geoms, key=lambda g: g.area) if p.geom_type == 'MultiPolygon' else p).exterior


def line_criteria(a, b):
    """(drift, hausdorff, height change), each relative to h of the base line a, None where not computable."""
    h_a = sum(a[3]) if a[3] else 0
    h_b = sum(b[3]) if b[3] else 0
    if a[2] is None or b[2] is None or h_a <= 0:
        return None, None, None
    drift, haus = distances(a[2], b[2])
    return drift / h_a, haus / h_a, abs(h_b - h_a) / h_a


def is_tp_line(c):
    return None not in c and c[0] <= DRIFT_REL and c[1] <= HAUSDORFF_REL and c[2] <= HEIGHT_REL


def compare_layout_page(base, new, page):
    """The layout comparator, the same for regions and lines: assigned one to one by the IoU of their polygons (the
    assignment with the largest total IoU); the area the assigned pairs share, as a share of the area of the base's
    polygons and of the new ones (what a user sees drawn around the lines); precision, recall and F1 of the pairs that
    did not move (PAIR_IOU and the criteria above), with the largest value of each criterion; FN: base lines without a
    TP (moved: a valid pair failing the criteria, or without a valid pair); FP: new lines without a valid pair only
    (elsewhere on the page); of the valid pairs of lines also whether they are in another region. Not compared: categories (only YOLO layouts set them, and no
    benchmark runs one) and the reading order (not evaluated by the benchmark yet, see docs/benchmark.md)."""
    import statistics
    rb, lb = page_layout(os.path.join(base, 'page_xml', page + '.xml'))
    rn, ln = page_layout(os.path.join(new, 'page_xml', page + '.xml'))
    sums, assigned = {}, {}
    rm, lm = {}, {}
    for x, m, a, b in (('regions', rm, rb, rn), ('lines', lm, lb, ln)):
        pairs, shared, area_a, area_b = assign([e[1] for e in a], [e[1] for e in b])
        assigned[x] = pairs
        m.update((i, p) for i, p in pairs.items() if p[1] >= PAIR_IOU)  # the valid pairs
        # summed over pages, only for the measures computed from them (leading _: not written): the areas (px) for the
        # covered shares, the new count for precision / recall / F1
        sums.update({f'_{x}_area_shared': shared, f'_{x}_area_base': area_a, f'_{x}_area_new': area_b,
                     f'_{x}_new': len(b), f'_{x}_tp': 0, f'_{x}_moved': 0})
    sums.update(base_regions=len(rb), regions_hausdorff_max_rel=None,
                base_lines=len(lb), lines_drift_max_rel=None, lines_hausdorff_max_rel=None, lines_height_max_rel=None,
                lines_region_changed=0)
    # for the page's image: the status of every line and region, base and new (tp, moved, fn / fp)
    status = {(x, side): ['fn' if side == 'base' else 'fp'] * n for x, side, n in
              (('lines', 'base', len(lb)), ('lines', 'new', len(ln)), ('regions', 'base', len(rb)),
               ('regions', 'new', len(rn)))}

    def mark(x, i, j, ok):
        status[(x, 'base')][i] = status[(x, 'new')][j] = 'tp' if ok else 'moved'

    def worst(key, v):
        if v is not None:
            sums[key] = round(v, 4) if sums[key] is None else max(sums[key], round(v, 4))

    for i, (j, iou) in assigned['lines'].items():
        if iou < PAIR_IOU:
            continue
        c = line_criteria(lb[i], ln[j])
        for key, v in zip(('lines_drift_max_rel', 'lines_hausdorff_max_rel', 'lines_height_max_rel'), c):
            worst(key, v)
        mark('lines', i, j, is_tp_line(c))
        if is_tp_line(c):
            sums['_lines_tp'] += 1
        else:
            sums['_lines_moved'] += 1
    heights = {}
    for l in lb:
        if l[3] and sum(l[3]) > 0:
            heights.setdefault(l[4], []).append(sum(l[3]))
    page_h = statistics.median([h for hs in heights.values() for h in hs]) if heights else None
    for i, (j, iou) in assigned['regions'].items():
        if iou < PAIR_IOU:
            continue
        h = statistics.median(heights[rb[i][0]]) if rb[i][0] in heights else page_h
        haus = distances(outline(rb[i][1]), outline(rn[j][1]))[1] / h if h else None
        worst('regions_hausdorff_max_rel', haus)
        mark('regions', i, j, haus is None or haus <= REGION_HAUSDORFF_REL)
        if haus is None or haus <= REGION_HAUSDORFF_REL:
            sums['_regions_tp'] += 1
        else:
            sums['_regions_moved'] += 1
    region_of = {rb[i][0]: rn[j][0] for i, (j, _) in rm.items()}
    for i, (j, _) in lm.items():
        sums['lines_region_changed'] += region_of.get(lb[i][4]) != ln[j][4]
    drawn = {(x, side): list(zip([e[1] for e in elems], status[(x, side)])) for x, side, elems in
             (('lines', 'base', lb), ('lines', 'new', ln), ('regions', 'base', rb), ('regions', 'new', rn))}
    return sums, drawn


def measures(t):
    """The judged and reported measures of a row from its sums."""
    out = {}
    for x in ('lines', 'regions'):
        shared = t.get(f'_{x}_area_shared', 0.0)
        for side in ('base', 'new'):
            area = t.get(f'_{x}_area_{side}', 0.0)
            out[f'{x}_{side}_covered'] = round(shared / area, 5) if area else (1.0 if not shared else 0.0)
        # FN: base lines without a TP (moved or without a valid pair); FP: only the new lines without a valid pair
        # (elsewhere on the page); a moved line (a valid pair failing the criteria) is an FN, not an FP
        tp, moved, nb, nn = (t.get(k, 0) for k in (f'_{x}_tp', f'_{x}_moved', f'base_{x}', f'_{x}_new'))
        fn, fp = nb - tp, nn - tp - moved
        p, r = (tp / (tp + fp) if tp + fp else 1.0), (tp / nb if nb else 1.0)
        out.update({f'{x}_precision': round(p, 5), f'{x}_recall': round(r, 5),
                    f'{x}_f1': round(2 * p * r / (p + r), 5) if p + r else 0.0,
                    f'{x}_fn': fn, f'{x}_fp': fp, f'{x}_moved': moved})
    return out


# A unit

class Unit:
    """A layout unit of base and new: the pages both hold (their PAGE XML), compared one by one."""

    def __init__(self, uid, base, new, base_rows, new_rows, dataset, refs):
        self.base, self.new, self.dataset = base, new, dataset
        self.kind = None  # no logits

    def held(self):
        """(pages of base, pages of new)."""
        def xmls(f):
            d = os.path.join(f, 'page_xml')
            return {x[:-4] for x in os.listdir(d) if x.endswith('.xml') and not x.startswith('.')} if os.path.isdir(d) else set()
        return xmls(self.base), xmls(self.new)

    def compare_page(self, page):
        """(sums, what to draw, annotated sums per test list: none)."""
        sums, drawn = compare_layout_page(self.base, self.new, page)
        return sums, drawn, {}

    def write_page_files(self, folder, row, drawn, reasons):
        """What differs on a page shown (reasons: the measures it is shown for): its image."""
        draw_layout(os.path.join(folder, DIFFER, row['page']), row['page'], drawn, self.dataset, row)


# What differs on a WARN or HEAVY page, next to pages.tsv: an image of the page. It shows the page's content: only for
# the private records, never referred to from summary.md.

DIFFER = 'pages_that_differ'

# (BGR colour, thickness): the same (TP) thin, the rest thick
LINE_STYLE = {'tp': ((60, 160, 60), 1), 'moved': ((0, 140, 255), 3), 'fn': ((0, 0, 230), 3), 'fp': ((0, 0, 230), 3)}
REGION_STYLE = {'tp': ((200, 120, 40), 1), 'moved': ((200, 0, 200), 4), 'fn': ((200, 0, 200), 4),
                'fp': ((200, 0, 200), 4)}


def draw_layout(path, page, drawn, dataset, row):
    """The page twice, base and new side by side, with their regions and lines: thin when they are the same (TP),
    thick when they moved (orange lines) or have no counterpart (red lines); regions purple when not the same."""
    import cv2
    img = page_image(dataset, page)
    if img is None:  # no benchmark data: a white page as large as the layout
        polys = [p for k in drawn.values() for p, _ in k if p is not None and not p.is_empty]
        x1 = int(max(p.bounds[2] for p in polys)) + 20 if polys else 1000
        y1 = int(max(p.bounds[3] for p in polys)) + 20 if polys else 1000
        img = np.full((y1, x1, 3), 255, np.uint8)
    scale = panel_scale(img, [p.bounds[3] - p.bounds[1] for p, _ in drawn[('lines', 'base')]
                              if p is not None and not p.is_empty])
    background = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img.copy()
    background = (background * 0.6 + 255 * 0.4).astype(np.uint8)  # lighter: the outlines stand out
    panels = []
    for side in ('base', 'new'):
        canvas = background.copy()
        for x, styles in (('regions', REGION_STYLE), ('lines', LINE_STYLE)):
            for status in ('tp', 'moved', 'fn', 'fp'):  # what did not pass on top
                colour, width = styles[status]
                for poly, st in drawn[(x, side)]:
                    if st != status or poly is None or poly.is_empty:
                        continue
                    pts = np.round(np.asarray(outline(poly).coords) * scale).astype(np.int32)
                    cv2.polylines(canvas, [pts], True, colour, width, cv2.LINE_AA)
        n = {st: sum(s == st for _, s in drawn[('lines', side)]) for st in ('moved', 'fn', 'fp')}
        label = f"{side}: lines moved {n['moved']}, " + (f"FN {n['fn']}" if side == 'base' else f"FP {n['fp']}")
        panels.append(np.vstack([caption(canvas.shape[1], label), canvas]))
    gap = np.full((panels[0].shape[0], 12, 3), 255, np.uint8)
    body = np.hstack([panels[0], gap, panels[1]])
    head = caption(body.shape[1], f"{page}  {row.get('verdict') or ''}  {row.get('why') or row.get('shown') or ''}  thin: the same; thick: moved "
                                  "(orange), no counterpart (red); regions purple when not the same")
    write_image(path, stack([head, body], max(head.shape[1], body.shape[1])))  # the caption may be the wider


def page_cell(folder, page):
    """A page in the unit's report, linking to its image when written."""
    img = os.path.join(DIFFER, page + IMAGE_EXT)
    return f"[`{page}`]({img})" if os.path.exists(os.path.join(folder, img)) else f"`{page}`"


# The report

MEASURE_COLS = {
    'LAYOUT_PARSER': [('regions_f1', 'regions F1'), ('regions_precision', 'regions P'), ('regions_recall', 'regions R'),
                      ('regions_fn', 'regions FN'), ('regions_moved', 'regions moved'), ('regions_fp', 'regions FP'),
                      ('regions_base_covered', 'regions: base covered'), ('regions_new_covered', 'regions: new covered'),
                      ('lines_f1', 'lines F1'), ('lines_precision', 'lines P'), ('lines_recall', 'lines R'),
                      ('lines_fn', 'lines FN'), ('lines_moved', 'lines moved'), ('lines_fp', 'lines FP'),
                      ('lines_base_covered', 'lines: base covered'), ('lines_new_covered', 'lines: new covered'),
                      ('lines_region_changed', 'lines in another region')],
}

# The order of the columns of a unit's pages.tsv and page_lists.tsv (columns not named follow in their own order)
STAGE_COLS = {
    'LAYOUT_PARSER': ('regions_f1', 'regions_precision', 'regions_recall', 'regions_fn', 'regions_moved', 'regions_fp',
                      'base_regions',
                      'regions_base_covered', 'regions_new_covered', 'regions_hausdorff_max_rel',
                      'lines_f1', 'lines_precision', 'lines_recall', 'lines_fn', 'lines_moved', 'lines_fp', 'base_lines',
                      'lines_base_covered', 'lines_new_covered', 'lines_drift_max_rel', 'lines_hausdorff_max_rel',
                      'lines_height_max_rel', 'lines_region_changed'),
}


def severity(row):
    """The sort key of a page within its verdict, the worst first: the lower of the two F1."""
    def num(k, default):
        return default if row.get(k) in (None, '') else float(row[k])
    return (min(num('lines_f1', 1.0), num('regions_f1', 1.0)),)


SUMMARY_TITLE = 'Layout'


def summary_rows(rows_of):
    """summary.md's table of the stage: [(measure, {stage: cell})], the largest difference over each stage's units."""
    out = []
    for x in ('regions', 'lines'):
        out.append((f'{x} F1 (lowest)', {s: fmt_all(extreme(rows, f'{x}_f1', True), digits=5)
                                           for s, rows in rows_of.items()}))
        out.append((f'{x} covered, base / new (lowest)',
                    {s: fmt_all(extreme(rows, f'{x}_base_covered', True), extreme(rows, f'{x}_new_covered', True),
                                digits=5) for s, rows in rows_of.items()}))
    return out
