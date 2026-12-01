#!/usr/bin/env python3
"""Compare the inference records of two commits: the consistency check of the GPU tier.

    python benchmark/consistency.py --base <commit>                     # the current commit against <commit>
    python benchmark/consistency.py --base <commit> --new <commit>
    python benchmark/consistency.py --base <commit> --new ~/bench/try1  # a free run (infer.py --out) against a commit
    python benchmark/consistency.py --base <commit> --expected 'DECODER/*'   # a deliberate change of the decoders

--base and --new are a commit with records in $PERO_INFERENCE, or the folder of a free run. Only the records are read
(never score/); the benchmark data, when given (--data, PERO_TEST_DATA), only for detail: its page lists, to say on which
data a unit differs, and its test lists, to measure the annotated lines separately. Both are optional: without them
every page is compared all the same and a unit is judged by its total over all pages.

For every benchmark both hold and every unit both hold, on the pages both units hold (new against base):

    LAYOUT_PARSER   a comparator of the PAGE XML, the same for regions and lines: assigned one to one by the IoU of
                    their polygons (the assignment with the largest total IoU); the area the assigned pairs share as a
                    share of the area of the base's polygons (base covered) and of the new ones (new covered): 1 when
                    the polygons a user sees drawn are the same (reported); precision, recall and F1 of the lines
                    (regions) that did not move: a pair with IoU >= 0.5 whose baseline drift, Hausdorff distance and
                    height change (regions: outline Hausdorff) relative to the height of its text are within limits
                    (F1 judged); FN: base lines without a TP (moved or without a valid pair), FP: new lines without a
                    valid pair only; the largest value of each criterion; the lines now in another
                    region.
                    Not the reading order (not evaluated by the benchmark yet, docs/benchmark.md)
    LINE_CROPPER    the crops lost (cropped by base only) and added (by new only), matched by their key (page and
                    line), as a share of the base's lines; of the crops both cut (pairs), as a share of the pairs:
                    those that differ in any byte, those that drifted (more than CROP_PIXEL_SHARE of their pixels
                    differ by more than CROP_DRIFT_LEVELS grey levels: can influence OCR, judged) and those that
                    changed visibly (by more than CROP_VISIBLE_LEVELS: a person can tell, HEAVY on a page); a pair of
                    another size (its share reported per dimension: height, width) is compared where both have pixels
                    (top-left corners aligned), the pixels of one only count as changed; of each page the largest
                    share of such pixels in a pair
    OCR, DECODER    text change: the edit distance between the texts of the lines both output, over the characters of
                    the base (a CER between the commits, the text as the engine wrote it); lines lost (output by
                    base only) and added (by new only), matched by line id, as a share of the base's lines; of the
                    lines with the same text, those whose confidence changed by more than CONF_CHANGE (as a share of
                    them) and the largest change; for OCR the logit frames (steps) whose probabilities changed by more
                    than FRAME_CHANGE (total variation), as a share of the frames (the full logits, or the sparse ones
                    where only they are), and the lines whose logits changed their length (frames, steps) or their
                    charset (symbols), as a share of those lines (not compared); on the
                    lines with logits, the text change counted only on characters as confident as each of
                    CONF_LEVELS on both sides (0: all of them). The outputs: the ALTO words of the lines both
                    output, compared as the layout's lines (paired by IoU; moved when the shifts of their start and
                    end add up to more than WORD_SHIFT_REL h, more for a word whose length changed; F1 judged); the charset of the logits by its
                    characters (any change fails); each side's PAGE XML text and ALTO words against its records (a
                    mismatch in new fails).
                    On the annotated lines (the lines of the test lists) separately: their text change (over the
                    reference characters; a line one side did not output counts as empty) and the CER of either side
                    against the references (as score.py computes it), with its change. The logits are compared only on
                    the lines whose text is the same (a transformer's logits follow its decoded text)
    all             every numeric column of infer.py's pages.tsv (seconds, peak GPU memory, lines, characters, ...;
                    not the layout's input sizes) as |new - base| per page, summed per page list (peak GPU memory: the
                    largest); per unit and page list also seconds and peak GPU memory new / base. Reported, never judged

Every measure is computed per unit on all its compared pages, per unit and page list (the annotated measures of a
page list: on the lines of the test list of the same name) and per unit and page. A row's verdict is the worst of its
measures against TOLERANCES (its why: those over their limits); only the row of all pages can fail, a page list or a
page at most warns (on a small list one line of an unannotated region, or one line crossing a .tNN threshold, would
be several per cent), and shows where a unit differs. A page past HEAVY_PAGE_LIMITS (e.g. a third of its lines moved;
the total can dilute it) is HEAVY in pages.tsv. A unit's verdict is that of its row of all pages: the page lists and
pages show where it differs, without changing it (on a few pages one noisy line is several per cent). A unit matching
--expected (a unit
name, a stage, or a glob over <STAGE>/<unit>) that fails is EXPECTED instead: a deliberate change, still listed, not a
failure. Units held by one side only, a changed engine (its files or config differ) and different environments are
reported, not judged.

Logits compatibility, a strong warning at the top of the report and the summary (judged from the modules the logits
pickles name and the numpy and scipy of both environments): logits written under numpy 2 (or scipy >= 1.8) cannot be
loaded under numpy 1 (or scipy < 1.8) at all, so any reader still on the older version, a worker or a service, fails on
them; logits written under the older versions load under the newer ones only through deprecated aliases and have to
be converted before those are removed.

Writes <new records>/<benchmark>/consistency/<base>/, laid out like the records:
    summary.md        the text for the pull request: verdicts per stage, the largest differences, no unit names
    report.md         every unit, worst first, with its why, linking to the unit's folder
    units.tsv         one row per unit: verdict, why, its measures
    run.json          both commits (or free runs' folder names), the environment differences, logits compatibility,
                      the tolerances, --expected
    <STAGE>/<unit>/   every unit at its path in the records:
        report.md         its verdict and measures, its page lists and the pages with warnings (WARN, HEAVY)
        pages.tsv         its measures per page: the comparator's counts and the infer.py differences
        page_lists.tsv    the same added up over all pages (row `all`, which the unit is judged by) and per page list
        pages_that_differ*/  what differs on every WARN and HEAVY page; they show the pages' content: private
                          records only
        pages_that_differ/<page>.png   LAYOUT_PARSER: the layout of base and new side by side (what did not pass
                          drawn thick); LINE_CROPPER: the drifted crops (base, new, the difference marked)
        pages_that_differ_in_text/<page>.base.txt, <page>.new.txt   OCR, DECODER (a page whose text differs): the
                          page's text of each side, to compare with a diff tool (meld): every line as
                          line_id<TAB>text, the same lines in the same order in both (empty: a line only the other
                          side output)
        pages_that_differ_in_alto_alignment/<page>.png   OCR, DECODER (a page that warns or is HEAVY because of its
                          ALTO words): its words of base and new side by side
    The comparison goes down to pages, never to lines across a unit: to look closer, compare the two pages directly.
    The folder is written again completely on every run.
Exit code 1 when a unit fails (not EXPECTED), 0 otherwise.
"""
import argparse
import csv
import fnmatch
import json
import math
import os
import pickle
import re
import subprocess
import sys
from collections import defaultdict

import numpy as np
import Levenshtein

from records import DIALECT, held_pages, read_page
from score import clean, load_lists

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGES = ('LAYOUT_PARSER', 'LINE_CROPPER', 'OCR', 'DECODER')
CROPS = 'crops.png.lmdb'
ALL = 'all'  # the page list row of all compared pages (each page once); the only row that can fail

PASS, WARN, HEAVY, EXPECTED, FAIL = 'PASS', 'WARN', 'HEAVY', 'EXPECTED', 'FAIL'
RANK = {PASS: 0, WARN: 1, HEAVY: 2, EXPECTED: 3, FAIL: 4}  # HEAVY: only a page (HEAVY_PAGE_LIMITS)

# Per stage: {measure: (warn above, fail above)}; None: not judged at that level; for the measures in LOWER_IS_WORSE:
# warn below, fail below. Set from comparisons of the same commit in the lock environment and in newer libraries (the
# same environment twice gives identical records). The warn limits are a few times above the noise of such a change, so
# that a change of libraries alone does not warn; provisional: to be revisited as more are made.
TOLERANCES = {
    # F1 of the lines (regions) that did not move (see PAIR_IOU); any line that moved warns. A change of libraries
    # moves no line (by a few px at most); one page with all its lines moved takes F1 below the fail limit
    'LAYOUT_PARSER': {
        'lines_f1': (1.0, 0.99),
        'regions_f1': (1.0, 0.98),
    },
    # The cropper got the same layout: a crop cut by one side only means it failed or refused a line. A change of
    # libraries loses or adds no crop and changes a few per cent of the pairs by a few grey levels
    'LINE_CROPPER': {
        'lost_added_crops_ratio': (None, 0),   # crops cut by one side only / base lines
        'crops_drifted_ratio': (0.05, None),   # pairs of crops that drifted (see CROP_DRIFT_LEVELS) / pairs
    },
    # A change of libraries changes the text by a fraction of the warn limit, loses or adds a line now and then in the
    # .tNN units (a confidence crossing their threshold), and changes a fraction of a per cent of the CTC models' logit
    # frames; another Python with the same libraries gives the same text. A broken character set changes far more than
    # the fail limit
    'OCR': {
        'text_change_ratio': (0.005, 0.01),        # edit distance / base characters
        'ann_text_change_ratio': (0.005, 0.01),    # the same on the annotated lines / reference characters
        'lost_added_lines_ratio': (0.0, 0.01),     # lines output by one side only / base lines: any one warns
        'frames_changed_ratio': (0.005, None),     # logit frames changed (see FRAME_CHANGE) / frames, same-text lines
        # the CER on the annotated lines got worse (new - base; an improvement never warns): the text measures warn on
        # any change, this one on a harmful one; a change of libraries moves the CER by a fraction of the limit
        'cer_change': (0.001, None),
        # the ALTO words: F1 of those that did not move (see WORD_SHIFT_REL); a change of libraries stays above the
        # warn limit (words split, merged or reshaped by a changed text); a broken alignment moves most words of a line
        'alto_words_f1': (0.995, 0.95),
        # a line whose logits name other characters, or in another order: its text cannot be trusted
        'logits_charset_changed_ratio': (None, 0),
        # the new side's outputs disagree with its records (PAGE XML text, ALTO words): a broken export
        'outputs_mismatch_new_ratio': (None, 0),
    },
}
# DECODER: as OCR, without the logits (it writes none)
TOLERANCES['DECODER'] = {k: v for k, v in TOLERANCES['OCR'].items()
                         if k not in ('frames_changed_ratio', 'logits_charset_changed_ratio')}
LOWER_IS_WORSE = {'lines_f1', 'regions_f1', 'alto_words_f1'}


def over(key, value, limit):
    """Whether value is past limit: above it, below it for the measures in LOWER_IS_WORSE."""
    return limit is not None and (value < limit if key in LOWER_IS_WORSE else value > limit)


def judge(row, stage, can_fail=True):
    """(verdict, the measures over their limits) of a row; a row that cannot fail (a page list, a page) at most warns."""
    worst, why = PASS, []
    for key, (warn, fail) in TOLERANCES[stage].items():
        value = row.get(key)
        if value is None or value == '':
            continue
        if over(key, value, fail):
            worst = FAIL if can_fail else max(worst, WARN, key=RANK.get)
            why.append(key)
        elif over(key, value, warn):
            worst = max(worst, WARN, key=RANK.get)
            why.append(key)
    return worst, ' '.join(why)


# A page that failed heavily: a page only warns, and the total over all pages can dilute one broken page; a page past
# these limits gets the verdict HEAVY in pages.tsv (grep it), which does not change the unit's verdict. Not TOLERANCES:
# those are for the total and on a single page mean one line. Per stage: {measure: (limit, (size, least))}: the limit
# applies only to a page with at least `least` of `size` (None: any page); on less, a little noise (a line or a few
# short ones) is a large share of the page, not a heavy failure
HEAVY_PAGE_LIMITS = {
    # F1 below 0.67: about a third of the page's lines (regions) moved. Regions on any page: most pages have 1 to 3,
    # and one of them moved is a large part of the page
    'LAYOUT_PARSER': {
        'lines_f1': (0.67, ('base_lines', 10)),
        'regions_f1': (0.67, None),
    },
    # 5 % of the page's lines cropped by one side only, on a page of at least 20 base lines, where it takes two crops
    # (each one already fails the unit: this tells on which pages); a third of its pairs of crops changed visibly, on a
    # page of at least 10 pairs
    'LINE_CROPPER': {
        'lost_added_crops_ratio': (0.05, ('base_lines', 20)),
        'crops_visible_ratio': (0.33, ('crop_pairs', 10)),
    },
    # 5 % of the page's text changed, on a page with 500 characters of text (about 10 lines) both output; 5 % of its
    # lines output by one side only, on a page of at least 20 base lines, where it takes two lines (one line crossing a
    # .tNN confidence threshold is the usual noise; lost lines do not shrink base_lines)
    'OCR': {
        'text_change_ratio': (0.05, ('base_chars', 500)),
        'lost_added_lines_ratio': (0.05, ('base_lines', 20)),
        # 1 % of the characters both sides were sure of (confidence >= 0.9) changed, on a page with 250 of them (about
        # 6 lines with logits): without the noise of uncertain places a much lower limit, far above a library change
        'text_change_c90_ratio': (0.01, ('chars_c90', 250)),
        # F1 of the ALTO words below 0.67: about a third of the page's words moved, as for the layout's lines
        'alto_words_f1': (0.67, ('base_lines', 10)),
    },
}
HEAVY_PAGE_LIMITS['DECODER'] = HEAVY_PAGE_LIMITS['OCR']

# OCR: a frame (step) of a line's logits changed when its probabilities changed by more than FRAME_CHANGE (total
# variation, 0 to 1). A change of libraries keeps a transformer's frames within it; in a CTC model it changes a fraction
# of a per cent of the frames by more, flips of the most likely character (blank and a letter one frame apart)
FRAME_CHANGE = 0.1

# OCR, DECODER: a line's confidence (0 to 1) changed when by more than CONF_CHANGE, on lines with the same text (where the
# text changed, the confidence follows it and the text measures tell): a change of libraries moves about a per cent
# of them beyond it, almost all of them only a little. A line with a confidence on one side only changed by 1
CONF_CHANGE = 0.01

# OCR: the text change counted only where both sides were sure of the characters, to set apart the noise of uncertain
# places (a slightly different crop tipping a close call): per level, the edits whose characters all have at least that
# confidence (pero-ocr's character confidence, char_confidences) over the base characters that have it, on the lines
# with logits on both sides (the full logits, or the sparse ones where only they are); 0: every character, the plain
# text change on those lines. Under a change of libraries the change falls with the level, to none in the CTC models
# at 0.9 (in a transformer an early change carries on in the decoded text)
CONF_LEVELS = (0, 0.5, 0.8, 0.9)

# LINE_CROPPER: a crop drifted (can influence OCR) when more than CROP_PIXEL_SHARE of its pixels differ by more than
# CROP_DRIFT_LEVELS grey levels, and changed visibly (a person can tell) when by more than CROP_VISIBLE_LEVELS (about 6 %
# of the range). A change of libraries leaves pixels off by 1-2 levels of rounding, often many of a crop's pixels:
# hence a crop drifts only beyond 2 levels.
CROP_DRIFT_LEVELS = 2
CROP_VISIBLE_LEVELS = 16
CROP_PIXEL_SHARE = 0.01


def heavy(row, stage):
    """The measures of a page over HEAVY_PAGE_LIMITS of its stage."""
    def big_enough(least):
        return not least or float(row.get(least[0]) or 0) >= least[1]
    return [k for k, (limit, least) in HEAVY_PAGE_LIMITS[stage].items()
            if row.get(k) not in (None, '') and big_enough(least) and over(k, row[k], limit)]


# Reading the records

def records_root(value, results):
    """(folder, label) of --base or --new: a free run's folder, or a commit's records in results."""
    if os.path.isdir(value):
        return value, os.path.basename(os.path.normpath(value))
    if not results:
        sys.exit(f'{value} is not a folder, and no --results (PERO_INFERENCE) to find a commit in')
    folder = os.path.join(results, value)
    if not os.path.isdir(folder):
        sys.exit(f'no records of {value} in {results}')
    return folder, value


def units_of(records):
    """{'<STAGE>/<unit>': folder} of the complete units (with engine.json)."""
    out = {}
    for stage in STAGES:
        d = os.path.join(records, stage)
        if os.path.isdir(d):
            for name in sorted(os.listdir(d)):
                if os.path.isfile(os.path.join(d, name, 'engine.json')):
                    out[f'{stage}/{name}'] = os.path.join(d, name)
    return out


def read_json(path):
    with open(path) as f:
        return json.load(f)


def pages_tsv(folder):
    """{page: row} of a unit's pages.tsv ({} when it has none, e.g. a derived unit)."""
    path = os.path.join(folder, 'pages.tsv')
    if not os.path.isfile(path):
        return {}
    with open(path, newline='') as f:
        return {r['page']: r for r in csv.DictReader(f, delimiter='\t')}


def annotated(dataset):
    """{page: {line_id: [(test list, reference)]}} of the benchmark's test lists, {} without them."""
    if not dataset or not os.path.isdir(os.path.join(dataset, 'test_lists')):
        return {}
    out = defaultdict(lambda: defaultdict(list))
    for name, refs in load_lists(dataset).items():
        for page, line_id, ref in refs:
            out[page][line_id].append((name, ref))
    return out


def page_lists(dataset):
    """{page list: set of pages} of the benchmark, {} without its data."""
    d = os.path.join(dataset, 'page_lists') if dataset else None
    if not d or not os.path.isdir(d):
        return {}
    out = {}
    for f in sorted(os.listdir(d)):
        if f.endswith('.page_list'):
            with open(os.path.join(d, f)) as fh:
                out[f[:-len('.page_list')]] = {s.strip() for s in fh if s.strip() and not s.startswith('#')}
    return out


# Per page comparisons: each returns the sums of one page, which are added up per page list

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
    import numpy as np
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


# LAYOUT_PARSER, precision / recall / F1. Pairs of the assignment with IoU >= PAIR_IOU are valid (the others count as
# no pair); a valid pair is a TP when it did not move substantially, measured in the size of its text, the height h
# (up + down) of the base line: its baseline drifted (mean distance of the two baselines) by at most DRIFT_REL h, no
# part of it (Hausdorff distance of the baselines: a cut or extended end) by more than HAUSDORFF_REL h, and h changed
# by at most HEIGHT_REL. A region (no baseline, no heights): the Hausdorff distance of the outlines by at most
# REGION_HAUSDORFF_REL of the median h of its lines (of the page's lines when it has none). FN: base lines without a
# TP (moved or without a valid pair), FP: only new lines without a valid pair (elsewhere on the page): a moved line
# is not an FP, it just did not pass as a TP. P = TP / (TP + FP), R = TP / base, F1 = 2PR / (P + R). IoU alone would not do: a fragment of a line 25 px long falls under IoU 0.95 when it
# moves by 2 px. First guesses, to be tuned.
PAIR_IOU = 0.5
DRIFT_REL = 0.05
HAUSDORFF_REL = 0.5
HEIGHT_REL = 0.05
REGION_HAUSDORFF_REL = 0.5
SAMPLE_PX = 2.0  # the step of the points sampled along a baseline or outline
# OCR, DECODER: an ALTO word (paired as layout lines, PAIR_IOU) moved when the shifts of its start and end add up to more
# than WORD_SHIFT_REL of its line's height h, plus WORD_LENGTH_CHARS average character widths of the base word per
# character its length changed. Under a change of libraries a word of the same length shifts by about a CTC frame
# (more in a decoder), and WORD_LENGTH_CHARS lets almost every word of another length pass. A character is about a third
# of the line height wide
WORD_SHIFT_REL = 0.25
WORD_LENGTH_CHARS = 2
# Only words the engine was sure of count (ALTO WC >= WORD_CONF; a pair: both): words output where the page has no
# text (bleed-through, a page number a transformer filled with a hallucinated sentence) differ between runs at
# a low confidence, real words at about 1.0; a few per cent of the words are below 0.5
WORD_CONF = 0.5


def distances(a, b):
    """(mean, max) distance between two curves: of points sampled every SAMPLE_PX along each to the other, both
    directions together (the max is the Hausdorff distance)."""
    import numpy as np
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


def output_kinds(folder, name):
    """The versions of an output (logits, alto, page_xml) a unit keeps: '<name>' (every line) and 'name.1in<N>'."""
    pattern = re.escape(name) + r'(\.1in\d+)?'
    return {f for f in os.listdir(folder) if re.fullmatch(pattern, f)} if os.path.isdir(folder) else set()


def output_folder(name, *folders):
    """The version of an output all the folders keep: the full one, else a sparse one, else None."""
    common = set.intersection(*(output_kinds(f, name) for f in folders))
    if name in common:
        return name
    return sorted(common)[0] if common else None


def logits_folder(base, new):
    """The logits both units keep: 'logits', else a sparse 'logits.1in<N>' both have, else None."""
    return output_folder('logits', base, new)


def _tag(el):
    return el.tag.rsplit('}', 1)[-1]


def read_alto(folder, kind, page):
    """{line id: (height, [(word, start, end, top, bottom, confidence)])} of a page's ALTO, {} without it (a word
    without WC: confidence 1)."""
    import xml.etree.ElementTree as ET
    path = os.path.join(folder, kind, page + '.xml') if kind else None
    if not path or not os.path.isfile(path):
        return {}
    out = {}
    for el in ET.parse(path).iter():
        if _tag(el) == 'TextLine':
            line_id = el.get('ID', '')
            line_id = line_id[len('line_'):] if line_id.startswith('line_') else line_id
            words = [(w.get('CONTENT') or '', float(w.get('HPOS')), float(w.get('HPOS')) + float(w.get('WIDTH')),
                      float(w.get('VPOS')), float(w.get('VPOS')) + float(w.get('HEIGHT')), float(w.get('WC') or 1))
                     for w in el if _tag(w) == 'String']
            out[line_id] = (float(el.get('HEIGHT') or 0), words)
    return out


def read_pagexml_text(folder, kind, page):
    """{line id: text} of a page's PAGE XML, {} without it."""
    import xml.etree.ElementTree as ET
    path = os.path.join(folder, kind, page + '.xml') if kind else None
    if not path or not os.path.isfile(path):
        return {}
    out = {}
    for el in ET.parse(path).iter():
        if _tag(el) == 'TextLine':
            equiv = [x for x in el if _tag(x) == 'TextEquiv']
            uni = [x for x in equiv[0] if _tag(x) == 'Unicode'] if equiv else []
            out[el.get('id')] = (uni[0].text or '') if uni else ''
    return out


def compare_alto_words(wa, wb, h, sums, drawn):
    """Adds a line's ALTO words, as layout lines are compared: paired by the overlap of their spans (the assignment
    with the largest total IoU, valid from PAIR_IOU); a valid pair is a TP when the shifts of its start and end add up
    to at most WORD_SHIFT_REL h, plus WORD_LENGTH_CHARS of the base word's average character width per character its
    length changed (a changed text draws a wider or narrower box), else it moved. Only words the engine was sure of
    count (WC >= WORD_CONF; a pair: both): an unsure word, output where the page may have no text, is left out, though
    paired with the others, so that it takes no real word's counterpart. drawn: {'base', 'new': [(box, status)]} for the
    page's image, status tp, moved, fn (base), fp (new) or unsure."""
    from scipy.optimize import linear_sum_assignment
    for k in ('_words_base', '_words_new', '_words_tp', '_words_moved'):
        sums.setdefault(k, 0)
    status_a = ['fn' if w[5] >= WORD_CONF else 'unsure' for w in wa]
    status_b = ['fp' if w[5] >= WORD_CONF else 'unsure' for w in wb]
    if wa and wb and h > 0:
        iou = np.zeros((len(wa), len(wb)))
        for i, (_, sa, ea, *_) in enumerate(wa):
            for j, (_, sb, eb, *_) in enumerate(wb):
                union = max(ea, eb) - min(sa, sb)
                iou[i, j] = max(0.0, min(ea, eb) - max(sa, sb)) / union if union > 0 else 0.0
        for i, j in zip(*linear_sum_assignment(iou, maximize=True)):
            if iou[i, j] < PAIR_IOU:
                continue
            (ta, sa, ea, _, _, qa), (tb, sb, eb, _, _, qb) = wa[i], wb[j]
            if min(qa, qb) < WORD_CONF:
                status_a[i] = status_b[j] = 'unsure'
                continue
            char = (ea - sa) / max(1, len(ta))
            tolerance = WORD_SHIFT_REL * h + WORD_LENGTH_CHARS * char * abs(len(tb) - len(ta))
            status_a[i] = status_b[j] = 'tp' if abs(sa - sb) + abs(ea - eb) <= tolerance else 'moved'
            sums['_words_tp' if status_a[i] == 'tp' else '_words_moved'] += 1
    sums['_words_base'] += sum(st != 'unsure' for st in status_a)
    sums['_words_new'] += sum(st != 'unsure' for st in status_b)
    for side, words, status in (('base', wa, status_a), ('new', wb, status_b)):
        drawn[side] += [((w[1], w[3], w[2], w[4]), st) for w, st in zip(words, status)]


def outputs_mismatch(texts, pagexml, alto, full_alto):
    """(lines checked, lines whose outputs disagree) of one side's page: the PAGE XML text and the ALTO words of a
    line against its text in the records (the words: split at white space; a line without words may be missing in
    ALTO). Of sparse outputs only the lines they hold."""
    checked = bad = 0
    for i, t in texts.items():
        in_px, in_alto = i in pagexml, i in alto
        if not in_px and not (in_alto or (full_alto and t.split())):
            continue
        checked += 1
        if in_px and pagexml[i] != t:
            bad += 1
        elif in_alto and [w[0] for w in alto[i][1]] != t.split():
            bad += 1
        elif not in_alto and full_alto and t.split():
            bad += 1
    return checked, bad


class _Unpickler(pickle.Unpickler):
    """Reads logits pickled under numpy 2 (numpy._core) also under numpy 1 (numpy.core), so that records of two
    environments can be compared in either."""
    def find_class(self, module, name):
        if module.startswith('numpy._core'):
            try:
                __import__(module)
            except ImportError:
                module = 'numpy.core' + module[len('numpy._core'):]
        return super().find_class(module, name)


def load_logits(folder, kind, page):
    """({line id: its logits}, {line id: its charset}) of a page's stored logits."""
    path = os.path.join(folder, kind, page + '.logits')
    if not os.path.isfile(path):
        return {}, {}
    with open(path, 'rb') as f:
        data = _Unpickler(f).load()
    logits = {k: v for k, v in data.items() if k not in ('line_characters', 'logit_coords') and v is not None}
    return logits, data.get('line_characters') or {}


def char_confidences(line_id, text, logits, characters):
    """The confidence of every character of a line's text from its logits, as pero-ocr computes them for the line
    confidence (CTC: its probability minus that of its strongest rival in its frames; transformer: its probability);
    None when they cannot be computed."""
    from pero_ocr.core.confidence_estimation import get_character_confidences
    from pero_ocr.core.layout import TextLine
    try:
        conf = get_character_confidences(TextLine(id=line_id, transcription=text, logits=logits,
                                                  characters=characters))
    except Exception:
        return None
    return conf if len(conf) == len(text) else None


def conf_key(level):
    return f'text_change_c{round(level * 100)}_ratio'


def confident_edits(ta, tb, qa, qb, sums):
    """Adds a line's edits and base characters per CONF_LEVELS: an edit counts at a level when every character it
    involves is at least as confident on its side (changed: both, lost: base's, added: new's)."""
    ops = Levenshtein.editops(ta, tb)
    for level in CONF_LEVELS:
        k = conf_key(level)
        sums[f'_{k}_chars'] = sums.get(f'_{k}_chars', 0) + int((qa >= level).sum())
        sums[f'_{k}_edits'] = sums.get(f'_{k}_edits', 0) + sum(
            (qa[i] >= level and qb[j] >= level) if op == 'replace' else (qa[i] >= level) if op == 'delete'
            else (qb[j] >= level) for op, i, j in ops)


def logprobs(sparse):
    """(log-probabilities, stored) of a line's stored logits, as pero-ocr computes them (the entries not stored, of
    probability below 1e-4, filled with -80)."""
    dense = sparse.toarray().astype(np.float64)
    stored = dense != 0
    dense[~stored] = -80
    dense -= dense.max(axis=1, keepdims=True)
    return dense - np.log(np.exp(dense).sum(axis=1, keepdims=True)), stored


def frame_changes(a, b):
    """The change of every frame (step) of a line's logits: the total variation of its probabilities, 1/2 sum |p_new -
    p_base|, 0 to 1; None when the shapes differ. In probabilities, not log-probabilities: a CTC frame whose most likely
    character flips (blank and a letter swapping by one frame, the text the same) changes its log-probabilities by ~8,
    the small probabilities of noise hardly at all."""
    (la, _), (lb, _) = logprobs(a), logprobs(b)
    if la.shape != lb.shape:
        return None
    return 0.5 * np.abs(np.exp(la) - np.exp(lb)).sum(axis=1)


ANN_KEYS = ('ann_lines', 'ann_lines_changed', 'ann_ref_chars', 'ann_edits', 'ann_errors_base', 'ann_errors_new')


def compare_annotated(a, b, refs):
    """{test list or ALL: sums} over the annotated lines of a page (ALL: every annotated line once)."""
    out = {}
    for line_id, entries in refs.items():
        ta, tb = (a.get(line_id) or ('', ''))[0], (b.get(line_id) or ('', ''))[0]
        ref = entries[0][1]
        one = dict(ann_lines=1, ann_lines_changed=int(ta != tb), ann_ref_chars=len(ref),
                   ann_edits=Levenshtein.distance(ta, tb), ann_errors_base=Levenshtein.distance(clean(ta), ref),
                   ann_errors_new=Levenshtein.distance(clean(tb), ref))
        for name in {n for n, _ in entries} | {ALL}:
            add(out.setdefault(name, {}), one)
    return out


def compare_text_page(base, new, page, kind, refs, logits_dirs=None, outputs=None):
    a = {i: (t, c) for i, t, c in read_page(base, page)}
    b = {i: (t, c) for i, t, c in read_page(new, page)}
    sums = dict(base_lines=len(a), new_lines=len(b), lines_lost=0, lines_added=0, _lines_changed=0, base_chars=0,
                edits=0, _conf_lines=0, _conf_changed=0, conf_change_max=0.0)
    for i in a:
        if i not in b:
            sums['lines_lost'] += 1
            continue
        (ta, ca), (tb, cb) = a[i], b[i]
        sums['base_chars'] += len(ta)
        if ta == tb and (ca or cb):
            d = abs(float(ca) - float(cb)) if ca and cb else 1.0
            sums['_conf_lines'] += 1
            sums['_conf_changed'] += d > CONF_CHANGE
            sums['conf_change_max'] = max(sums['conf_change_max'], round(d, 6))
        if ta != tb:
            sums['edits'] += Levenshtein.distance(ta, tb)
            sums['_lines_changed'] += 1
    for i in b:
        if i not in a:
            sums['lines_added'] += 1
    # every line of the page (base order, then the new ones), aligned: its two files; none when no text differs
    aligned = [(i, (a.get(i) or ('',))[0], (b.get(i) or ('',))[0]) for i in list(a) + [i for i in b if i not in a]]
    differ = aligned if any(ta != tb for _, ta, tb in aligned) else []
    words = dict(base=[], new=[])
    if outputs:
        # ALTO words of the lines both output, compared as layout lines
        alto_kind = outputs['alto']
        aa, ab = read_alto(base, alto_kind, page), read_alto(new, alto_kind, page)
        sums.update(_words_base=0, _words_new=0, _words_tp=0, _words_moved=0)
        for i in aa.keys() & ab.keys():
            compare_alto_words(aa[i][1], ab[i][1], aa[i][0], sums, words)
        # each side alone: its outputs agree with its records
        for side, folder, texts in (('base', base, a), ('new', new, b)):
            own = outputs[side]
            checked, bad = outputs_mismatch({i: t for i, (t, _) in texts.items()},
                                            read_pagexml_text(folder, own['page_xml'], page),
                                            read_alto(folder, own['alto'], page), own['alto'] == 'alto')
            sums[f'_outputs_lines_{side}'] = checked
            sums[f'_outputs_mismatch_{side}'] = bad
    if kind and logits_dirs:
        # a decoder: the logits of its OCR run (it writes none of its own) behind the text it decoded from them; only
        # the text change by the confidence of the characters
        (la, ca), (lb, cb) = (load_logits(d, kind, page) for d in logits_dirs)
    elif kind:
        # only lines with the same text: a transformer's logits follow its decoded text, and where the text changed
        # the text measures already tell
        (la, ca), (lb, cb) = load_logits(base, kind, page), load_logits(new, kind, page)
        same = [i for i in la.keys() & lb.keys() if i in a and i in b and a[i][0] == b[i][0]]
        changes = [frame_changes(la[i], lb[i]) for i in same]
        # the lines whose logits have another shape, per dimension (not compared): their length (frames, steps) and
        # their charset (symbols)
        sums['_logits_lines'] = len(same)
        sums['_logits_length_changed'] = sum(la[i].shape[0] != lb[i].shape[0] for i in same)
        # the charset: its characters and their order, on every line both output with logits on both sides (a swapped
        # charset keeps its size)
        paired = [i for i in la.keys() & lb.keys() if i in a and i in b]
        sums['_charset_lines'] = len(paired)
        sums['_logits_charset_changed'] = sum(la[i].shape[1] != lb[i].shape[1] or list(ca.get(i) or [])
                                              != list(cb.get(i) or []) for i in paired)
        changes = [c for c in changes if c is not None]
        sums['_frames'] = sum(len(c) for c in changes)
        sums['_frames_changed'] = sum(int((c > FRAME_CHANGE).sum()) for c in changes)
    if kind:
        # the text change by the confidence of the characters, on every line both output with logits on both sides
        sums['conf_lines_failed'] = 0
        for i in la.keys() & lb.keys():
            if i not in a or i not in b:
                continue
            (ta, _), (tb, _) = a[i], b[i]
            qa = char_confidences(i, ta, la[i], ca.get(i))
            qb = qa if ta == tb else char_confidences(i, tb, lb[i], cb.get(i))
            if qa is None or qb is None:
                sums['conf_lines_failed'] += 1
                continue
            confident_edits(ta, tb, qa, qb, sums)
    # for the page's files: the lines when the text differs, the ALTO words when one did not pass
    drawn = dict(text=differ, words=words if any(st in ('moved', 'fn', 'fp') for side in words.values()
                                                 for _, st in side) else None)
    return sums, drawn, compare_annotated(a, b, refs) if refs else {}


# Adding up

SUM_MAX = {'regions_hausdorff_max_rel', 'lines_drift_max_rel', 'lines_hausdorff_max_rel',
           'lines_height_max_rel', 'conf_change_max', 'crop_drift_max', 'crop_visible_max',
           'gpu_peak_mb_diff'}


def add(total, sums):
    for k, v in sums.items():
        if v is None:
            total.setdefault(k, None)
        elif k in SUM_MAX:
            total[k] = v if total.get(k) is None else max(total[k], v)
        else:
            total[k] = total.get(k, 0) + v


# The columns of infer.py's pages.tsv that are not compared: the sizes of the layout's input, which follow from the
# image and the engine's settings
INFER_SKIP = {'page', 'image_px', 'pass1_px', 'pass2_px'}


def infer_diffs(page, base_rows, new_rows):
    """{<column>_diff: |new - base|} of the numeric columns of infer.py's pages.tsv for a page (seconds, peak GPU
    memory, lines, characters, ...)."""
    a, b = base_rows.get(page), new_rows.get(page)
    if not a or not b:
        return {}
    out = {}
    for k in a:
        if k in INFER_SKIP or k not in b:
            continue
        try:
            d = abs(float(b[k]) - float(a[k]))
        except (TypeError, ValueError):
            continue
        out[f'{k}_diff'] = round(d, 3) if k == 'seconds' else int(d) if d.is_integer() else d
    return out


def ratio(a, b):
    return round(a / b, 6) if b else (0.0 if not a else 1.0)


def measures(stage, t):
    """The judged and reported measures of a row from its sums."""
    if stage in ('OCR', 'DECODER'):
        out = dict(text_change_ratio=ratio(t.get('edits', 0), t.get('base_chars', 0)),
                   lines_changed_ratio=ratio(t.get('_lines_changed', 0), t.get('base_lines', 0)),
                   lost_added_lines_ratio=ratio(t.get('lines_lost', 0) + t.get('lines_added', 0), t.get('base_lines', 0)))
        if t.get('_conf_lines'):
            out['conf_changed_ratio'] = round(t['_conf_changed'] / t['_conf_lines'], 6)
        for level in CONF_LEVELS:
            k = conf_key(level)
            if t.get(f'_{k}_chars') is not None:
                out[k] = ratio(t[f'_{k}_edits'], t[f'_{k}_chars'])
        if t.get('_text_change_c90_ratio_chars') is not None:  # the size of the page for its HEAVY limit
            out['chars_c90'] = t['_text_change_c90_ratio_chars']
        if t.get('_logits_lines'):
            out['logits_length_changed_ratio'] = ratio(t['_logits_length_changed'], t['_logits_lines'])
        if t.get('_charset_lines'):
            out['logits_charset_changed_ratio'] = ratio(t['_logits_charset_changed'], t['_charset_lines'])
        if t.get('_words_base') is not None:
            tp, moved, nb, nn = (t.get(k, 0) for k in ('_words_tp', '_words_moved', '_words_base', '_words_new'))
            fp = nn - tp - moved
            p, r = (tp / (tp + fp) if tp + fp else 1.0), (tp / nb if nb else 1.0)
            out.update(alto_words_precision=round(p, 5), alto_words_recall=round(r, 5),
                       alto_words_f1=round(2 * p * r / (p + r), 5) if p + r else 0.0,
                       alto_words_fn=nb - tp, alto_words_moved=moved, alto_words_fp=fp)
        for side in ('base', 'new'):
            if t.get(f'_outputs_lines_{side}'):
                out[f'outputs_mismatch_{side}_ratio'] = ratio(t[f'_outputs_mismatch_{side}'],
                                                              t[f'_outputs_lines_{side}'])
        if t.get('_frames'):
            out['frames_changed_ratio'] = round(t['_frames_changed'] / t['_frames'], 6)
        if t.get('ann_lines'):
            chars = t['ann_ref_chars']
            out.update(ann_text_change_ratio=ratio(t['ann_edits'], chars), cer_base=ratio(t['ann_errors_base'], chars),
                       cer_new=ratio(t['ann_errors_new'], chars))
            out['cer_change'] = round(out['cer_new'] - out['cer_base'], 6)
        return out
    if stage == 'LAYOUT_PARSER':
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
    pairs = t.get('crop_pairs', 0)
    return dict(lost_added_crops_ratio=ratio(t.get('_crops_lost_added', 0), t.get('base_lines', 0)),
                crops_differing_ratio=ratio(t.get('_crops_differing', 0), pairs),
                crops_drifted_ratio=ratio(t.get('_crops_drifted', 0), pairs),
                crops_visible_ratio=ratio(t.get('_crops_visible', 0), pairs),
                crops_height_changed_ratio=ratio(t.get('_crops_height_changed', 0), pairs),
                crops_width_changed_ratio=ratio(t.get('_crops_width_changed', 0), pairs))


def resources(pages, base_rows, new_rows):
    """new / base of the seconds and the peak GPU memory over the pages both have rows for."""
    both = [p for p in pages if p in base_rows and p in new_rows]

    def total(rows, key, f):
        vals = [float(rows[p][key]) for p in both if rows[p].get(key) not in (None, '')]
        return f(vals) if vals else None
    out = {}
    for key, f in (('seconds', sum), ('gpu_peak_mb', max)):
        a, b = total(base_rows, key, f), total(new_rows, key, f)
        out[f'{key}_ratio'] = round(b / a, 3) if a and b is not None else None
    return out


def rounded(sums):
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in sums.items()}


def compare_unit(uid, base, new, lists, refs, dataset=None, folder=None):
    """The rows of a unit: per page list and per page; with folder, what differs on its WARN and HEAVY pages in
    <folder>/pages_that_differ*/: an image (layout, cropper; OCR, decoder: the ALTO words) or the lines whose text
    differs (OCR, decoder)."""
    stage = uid.split('/')[0]
    base_rows, new_rows = pages_tsv(base), pages_tsv(new)
    if stage in ('OCR', 'DECODER'):
        pa, pb = held_pages(base), held_pages(new)
    elif stage == 'LAYOUT_PARSER':
        def xmls(f):
            d = os.path.join(f, 'page_xml')
            return {x[:-4] for x in os.listdir(d) if x.endswith('.xml') and not x.startswith('.')} if os.path.isdir(d) else set()
        pa, pb = xmls(base), xmls(new)
    else:
        pa, pb = set(base_rows), set(new_rows)
    pages = sorted(pa & pb)
    txns, kind = (None, None), None
    if stage == 'LINE_CROPPER':
        import lmdb
        envs = [lmdb.open(os.path.join(f, CROPS), readonly=True, lock=False, subdir=True)
                if os.path.isdir(os.path.join(f, CROPS)) else None for f in (base, new)]
        txns = tuple(e.begin() if e is not None else None for e in envs)
    logits_dirs = None
    if stage == 'OCR':
        kind = logits_folder(base, new)
    elif stage == 'DECODER':
        # DECODER/<lm>@<ocr>@<cropper> decodes the logits of OCR/<ocr>@<cropper> of the same records
        logits_dirs = tuple(os.path.join(os.path.dirname(os.path.dirname(f)), 'OCR', uid.split('@', 1)[1])
                            for f in (base, new))
        kind = logits_folder(*logits_dirs)

    outputs = None
    if stage in ('OCR', 'DECODER'):
        def own(folder):
            return {name: output_folder(name, folder) for name in ('alto', 'page_xml')}
        outputs = dict(alto=output_folder('alto', base, new), base=own(base), new=own(new))

    page_rows, ann, drawn = [], {}, {}
    for page in pages:
        if stage in ('OCR', 'DECODER'):
            sums, drawn[page], ann[page] = compare_text_page(base, new, page, kind, refs.get(page), logits_dirs,
                                                             outputs)
        elif stage == 'LAYOUT_PARSER':
            sums, drawn[page] = compare_layout_page(base, new, page)
        else:
            sums, drawn[page] = compare_crops_page(page, base_rows, new_rows, *txns)
        sums.update(infer_diffs(page, base_rows, new_rows))
        if stage == 'LINE_CROPPER':  # the count of the lines cropped: lost_added_crops_ratio tells which
            sums.pop('lines_diff', None)
        page_rows.append((page, sums))

    groups = {ALL: pages}
    for name, members in lists.items():
        sel = [p for p in pages if p in members]
        if sel:
            groups[name] = sel
    by_page = dict(page_rows)
    list_rows = []
    for name, sel in groups.items():
        total = {}
        for p in sel:
            add(total, by_page[p])
            if p in ann and name in ann[p]:
                add(total, ann[p][name])
        row = dict(dict(unit=uid, page_list=name, pages=len(sel)), **rounded(total))
        row.update(measures(stage, total), **resources(sel, base_rows, new_rows))
        row['verdict'], row['why'] = judge(row, stage, can_fail=name == ALL)
        list_rows.append(row)
    pages_out, heavy_of = [], {}
    for p, sums in page_rows:
        sums = dict(sums, **ann.get(p, {}).get(ALL, {}))
        row = dict(dict(unit=uid, page=p), **rounded(sums))
        row.update(measures(stage, sums))
        row['verdict'], row['why'] = judge(row, stage, can_fail=False)
        heavy_of[p] = heavy(row, stage)
        if heavy_of[p]:
            row['verdict'] = HEAVY
        pages_out.append(row)
    if folder:
        for r in pages_out:
            if r['verdict'] in (WARN, HEAVY) and drawn.get(r['page']):
                path = os.path.join(folder, DIFFER, r['page'])
                text_path, alto_path = (os.path.join(folder, d, r['page']) for d in (DIFFER_TEXT, DIFFER_ALTO))
                if stage == 'LAYOUT_PARSER':
                    draw_layout(path + '.png', r['page'], drawn[r['page']], dataset, r)
                elif stage == 'LINE_CROPPER':
                    draw_crops(path + '.png', r['page'], drawn[r['page']], *txns, r)
                else:
                    if drawn[r['page']]['text']:
                        write_differ(text_path, drawn[r['page']]['text'])
                    # the words only when the page warns or is HEAVY because of them
                    if drawn[r['page']]['words'] and ('alto_words_f1' in (r.get('why') or '').split()
                                                      or (r['verdict'] == HEAVY and 'alto_words_f1' in heavy_of[r['page']])):
                        draw_words(alto_path + '.png', r['page'], drawn[r['page']]['words'], dataset, r)
    only = dict(pages_base_only=len(pa - pb), pages_new_only=len(pb - pa))
    return list_rows, pages_out, only, (kind or '')


# What differs on the WARN and HEAVY pages, next to pages.tsv, to see at a glance: an image (layout, cropper) or the
# lines whose text differs (OCR, decoder). They show the pages' content: only for the private records, never referred
# to from summary.md.

DIFFER = 'pages_that_differ'                                  # LAYOUT_PARSER, LINE_CROPPER
DIFFER_TEXT = 'pages_that_differ_in_text'                     # OCR, DECODER: the text of base and new
DIFFER_ALTO = 'pages_that_differ_in_alto_alignment'           # OCR, DECODER: the ALTO words of base and new


def write_differ(path, lines):
    """A page's text as two files, <page>.base.txt and <page>.new.txt, to compare with a diff tool (meld): every line of
    the page as `line_id<TAB>text`, the same lines in the same order in both (empty text: a line only the other side
    output)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for side, k in (('base', 1), ('new', 2)):
        with open(f'{path}.{side}.txt', 'w', encoding='utf-8') as f:
            f.writelines(f'{line[0]}\t{line[k]}\n' for line in lines)

IMAGE_CROPS = 30          # at most this many crops on a page's image, the most drifted first
PANEL_HEIGHT = 1600       # a layout image: each side scaled to at most this height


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
    head = caption(max(b.shape[1] for b in blocks), f"{page}  {row['verdict']}  {row.get('why') or ''}  crops drifted {len(items)}"
                          + (f", the first {IMAGE_CROPS} shown" if len(items) > IMAGE_CROPS else '')
                          + f"  rows: base, new, where they differ (red: by more than {CROP_DRIFT_LEVELS} grey levels, "
                            f"dark red: by more than {CROP_VISIBLE_LEVELS})")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, stack([head] + blocks, max(b.shape[1] for b in [head] + blocks)))


def page_image(dataset, page):
    import cv2
    import glob
    if not dataset:
        return None
    for f in sorted(glob.glob(os.path.join(dataset, 'images', glob.escape(page) + '.*'))):
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        if img is not None:
            return img
    return None


# (BGR colour, thickness): the same (TP) thin, the rest thick
LINE_STYLE = {'tp': ((60, 160, 60), 1), 'moved': ((0, 140, 255), 3), 'fn': ((0, 0, 230), 3), 'fp': ((0, 0, 230), 3)}
WORD_STYLE = dict(LINE_STYLE, unsure=((150, 150, 150), 1))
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
    scale = min(1.0, PANEL_HEIGHT / img.shape[0])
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
    head = caption(body.shape[1], f"{page}  {row['verdict']}  {row.get('why') or ''}  thin: the same; thick: moved "
                                  "(orange), no counterpart (red); regions purple when not the same")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, np.vstack([head, body]))


def draw_words(path, page, words, dataset, row):
    """The page twice, base and new side by side, with their ALTO words: thin when the same (TP), thick when they
    moved (orange) or have no counterpart (red); lines the other side did not output are not drawn."""
    import cv2
    img = page_image(dataset, page)
    if img is None:  # no benchmark data: a white page as large as the words
        boxes = [b for side in words.values() for b, _ in side]
        x1 = int(max(b[2] for b in boxes)) + 20 if boxes else 1000
        y1 = int(max(b[3] for b in boxes)) + 20 if boxes else 1000
        img = np.full((y1, x1, 3), 255, np.uint8)
    scale = min(1.0, PANEL_HEIGHT / img.shape[0])
    background = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img.copy()
    background = (background * 0.6 + 255 * 0.4).astype(np.uint8)
    panels = []
    for side in ('base', 'new'):
        canvas = background.copy()
        for status in ('unsure', 'tp', 'moved', 'fn', 'fp'):  # what did not pass on top
            colour, width = WORD_STYLE[status]
            for box, st in words[side]:
                if st == status:
                    x0, y0, x1, y1 = (int(round(v * scale)) for v in box)
                    cv2.rectangle(canvas, (x0, y0), (x1, y1), colour, width, cv2.LINE_AA)
        n = {st: sum(s == st for _, s in words[side]) for st in ('moved', 'fn', 'fp')}
        label = f"{side}: words moved {n['moved']}, " + (f"FN {n['fn']}" if side == 'base' else f"FP {n['fp']}")
        panels.append(np.vstack([caption(canvas.shape[1], label), canvas]))
    gap = np.full((panels[0].shape[0], 12, 3), 255, np.uint8)
    body = np.hstack([panels[0], gap, panels[1]])
    head = caption(body.shape[1], f"{page}  {row['verdict']}  {row.get('why') or ''}  ALTO words, thin: the same "
                                  f"(grey: unsure, WC < {WORD_CONF}, not counted); thick: moved (orange), no counterpart (red)")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, np.vstack([head, body]))


# Writing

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


# Logits compatibility: pero-ocr's logits files are pickles of scipy sparse matrices holding numpy arrays, and a pickle
# names the modules of the classes it holds. Two renames break them across versions (checked by loading the files in
# both directions): numpy 2.0 renamed numpy.core to numpy._core (no numpy 1.x, not even 1.26, loads numpy 2's
# pickles; numpy 2 loads numpy 1's through a deprecated alias), and scipy 1.8 moved the sparse classes to private
# modules (scipy.sparse.csc -> scipy.sparse._csc; older scipy loads neither; newer scipy loads the old names through
# deprecated modules, to be removed in scipy 2.0).
RENAMES = (
    # (library, the new module prefix, the old one, the release that renamed it)
    ('numpy', 'numpy._core', 'numpy.core', (2, 0)),
    ('scipy', 'scipy.sparse._', 'scipy.sparse.', (1, 8)),
)


def pickle_modules(path):
    """The numpy and scipy modules a pickle file names."""
    import pickletools
    mods, strings = set(), []
    with open(path, 'rb') as f:
        for op, arg, _ in pickletools.genops(f):
            if op.name == 'GLOBAL':
                mods.add(arg.split(' ')[0])
            elif op.name == 'STACK_GLOBAL' and len(strings) >= 2:
                mods.add(strings[-2])
            elif isinstance(arg, str) and 'UNICODE' in op.name:
                strings.append(arg)
    return {m for m in mods if m.split('.')[0] in ('numpy', 'scipy')}


def logits_modules(records, units, sample=3):
    """The numpy and scipy modules the logits files of the OCR units name (a few files per unit)."""
    mods = set()
    for uid, folder in units.items():
        if not uid.startswith('OCR/'):
            continue
        for kind in sorted(f for f in os.listdir(folder) if re.fullmatch(r'logits(\.1in\d+)?', f)):
            files = sorted(f for f in os.listdir(os.path.join(folder, kind)) if f.endswith('.logits'))[:sample]
            for f in files:
                mods |= pickle_modules(os.path.join(folder, kind, f))
    return mods


def version(env, library):
    """(major, minor) of a library in an environment.json, None when unknown."""
    v = (env.get('packages') or {}).get(library)
    m = re.match(r'(\d+)\.(\d+)', v or '')
    return (int(m.group(1)), int(m.group(2))) if m else None


def logits_compatibility(base_mods, new_mods, env_base, env_new):
    """Warnings, in words, when the logits written in one environment cannot be loaded in the other, or only through
    a deprecated alias that a future release removes."""
    out = []
    sides = (('base', base_mods, env_base, 'new', env_new), ('new', new_mods, env_new, 'base', env_base))
    for side, mods, env, other, other_env in sides:
        for library, new_prefix, old_prefix, renamed in RENAMES:
            reader = version(other_env, library)
            if reader is None:
                continue
            writer_v = (env.get('packages') or {}).get(library)
            reader_v = (other_env.get('packages') or {}).get(library)
            names_new = any(m.startswith(new_prefix) for m in mods)
            names_old = any(m.startswith(old_prefix) and not m.startswith(new_prefix) for m in mods)
            release = '.'.join(map(str, renamed))
            if names_new and reader < renamed:
                out.append(f'Logits written by the {side} environment ({library} {writer_v}) CANNOT BE LOADED by the '
                           f'{other} environment ({library} {reader_v}): they name {new_prefix}*, which {library} < '
                           f'{release} does not have (ModuleNotFoundError). Every reader of these logits on {library} < '
                           f'{release} (a worker or service that loads logits, e.g. for the decoder or alignment) fails '
                           f'on them: move the readers first, or convert the logits for them.')
            if names_old and reader >= renamed:
                out.append(f'Logits written by the {side} environment ({library} {writer_v}) load in the {other} '
                           f'environment ({library} {reader_v}) only through {library}\'s deprecated {old_prefix}* '
                           f'(a DeprecationWarning): once {library} removes it, they will not load. Stored logits '
                           f'written with {library} < {release} have to be converted before readers move to such a '
                           f'{library}.')
    return out


def env_diff(a, b):
    out = []
    for k in sorted(set(a) | set(b)):
        if k == 'packages':
            pa, pb = a.get(k, {}), b.get(k, {})
            for p in sorted(set(pa) | set(pb)):
                if pa.get(p) != pb.get(p):
                    out.append(f'package {p}: {pa.get(p, "–")} -> {pb.get(p, "–")}')
        elif a.get(k) != b.get(k):
            out.append(f'{k}: {a.get(k, "–")} -> {b.get(k, "–")}')
    return out


def registries(records):
    try:
        runs = read_json(os.path.join(records, 'run.json'))
    except (OSError, ValueError):
        return []
    out = []
    for r in runs:
        argv = r.get('argv', [])
        out += [os.path.basename(argv[i + 1]) for i, a in enumerate(argv[:-1]) if a == '--registry']
    return sorted(set(out))


def compare_benchmark(name, base_rec, new_rec, base_label, new_label, dataset, expected):
    lists, refs = page_lists(dataset), annotated(dataset)
    ub, un = units_of(base_rec), units_of(new_rec)
    unit_rows, list_rows, page_rows = [], [], []
    out = os.path.join(new_rec, 'consistency', base_label)
    if os.path.isdir(out):
        import shutil
        shutil.rmtree(out)  # derived from the records: written again completely
    os.makedirs(out)
    for uid in sorted(ub.keys() & un.keys(), key=lambda u: (STAGES.index(u.split('/')[0]), u)):
        stage = uid.split('/')[0]
        print(f'{name}: {uid}', file=sys.stderr)
        lr, pr, only, kind = compare_unit(uid, ub[uid], un[uid], lists, refs, dataset, os.path.join(out, uid))
        ea, eb = read_json(os.path.join(ub[uid], 'engine.json')), read_json(os.path.join(un[uid], 'engine.json'))
        engine_changed = (ea.get('files'), ea.get('config')) != (eb.get('files'), eb.get('config'))
        # the unit's verdict and why: those of its row of all pages; a page list or a page shows where it differs, but
        # on a few pages one noisy line is several per cent, so it does not change the unit's verdict
        total = next(r for r in lr if r['page_list'] == ALL)
        verdict, why = total['verdict'], total['why'].split()
        if verdict == FAIL and any(fnmatch.fnmatch(uid, p) or p in (stage, uid.split('/', 1)[1]) for p in expected):
            verdict = EXPECTED
        unit_rows.append(dict(total, stage=stage, unit=uid.split('/', 1)[1], verdict=verdict, why=' '.join(why),
                              engine_changed=engine_changed, logits=kind, **only))
        list_rows += lr
        page_rows += pr
        write_unit(os.path.join(out, uid), unit_rows[-1], lr, pr)
    env_a = read_json(os.path.join(base_rec, 'environment.json'))
    env_b = read_json(os.path.join(new_rec, 'environment.json'))
    pages_a = read_json(os.path.join(base_rec, 'benchmark.json')).get('pages')
    pages_b = read_json(os.path.join(new_rec, 'benchmark.json')).get('pages')
    compat = logits_compatibility(logits_modules(base_rec, ub), logits_modules(new_rec, un), env_a, env_b)
    info = dict(benchmark=name, base=base_label, new=new_label, environment_differences=env_diff(env_a, env_b),
                logits_compatibility=compat,
                benchmark_pages_differ=pages_a != pages_b, units_base_only=sorted(ub.keys() - un.keys()),
                units_new_only=sorted(un.keys() - ub.keys()), registries_new=registries(new_rec),
                tolerances=TOLERANCES, expected=expected)
    with open(os.path.join(out, 'run.json'), 'w') as f:
        json.dump(info, f, indent=1)
    write_tsv(os.path.join(out, 'units.tsv'), unit_rows, ('stage', 'unit', 'verdict', 'why', 'pages'))
    write_report(os.path.join(out, 'report.md'), info, unit_rows)
    write_summary(os.path.join(out, 'summary.md'), info, unit_rows)
    print(os.path.join(out, 'report.md'))
    return unit_rows, compat


MEASURE_COLS = {
    'OCR': [('text_change_ratio', 'text change (of base chars)'),
            ('text_change_c0_ratio', 'text change, lines with logits'),
            ('text_change_c50_ratio', 'text change, chars conf >= 0.5'),
            ('text_change_c80_ratio', 'text change, chars conf >= 0.8'),
            ('text_change_c90_ratio', 'text change, chars conf >= 0.9'),
            ('lines_changed_ratio', 'lines changed (of base lines)'),
            ('lost_added_lines_ratio', 'lost+added (of base lines)'),
            ('conf_changed_ratio', 'conf changed (same text)'), ('conf_change_max', 'max conf change (same text)'),
            ('frames_changed_ratio', 'logit frames changed (same text)'),
            ('logits_length_changed_ratio', 'logits length changed (same text)'),
            ('logits_charset_changed_ratio', 'logits charset changed (lines with logits)'),
            ('alto_words_f1', 'ALTO words F1'), ('alto_words_moved', 'ALTO words moved'),
            ('alto_words_fn', 'ALTO words FN'), ('alto_words_fp', 'ALTO words FP'),
            ('outputs_mismatch_new_ratio', 'outputs disagree, new (of lines)'),
            ('outputs_mismatch_base_ratio', 'outputs disagree, base (of lines)'),
            ('ann_text_change_ratio', 'annotated: text change (of ref chars)'),
            ('cer_base', 'CER base'), ('cer_new', 'CER new'), ('cer_change', 'CER change')],
    'DECODER': [('text_change_ratio', 'text change (of base chars)'),
                ('text_change_c0_ratio', 'text change, lines with logits'),
                ('text_change_c50_ratio', 'text change, chars conf >= 0.5'),
                ('text_change_c80_ratio', 'text change, chars conf >= 0.8'),
                ('text_change_c90_ratio', 'text change, chars conf >= 0.9'),
                ('lines_changed_ratio', 'lines changed (of base lines)'),
                ('lost_added_lines_ratio', 'lost+added (of base lines)'), ('conf_changed_ratio', 'conf changed (same text)'), ('conf_change_max', 'max conf change (same text)'),
                ('alto_words_f1', 'ALTO words F1'), ('alto_words_moved', 'ALTO words moved'),
                ('alto_words_fn', 'ALTO words FN'), ('alto_words_fp', 'ALTO words FP'),
                ('outputs_mismatch_new_ratio', 'outputs disagree, new (of lines)'),
                ('outputs_mismatch_base_ratio', 'outputs disagree, base (of lines)'),
                ('ann_text_change_ratio', 'annotated: text change (of ref chars)'), ('cer_base', 'CER base'),
                ('cer_new', 'CER new'), ('cer_change', 'CER change')],
    'LAYOUT_PARSER': [('regions_f1', 'regions F1'), ('regions_precision', 'regions P'), ('regions_recall', 'regions R'),
                      ('regions_fn', 'regions FN'), ('regions_moved', 'regions moved'), ('regions_fp', 'regions FP'),
                      ('regions_base_covered', 'regions: base covered'), ('regions_new_covered', 'regions: new covered'),
                      ('lines_f1', 'lines F1'), ('lines_precision', 'lines P'), ('lines_recall', 'lines R'),
                      ('lines_fn', 'lines FN'), ('lines_moved', 'lines moved'), ('lines_fp', 'lines FP'),
                      ('lines_base_covered', 'lines: base covered'), ('lines_new_covered', 'lines: new covered'),
                      ('lines_region_changed', 'lines in another region')],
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
RESOURCE_COLS = ('seconds_diff', 'seconds_ratio', 'gpu_peak_mb_diff', 'gpu_peak_mb_ratio')
STAGE_COLS = {
    'LAYOUT_PARSER': ('regions_f1', 'regions_precision', 'regions_recall', 'regions_fn', 'regions_moved', 'regions_fp',
                      'base_regions',
                      'regions_base_covered', 'regions_new_covered', 'regions_hausdorff_max_rel',
                      'lines_f1', 'lines_precision', 'lines_recall', 'lines_fn', 'lines_moved', 'lines_fp', 'base_lines',
                      'lines_base_covered', 'lines_new_covered', 'lines_drift_max_rel', 'lines_hausdorff_max_rel',
                      'lines_height_max_rel', 'lines_region_changed'),
    'LINE_CROPPER': ('base_lines', 'lost_added_crops_ratio', 'crop_pairs', 'crops_height_changed_ratio', 'crops_width_changed_ratio',
                     'crops_differing_ratio', 'crops_drifted_ratio',
                     'crops_visible_ratio', 'crop_drift_max', 'crop_visible_max'),
    'OCR': ('base_lines', 'text_change_ratio',
            'text_change_c0_ratio', 'text_change_c50_ratio', 'text_change_c80_ratio', 'text_change_c90_ratio',
            'chars_c90', 'conf_lines_failed',
            'lines_changed_ratio', 'lost_added_lines_ratio', 'lines_lost', 'lines_added',
            'conf_changed_ratio', 'conf_change_max',
            'frames_changed_ratio', 'logits_length_changed_ratio', 'logits_charset_changed_ratio',
            'alto_words_f1', 'alto_words_precision', 'alto_words_recall', 'alto_words_fn', 'alto_words_moved',
            'alto_words_fp', 'outputs_mismatch_new_ratio', 'outputs_mismatch_base_ratio',
            'ann_text_change_ratio', 'cer_base', 'cer_new', 'cer_change'),
}
STAGE_COLS['DECODER'] = STAGE_COLS['OCR']


def overall(unit_rows):
    return max((r['verdict'] for r in unit_rows), key=RANK.get, default=PASS)


def severity(stage, row):
    """The sort key of a page within its verdict, the worst first: layout the lower of the two F1, cropper the lost and
    added crops, the visible and drifted ratios; OCR, decoder the text change, the lines lost or added, the logit frames
    changed."""
    def num(k, default):
        return default if row.get(k) in (None, '') else float(row[k])
    if stage == 'LAYOUT_PARSER':
        return (min(num('lines_f1', 1.0), num('regions_f1', 1.0)),)
    if stage == 'LINE_CROPPER':
        return tuple(-num(k, 0.0) for k in ('lost_added_crops_ratio', 'crops_visible_ratio', 'crops_drifted_ratio'))
    return tuple(-num(k, 0.0) for k in ('text_change_ratio', 'lost_added_lines_ratio', 'frames_changed_ratio'))


def write_unit(folder, row, list_rows, page_rows):
    """A unit's folder, at the unit's path in the records: report.md, page_lists.tsv, pages.tsv (pages_that_differ*/
    are written by compare_unit)."""
    stage = row['stage']
    os.makedirs(folder, exist_ok=True)
    # all pages first (the row the unit is judged by), then the page lists
    lists = [r for r in list_rows if r['page_list'] == ALL] + sorted(
        [r for r in list_rows if r['page_list'] != ALL], key=lambda r: (-RANK[r['verdict']], r['page_list']))
    pages = sorted(page_rows, key=lambda r: (-RANK[r['verdict']], *severity(stage, r), r['page']))
    # the unit is the folder: not repeated in its rows; the columns: what every engine has (time, GPU memory) first,
    # then the stage's own
    first = RESOURCE_COLS + STAGE_COLS.get(stage, ())
    write_tsv(os.path.join(folder, 'page_lists.tsv'), [{k: v for k, v in r.items() if k != 'unit'} for r in lists],
              ('page_list', 'verdict', 'why', 'pages') + first)
    write_tsv(os.path.join(folder, 'pages.tsv'), [{k: v for k, v in r.items() if k != 'unit'} for r in pages],
              ('page', 'verdict', 'why') + first)
    cols = MEASURE_COLS[stage]
    # the unit's table: its measures, then time and GPU memory new / base (GPU only where the stage has it)
    res_cols = cols + [(k, c) for k, c in (('seconds_ratio', 'time new/base'), ('gpu_peak_mb_ratio', 'GPU mem new/base'))
                       if row.get(k) is not None]
    L = [f"# {row['verdict']}: `{stage}/{row['unit']}`", '',
         f"Why: {row.get('why') or '–'}. Pages compared: {row['pages']}"
         + (f"; only in base {row['pages_base_only']}, only in new {row['pages_new_only']}"
            if row['pages_base_only'] or row['pages_new_only'] else '') + '.'
         + (' The engine changed (its files or config differ).' if row['engine_changed'] else ''), '',
         '| ' + ' | '.join(c for _, c in res_cols) + ' |', '|' + '---|' * len(res_cols),
         '| ' + ' | '.join(fmt(row.get(k)) for k, _ in res_cols) + ' |', '']
    if lists:
        L += ['## Page lists', '', '| verdict | why | page list | pages | ' + ' | '.join(c for _, c in cols) + ' |',
              '|' + '---|' * (len(cols) + 4)]
        L += [f"| {r['verdict']} | {r.get('why') or '–'} | {r['page_list']} | {r['pages']} | "
              + ' | '.join(fmt(r.get(k)) for k, _ in cols) + ' |' for r in lists]
        L.append('')
    differ = [r for r in pages if r['verdict'] != PASS]
    if differ:
        def page_cell(p):  # with links to what differs on it (its image; its text base and new; its ALTO words)
            png = os.path.join(DIFFER, p + '.png')
            if os.path.exists(os.path.join(folder, png)):
                return f"[`{p}`]({png})"
            base, new = (os.path.join(DIFFER_TEXT, p + ext) for ext in ('.base.txt', '.new.txt'))
            words = os.path.join(DIFFER_ALTO, p + '.png')
            links = ([f"[text base]({base}), [new]({new})"] if os.path.exists(os.path.join(folder, base)) else []) \
                + ([f"[ALTO words]({words})"] if os.path.exists(os.path.join(folder, words)) else [])
            return f"`{p}`" + (f" ({', '.join(links)})" if links else '')
        L += ['## Pages with warnings', '', '| verdict | why | page | ' + ' | '.join(c for _, c in cols) + ' |',
              '|' + '---|' * (len(cols) + 3)]
        L += [f"| {r['verdict']} | {r.get('why') or '–'} | {page_cell(r['page'])} | "
              + ' | '.join(fmt(r.get(k)) for k, _ in cols) + ' |' for r in differ]
        L.append('')
    with open(os.path.join(folder, 'report.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')


def write_report(path, info, unit_rows):
    L = [f"# Consistency: {info['benchmark']}, {info['new']} against {info['base']}", '',
         f"Verdict: **{overall(unit_rows)}** ({', '.join(f'{v} {n}' for v, n in counts(unit_rows))}).", '',
         f"Records: base `{info['base']}/{info['benchmark']}`, new `{info['new']}/{info['benchmark']}` (commits, or free "
         f"runs by their folder name). Every unit has a folder here at its path in the records, `<STAGE>/<unit>/`: "
         f"its report, its measures per page list and page, and the differences themselves.", '']
    if info['logits_compatibility']:
        L += ['## ⚠ LOGITS COMPATIBILITY WARNING', ''] + [f'- **{w}**' for w in info['logits_compatibility']] + ['']
    if info['environment_differences']:
        L += ['Environments differ (differences may come from them):', ''] + [f'- {d}' for d in info['environment_differences']] + ['']
    else:
        L += ['Same environment.', '']
    if info['benchmark_pages_differ']:
        L += ['The benchmark\'s pages differ between the records (benchmark.json).', '']
    for k, what in (('units_base_only', 'Units only in the base'), ('units_new_only', 'Units only in the new records')):
        if info[k]:
            L += [f'{what} (not compared):', ''] + [f'- `{u}`' for u in info[k]] + ['']
    for stage in STAGES:
        rows = sorted([r for r in unit_rows if r['stage'] == stage], key=lambda r: (-RANK[r['verdict']], r['unit']))
        if not rows:
            continue
        cols = MEASURE_COLS[stage]
        L += [f'## {stage}', '', '| verdict | why | unit | pages | ' + ' | '.join(c for _, c in cols)
              + ' | time new/base | GPU mem new/base |', '|' + '---|' * (len(cols) + 6)]
        for r in rows:
            notes = []
            if r['engine_changed']:
                notes.append('engine changed')
            if r['pages_base_only'] or r['pages_new_only']:
                notes.append(f"pages only in base {r['pages_base_only']}, only in new {r['pages_new_only']}")
            unit = f"[`{r['unit']}`]({stage}/{r['unit']}/report.md)" + (f" ({'; '.join(notes)})" if notes else '')
            L.append(f"| {r['verdict']} | {r.get('why') or '–'} | {unit} | {r['pages']} | "
                     + ' | '.join(fmt(r.get(k)) for k, _ in cols)
                     + f" | {fmt(r.get('seconds_ratio'))} | {fmt(r.get('gpu_peak_mb_ratio'))} |")
        L.append('')
    L += ['## Tolerances (warn above, fail above)', '']
    for st in STAGES:
        L += [f'- {st} {k}: {w if w is not None else "–"}, {f if f is not None else "–"}'
              for k, (w, f) in TOLERANCES[st].items()]
    with open(path, 'w') as f:
        f.write('\n'.join(L) + '\n')


def counts(rows):
    c = defaultdict(int)
    for r in rows:
        c[r['verdict']] += 1
    return [(v, c[v]) for v in (FAIL, EXPECTED, WARN, PASS) if c[v]]


def write_summary(path, info, unit_rows):
    """The text for the pull request: no unit names, pages or paths, only verdicts and the largest differences."""
    L = [f"**GPU tier consistency, benchmark `{info['benchmark']}`: {overall(unit_rows)}**", '',
         f"- commits: new `{info['new'][:12]}` against base `{info['base'][:12]}`",
         f"- registries (new): {', '.join(f'`{r}`' for r in info['registries_new']) or '–'}",
         f"- environment: {'same' if not info['environment_differences'] else 'differs (' + str(len(info['environment_differences'])) + ' items)'}"]
    if info['logits_compatibility']:
        L[0] = L[0][:-2] + ' — ⚠ LOGITS COMPATIBILITY WARNING**'
        L += ['', '**⚠ Logits compatibility:**', ''] + [f'- {w}' for w in info['logits_compatibility']]
    if info['units_base_only'] or info['units_new_only']:
        L.append(f"- units not compared: {len(info['units_base_only'])} only in base, {len(info['units_new_only'])} only in new")
    L += ['', '| stage | units | verdicts | largest difference |', '|---|---|---|---|']
    for stage in STAGES:
        rows = [r for r in unit_rows if r['stage'] == stage]
        if not rows:
            continue
        if stage in ('OCR', 'DECODER'):
            diff = f"text change {fmt(max(r['text_change_ratio'] for r in rows))}, lost+added lines " \
                   f"{fmt(max(r['lost_added_lines_ratio'] for r in rows))}"
            frames = [r['frames_changed_ratio'] for r in rows if r.get('frames_changed_ratio') is not None]
            if frames:
                diff += f', logit frames changed {fmt(max(frames))}'
            ann_rows = [r for r in rows if r.get('cer_change') is not None]
            if ann_rows:
                worst = max(ann_rows, key=lambda r: abs(r['cer_change']))
                diff += f"; annotated lines: text change {fmt(max(r['ann_text_change_ratio'] for r in ann_rows))}, " \
                        f"CER change {'+' if worst['cer_change'] > 0 else ''}{fmt(worst['cer_change'])} (largest)"
        elif stage == 'LAYOUT_PARSER':
            diff = ', '.join(f"{x} F1 {fmt(min(r[x + '_f1'] for r in rows), 5)} (covered: base "
                             f"{fmt(min(r[x + '_base_covered'] for r in rows), 5)}, new "
                             f"{fmt(min(r[x + '_new_covered'] for r in rows), 5)})" for x in ('regions', 'lines'))
        else:
            diff = f"lost+added crops {fmt(max(r['lost_added_crops_ratio'] for r in rows))} (of base lines); " \
                   f"crops drifted {fmt(max(r['crops_drifted_ratio'] for r in rows))}, visibly changed " \
                   f"{fmt(max(r['crops_visible_ratio'] for r in rows))} (of pairs)"
        L.append(f"| {stage} | {len(rows)} | {', '.join(f'{v} {n}' for v, n in counts(rows))} | {diff} |")
    changed = sum(1 for r in unit_rows if r['engine_changed'])
    if changed:
        L += ['', f'{changed} units have a changed engine (model files or config).']
    with open(path, 'w') as f:
        f.write('\n'.join(L) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--base', required=True, help='a commit with records in --results, or a free run\'s folder')
    p.add_argument('--new', help='the same (default: the current commit)')
    p.add_argument('--results', default=os.environ.get('PERO_INFERENCE'))
    p.add_argument('--data', default=os.environ.get('PERO_TEST_DATA'), help='the benchmarks, optional: only their page lists and test lists, for detail')
    p.add_argument('--benchmarks', nargs='*', help='only these benchmarks')
    p.add_argument('--expected', nargs='*', default=[],
                   help='units whose failure is a deliberate change: a unit name, a stage, or a glob over <STAGE>/<unit>')
    args = p.parse_args()
    new = args.new or subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'], check=True, capture_output=True,
                                     text=True).stdout.strip()
    base_root, base_label = records_root(args.base, args.results)
    new_root, new_label = records_root(new, args.results)

    def benchmarks(root):
        return {n for n in os.listdir(root) if os.path.isfile(os.path.join(root, n, 'benchmark.json'))}
    found = sorted(benchmarks(base_root) & benchmarks(new_root))
    if args.benchmarks:
        missing = sorted(set(args.benchmarks) - set(found))
        if missing:
            sys.exit(f'not in both records: {", ".join(missing)}')
        found = [b for b in found if b in args.benchmarks]
    if not found:
        sys.exit(f'no benchmark in both {base_root} and {new_root}')
    failed = False
    for name in found:
        rows, compat = compare_benchmark(name, os.path.join(base_root, name), os.path.join(new_root, name), base_label,
                                 new_label, os.path.join(args.data, name) if args.data else None, args.expected)
        print(f'{name}: {overall(rows)}')
        for w in compat:
            print(f'{name}: WARNING, logits compatibility: {w}', file=sys.stderr)
        failed |= overall(rows) == FAIL
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
