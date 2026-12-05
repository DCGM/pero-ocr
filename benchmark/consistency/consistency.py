#!/usr/bin/env python3
"""Compare the inference records of two commits: the consistency check of the GPU tier.

    python benchmark/consistency/consistency.py --base <commit>                     # the current commit against <commit>
    python benchmark/consistency/consistency.py --base <commit> --new <commit>
    python benchmark/consistency/consistency.py --base <commit> --new ~/bench/try1  # a free run (infer.py --out)
    python benchmark/consistency/consistency.py --base <commit> --expected 'DECODER/*'   # a deliberate change of the decoders
    python benchmark/consistency/consistency.py --base-unit <records>/<benchmark>/OCR/<a> --new-unit <...>/OCR/<b> \
        --out <folder>                                                             # two units, e.g. two networks

--base and --new are a commit with records in $PERO_OCR_EVALUATION, or the folder of a free run. Only the records are read
(never score/); the benchmark data, when given (--benchmarks-dir, PERO_OCR_BENCHMARKS), only for detail: its page lists, to say on which
data a unit differs, and its test lists, to measure the annotated lines separately. Both are optional: without them
every page is compared all the same and a unit is judged by its total over all pages.

This script reads the records, runs every unit page by page, adds the pages up per page list, judges and writes the
reports. What a stage compares, its measures, limits, report columns and page files are in its own module next to it:
layout.py (LAYOUT_PARSER), cropper.py (LINE_CROPPER), ocr.py (OCR, DECODER); common.py holds only what all use alike.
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
                    those that differ in any byte, those that changed (more than CROP_PIXEL_SHARE of their pixels
                    differ by more than CROP_CHANGE_LEVELS grey levels: can influence OCR, judged) and those that
                    changed a lot (by more than CROP_CHANGE_LARGE_LEVELS: a person can tell, HEAVY on a page); a pair of
                    another size (its share reported per dimension: height, width) is compared where both have pixels
                    (top-left corners aligned), the pixels of one only count as changed; of each page the largest
                    share of such pixels in a pair
    OCR, DECODER    text change: the edit distance between the texts of the lines both output, over the characters of
                    the base (a CER between the commits, the text as the engine wrote it); lines lost (output by
                    base only) and added (by new only), matched by line id, as a share of the base's lines; of the
                    lines both output (the same input: what each side says about it, whatever text it read), those
                    whose confidence changed by more than CONF_CHANGE and by more than CONF_CHANGE_LARGE (as shares of
                    them); for OCR the logit frames (steps) whose probabilities changed by more than FRAME_CHANGE
                    and by more than FRAME_CHANGE_LARGE (total variation), as shares of the frames compared (the full
                    logits, or the sparse ones where only they are): of a CTC model the frames both have (the same
                    slices of the crop), of a transformer its steps up to the first character the texts differ in
                    (after it the steps predict different characters); frames of one side only are not compared; the
                    lines whose logits changed their length (frames; a transformer's steps on lines with the same
                    text), as a share of those lines; the charset (a line of another charset compared on the symbols
                    both charsets have, each side's probabilities renormalized over them); on the
                    lines with logits, the text change counted only on characters as confident as each of
                    CONF_LEVELS on both sides (0: all of them). The outputs: the ALTO words of the lines both
                    output, compared as the layout's lines (paired by IoU; moved when the shifts of their start and
                    end add up to more than WORD_SHIFT_REL h, more for a word whose length changed; F1 judged); the
                    charset of the logits: the symbols not in both (only in base, only in new), the largest over the
                    lines (any difference fails); each side's PAGE XML text and ALTO words
                    against its records (a right-to-left line's words turned from the label form
                    into text, as the ALTO export does; a mismatch in new fails).
                    On the annotated lines (the lines of the test lists) separately: their text change (over the
                    reference characters; a line one side did not output counts as empty) and the CER of either side
                    against the references (as score.py computes it, also modernized), with its change. The logits are compared only on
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
failure. Every unit both sides hold is judged, also when its engine changed (its files or config differ: noted next
to the verdict) or the two environments differ (their differences are written next to the verdicts); units held by one
side only are listed, not compared.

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
        pages_that_differ/<page>.jpg   LAYOUT_PARSER: the layout of base and new side by side (what did not pass
                          drawn thick); LINE_CROPPER: the changed crops (base, new, the difference marked)
        pages_that_differ_in_text/<page>.base.txt, <page>.new.txt   OCR, DECODER (a page whose text differs): the
                          page's text of each side, to compare with a diff tool (meld): every line as
                          line_id<TAB>text, the same lines in the same order in both (empty: a line only the other
                          side output)
        pages_that_differ_in_alto_alignment/<page>.jpg   OCR, DECODER (a page that warns or is HEAVY because of its
                          ALTO words): its words of base and new side by side
    The comparison goes down to pages, never to lines across a unit: to look closer, compare the two pages directly.
    The folder is written again completely on every run.
Exit code 1 when a unit fails (not EXPECTED), 0 otherwise.

Two units (--base-unit, --new-unit, of one stage and benchmark; e.g. two networks run in one registry) are compared
into --out, laid out as a unit's folder above, plus run.json. Units of the same engine are judged as usual. Two
different engines are not judged (the tolerances are the noise of one engine under other code): no verdicts (the
logits compared only between models of the same kind, CTC or transformer), and what differs is written for the
--pages-to-show pages that differ most by each of the stage's SHOW_BY measures (pages.tsv: shown), with the annotated
pages whose CER got worse and better most (benchmark/README.md, "Comparing two engines").
"""
import argparse
import csv
import fnmatch
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(1, os.path.dirname(HERE))  # benchmark/: records.py, references.py

import cropper  # noqa: E402
import layout  # noqa: E402
import ocr  # noqa: E402
from common import (ALL, EXPECTED, FAIL, HEAVY, PASS, RANK, WARN, add, fmt, heavy, judge, read_json,  # noqa: E402
                    rounded, write_tsv)
from records import commit_folder, kept_outputs, names, read_file  # noqa: E402
from references import load_lists  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))
STAGES = ('LAYOUT_PARSER', 'LINE_CROPPER', 'OCR', 'DECODER')
MODULES = {stage: m for m in (layout, cropper, ocr) for stage in m.STAGES}  # the module that compares a stage

# Per stage: {measure: (warn above, fail above)}; None: not judged at that level; for the measures in a stage's
# LOWER_IS_WORSE: warn below, fail below. Each stage's in its module. Set from comparisons of the same commit in the
# lock environment and in newer libraries (the same environment twice gives identical records). The warn limits are
# a few times above the noise of such a change, so that a change of libraries alone does not warn; provisional:
# to be revisited as more are made.
TOLERANCES = {stage: MODULES[stage].TOLERANCES[stage] for stage in STAGES}

# A page that failed heavily: a page only warns, and the total over all pages can dilute one broken page; a page past
# these limits gets the verdict HEAVY in pages.tsv (grep it), which does not change the unit's verdict. Not TOLERANCES:
# those are for the total and on a single page mean one line. Per stage: {measure: (limit, (size, least))}: the limit
# applies only to a page with at least `least` of `size` (None: any page); on less, a little noise (a line or a few
# short ones) is a large share of the page, not a heavy failure. Each stage's in its module.
HEAVY_PAGE_LIMITS = {stage: MODULES[stage].HEAVY_PAGE_LIMITS[stage] for stage in STAGES}


# Reading the records

def records_root(value, results):
    """(folder, label) of --base or --new: a free run's folder, or a commit's records in results (its full hash or a
    unique prefix; the label is the full hash)."""
    if os.path.isdir(value):
        return value, os.path.basename(os.path.normpath(value))
    if not results:
        sys.exit(f'{value} is not a folder, and no --evaluation-dir (PERO_OCR_EVALUATION) to find a commit in')
    name = commit_folder(results, value)
    if name is None:
        sys.exit(f'no records of {value} in {results}')
    return os.path.join(results, name), name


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


# What every engine has: infer.py's per page counts, time and GPU memory

# The columns of infer.py's pages.tsv that are not compared: the sizes of the layout's input, which follow from the
# image and the engine's settings
INFER_SKIP = {'page', 'image_px', 'pass1_px', 'pass2_px'}
INFER_SUM_MAX = {'gpu_peak_mb_diff'}  # added up over pages as the largest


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


# A unit

def shown_pages(rows, show_by, n):
    """{page: the measures it is shown for} of two different engines (no verdicts): for each (measure, lower is worse)
    of show_by the n pages that differ most by it, of those that differ at all by it (lower is worse: below 1, an F1;
    otherwise above 0)."""
    out = defaultdict(set)
    for key, low in show_by:
        vals = [(float(r[key]), r['page']) for r in rows if r.get(key) not in (None, '')]
        vals = [(v, p) for v, p in vals if (v < 1 if low else v > 0)]
        for v, p in sorted(vals, key=lambda x: (x[0] if low else -x[0], x[1]))[:n]:
            out[p].add(key)
    return out


def compare_unit(uid, base, new, lists, refs, dataset=None, folder=None, judged=True, show=20):
    """The rows of a unit: per page list and per page; with folder, what differs on its WARN and HEAVY pages (the
    stage's module writes it). Not judged (two different engines, --base-unit): no verdicts, and what differs on the
    <show> pages that differ most by each of the stage's SHOW_BY measures, in a column shown."""
    stage = uid.split('/')[0]
    mod = MODULES[stage]
    sum_max = mod.SUM_MAX | INFER_SUM_MAX
    base_rows, new_rows = pages_tsv(base), pages_tsv(new)
    unit = mod.Unit(uid, base, new, base_rows, new_rows, dataset, refs)
    pa, pb = unit.held()
    pages = sorted(pa & pb)

    page_rows, ann, drawn = [], {}, {}
    for page in pages:
        sums, drawn[page], ann[page] = unit.compare_page(page)
        sums.update(infer_diffs(page, base_rows, new_rows))
        for k in mod.INFER_DROP:
            sums.pop(k, None)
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
            add(total, by_page[p], sum_max)
            if p in ann and name in ann[p]:
                add(total, ann[p][name], sum_max)
        row = dict(dict(unit=uid, page_list=name, pages=len(sel)), **rounded(total))
        row.update(mod.measures(total), **resources(sel, base_rows, new_rows))
        if judged:
            row['verdict'], row['why'] = judge(row, TOLERANCES[stage], mod.LOWER_IS_WORSE, can_fail=name == ALL)
        list_rows.append(row)
    pages_out, reasons = [], {}
    for p, sums in page_rows:
        sums = dict(sums, **ann.get(p, {}).get(ALL, {}))
        row = dict(dict(unit=uid, page=p), **rounded(sums))
        row.update(mod.measures(sums))
        if judged:
            row['verdict'], row['why'] = judge(row, TOLERANCES[stage], mod.LOWER_IS_WORSE, can_fail=False)
            heavy_measures = heavy(row, HEAVY_PAGE_LIMITS[stage], mod.LOWER_IS_WORSE)
            if heavy_measures:
                row['verdict'] = HEAVY
            if row['verdict'] in (WARN, HEAVY):
                reasons[p] = set(row['why'].split()) | set(heavy_measures)
        pages_out.append(row)
    if not judged:
        reasons = shown_pages(pages_out, mod.SHOW_BY[stage], show)
        for r in pages_out:
            r['shown'] = ' '.join(k for k, _ in mod.SHOW_BY[stage] if k in reasons.get(r['page'], ()))
    if folder:
        for r in pages_out:
            if reasons.get(r['page']) and drawn.get(r['page']):
                unit.write_page_files(folder, r, drawn[r['page']], reasons[r['page']])
    only = dict(pages_base_only=len(pa - pb), pages_new_only=len(pb - pa))
    return list_rows, pages_out, only, (unit.kind or '')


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


def pickle_modules(data):
    """The numpy and scipy modules a pickle (its bytes) names."""
    import pickletools
    mods, strings = set(), []
    for op, arg, _ in pickletools.genops(data):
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
        for kind in sorted(f for f, (k, _) in kept_outputs(folder).items() if k == 'logits'):
            for f in sorted(names(folder, kind, '.logits'))[:sample]:
                mods |= pickle_modules(read_file(folder, kind, f))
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


ENV_KEYS_ADDED_LATER = ('cpu',)  # recorded since a later commit (infer.py): compared only when both records have it


def env_diff(a, b):
    out = []
    for k in sorted(set(a) | set(b)):
        if k in ENV_KEYS_ADDED_LATER and (k not in a or k not in b):
            continue
        if k == 'packages':
            pa, pb = a.get(k, {}), b.get(k, {})
            for p in sorted(set(pa) | set(pb)):
                if pa.get(p) != pb.get(p):
                    out.append(f'package {p}: {pa.get(p, "–")} -> {pb.get(p, "–")}')
        elif a.get(k) != b.get(k):
            out.append(f'{k}: {a.get(k, "–")} -> {b.get(k, "–")}')
    return out


def commits(records):
    """The commits the records were computed with: what summary.md names. A commit's records: the commit of their
    folder (they have no run.json); a free run's: the commits of its run.json, with ' + uncommitted changes' when a run
    had any, marked as a free run, never by its folder's name (it can name a machine)."""
    try:
        runs = read_json(os.path.join(records, 'run.json'))
    except (OSError, ValueError):
        folder = os.path.basename(os.path.dirname(os.path.abspath(records)))
        return f'`{folder[:12]}`' if re.fullmatch(r'[0-9a-f]{40}', folder) else '–'
    found = sorted({r['commit'][:12] for r in runs if r.get('commit')})
    dirty = any(r.get('dirty') for r in runs)
    return (', '.join(f'`{c}`' for c in found) + (' + uncommitted changes' if dirty else '') if found else '–') + \
        ' (a free run)'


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


# A benchmark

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
                commits_base=commits(base_rec), commits_new=commits(new_rec),
                tolerances=TOLERANCES, expected=expected)
    with open(os.path.join(out, 'run.json'), 'w') as f:
        json.dump(info, f, indent=1)
    write_tsv(os.path.join(out, 'units.tsv'), unit_rows, ('stage', 'unit', 'verdict', 'why', 'pages'))
    write_report(os.path.join(out, 'report.md'), info, unit_rows)
    write_summary(os.path.join(out, 'summary.md'), info, unit_rows)
    print(os.path.join(out, 'report.md'))
    return unit_rows, compat


# Writing the reports

# The columns every engine has, first in a unit's pages.tsv and page_lists.tsv (then the stage's STAGE_COLS)
RESOURCE_COLS = ('seconds_diff', 'seconds_ratio', 'gpu_peak_mb_diff', 'gpu_peak_mb_ratio')


def overall(unit_rows):
    """The worst verdict of the units; FAIL when no unit was compared (records without a unit in common)."""
    return max((r['verdict'] for r in unit_rows), key=RANK.get, default=FAIL)


def write_unit(folder, row, list_rows, page_rows):
    """A unit's folder, at the unit's path in the records: report.md, page_lists.tsv, pages.tsv (pages_that_differ*/
    are written by compare_unit)."""
    stage = row['stage']
    mod = MODULES[stage]
    os.makedirs(folder, exist_ok=True)
    # all pages first (the row the unit is judged by), then the page lists
    lists = [r for r in list_rows if r['page_list'] == ALL] + sorted(
        [r for r in list_rows if r['page_list'] != ALL], key=lambda r: (-RANK[r['verdict']], r['page_list']))
    pages = sorted(page_rows, key=lambda r: (-RANK[r['verdict']], *mod.severity(r), r['page']))
    # the unit is the folder: not repeated in its rows; the columns: what every engine has (time, GPU memory) first,
    # then the stage's own
    first = RESOURCE_COLS + mod.STAGE_COLS.get(stage, ())
    write_tsv(os.path.join(folder, 'page_lists.tsv'), [{k: v for k, v in r.items() if k != 'unit'} for r in lists],
              ('page_list', 'verdict', 'why', 'pages') + first)
    write_tsv(os.path.join(folder, 'pages.tsv'), [{k: v for k, v in r.items() if k != 'unit'} for r in pages],
              ('page', 'verdict', 'why') + first)
    cols = mod.MEASURE_COLS[stage]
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
        L += ['## Pages with warnings', '', '| verdict | why | page | ' + ' | '.join(c for _, c in cols) + ' |',
              '|' + '---|' * (len(cols) + 3)]
        L += [f"| {r['verdict']} | {r.get('why') or '–'} | {mod.page_cell(folder, r['page'])} | "
              + ' | '.join(fmt(r.get(k)) for k, _ in cols) + ' |' for r in differ]
        L.append('')
    with open(os.path.join(folder, 'report.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')


def write_comparison(folder, info, row, list_rows, page_rows, show):
    """The folder of two different engines' units compared (--base-unit, not judged): report.md, page_lists.tsv,
    pages.tsv (pages_that_differ*/ are written by compare_unit)."""
    stage = info['stage']
    mod = MODULES[stage]
    lists = [r for r in list_rows if r['page_list'] == ALL] + sorted(
        [r for r in list_rows if r['page_list'] != ALL], key=lambda r: r['page_list'])
    pages = sorted(page_rows, key=lambda r: (not r.get('shown'), *mod.severity(r), r['page']))
    first = RESOURCE_COLS + mod.STAGE_COLS.get(stage, ())
    write_tsv(os.path.join(folder, 'page_lists.tsv'), [{k: v for k, v in r.items() if k != 'unit'} for r in lists],
              ('page_list', 'pages') + first)
    write_tsv(os.path.join(folder, 'pages.tsv'), [{k: v for k, v in r.items() if k != 'unit'} for r in pages],
              ('page', 'shown') + first)
    cols = mod.MEASURE_COLS[stage]
    res_cols = cols + [(k, c) for k, c in (('seconds_ratio', 'time new/base'), ('gpu_peak_mb_ratio', 'GPU mem new/base'))
                       if row.get(k) is not None]
    L = [f"# Comparison of two engines: {stage}", '',
         f"- base: `{info['base_unit']}` (engine `{info['base_engine']}`)",
         f"- new: `{info['new_unit']}` (engine `{info['new_engine']}`)",
         f"- benchmark `{info['benchmark']}`; environment: "
         + ('the same' if not info['environment_differences'] else
            'differs (differences may come from it too): ' + '; '.join(info['environment_differences'])), '',
         'Two different engines: their differences are measured, not judged (no verdicts). '
         f"Pages compared: {row['pages']}"
         + (f"; only in base {row['pages_base_only']}, only in new {row['pages_new_only']}"
            if row['pages_base_only'] or row['pages_new_only'] else '') + '.', '']
    if info.get('outputs_mismatch'):
        L += ['**⚠ A unit\'s outputs disagree with its own records:** ' + ', '.join(info['outputs_mismatch']), '']
    L += ['| ' + ' | '.join(c for _, c in res_cols) + ' |', '|' + '---|' * len(res_cols),
          '| ' + ' | '.join(fmt(row.get(k)) for k, _ in res_cols) + ' |', '']
    if len(lists) > 1:
        L += ['## Page lists', '', '| page list | pages | ' + ' | '.join(c for _, c in cols) + ' |',
              '|' + '---|' * (len(cols) + 2)]
        L += [f"| {r['page_list']} | {r['pages']} | " + ' | '.join(fmt(r.get(k)) for k, _ in cols) + ' |' for r in lists]
        L.append('')
    cer = [r for r in page_rows if r.get('cer_change') not in (None, '') and r['cer_change'] != 0]
    if cer:
        for title, sel in (('worse', sorted([r for r in cer if r['cer_change'] > 0], key=lambda r: -r['cer_change'])),
                           ('better', sorted([r for r in cer if r['cer_change'] < 0], key=lambda r: r['cer_change']))):
            if not sel:
                continue
            L += [f'## Annotated pages where the CER got {title} most', '',
                  '| page | CER base | CER new | CER change | modernized CER base | modernized CER new | '
                  'modernized CER change | annotated: text change |', '|---|---|---|---|---|---|---|---|']
            L += [f"| {mod.page_cell(folder, r['page'])} | {fmt(r.get('cer_base'))} | {fmt(r.get('cer_new'))} | "
                  f"{fmt(r['cer_change'])} | {fmt(r.get('cer_modern_base'))} | {fmt(r.get('cer_modern_new'))} | "
                  f"{fmt(r.get('cer_modern_change'))} | {fmt(r.get('ann_text_change_ratio'))} |" for r in sel[:show]]
            L.append('')
    shown = [r for r in pages if r.get('shown')]
    if shown:
        by = ', '.join(k for k, _ in mod.SHOW_BY[stage])
        L += ['## Pages that differ most', '',
              f'The {show} pages that differ most by each of {by} (of those that differ at all), with what differs on '
              f'them; shown: the measures they are among the most different by.', '',
              '| shown | page | ' + ' | '.join(c for _, c in cols) + ' |', '|' + '---|' * (len(cols) + 2)]
        L += [f"| {r['shown']} | {mod.page_cell(folder, r['page'])} | " + ' | '.join(fmt(r.get(k)) for k, _ in cols)
              + ' |' for r in shown]
        L.append('')
    with open(os.path.join(folder, 'report.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')


def compare_pair(base, new, out, data, show):
    """Two units of one stage (--base-unit, --new-unit), e.g. two networks inferred in one run, into the folder out:
    judged as usual when they ran the same engine, otherwise their differences only (write_comparison)."""
    base, new = (os.path.normpath(os.path.abspath(f)) for f in (base, new))
    for f in (base, new):
        if not os.path.isfile(os.path.join(f, 'engine.json')):
            sys.exit(f'{f}: not a complete unit (no engine.json)')
    stage = os.path.basename(os.path.dirname(base))
    if stage not in STAGES or os.path.basename(os.path.dirname(new)) != stage:
        sys.exit(f'--base-unit and --new-unit must be units of one stage ({", ".join(STAGES)}): <records>/<benchmark>/'
                 f'<STAGE>/<unit>')
    benchmark = os.path.basename(os.path.dirname(os.path.dirname(base)))
    if os.path.basename(os.path.dirname(os.path.dirname(new))) != benchmark:
        sys.exit('--base-unit and --new-unit are of different benchmarks')
    dataset = os.path.join(data, benchmark) if data else None
    ea, eb = (read_json(os.path.join(f, 'engine.json')) for f in (base, new))
    judged = (ea.get('files'), ea.get('config')) == (eb.get('files'), eb.get('config'))
    if os.path.isdir(out):
        import shutil
        shutil.rmtree(out)  # derived from the records: written again completely
    os.makedirs(out)
    uid = f'{stage}/{os.path.basename(new)}'
    lr, pr, only, kind = compare_unit(uid, base, new, page_lists(dataset), annotated(dataset), dataset, out,
                                      judged=judged, show=show)
    total = next(r for r in lr if r['page_list'] == ALL)
    row = dict(total, stage=stage, unit=os.path.basename(new), engine_changed=not judged, logits=kind, **only)
    envs = [read_json(os.path.join(os.path.dirname(os.path.dirname(f)), 'environment.json')) for f in (base, new)]
    info = dict(stage=stage, benchmark=benchmark, base_unit=base, new_unit=new, base_engine=ea.get('engine'),
                new_engine=eb.get('engine'), judged=judged, environment_differences=env_diff(*envs),
                outputs_mismatch=[side for side in ('base', 'new') if total.get(f'outputs_mismatch_{side}_ratio')],
                show=show, tolerances=TOLERANCES[stage] if judged else None)
    with open(os.path.join(out, 'run.json'), 'w') as f:
        json.dump(info, f, indent=1)
    if judged:
        write_unit(out, row, lr, pr)
    else:
        write_comparison(out, info, row, lr, pr, show)
    print(os.path.join(out, 'report.md'))
    return row.get('verdict')


def write_report(path, info, unit_rows):
    L = [f"# Consistency: {info['benchmark']}, {info['new']} against {info['base']}", '',
         f"Verdict: **{overall(unit_rows)}** ({', '.join(f'{v} {n}' for v, n in counts(unit_rows))}).", '',
         f"Records: base `{info['base']}/{info['benchmark']}`, new `{info['new']}/{info['benchmark']}` (commits, or free "
         f"runs by their folder name). Every unit has a folder here at its path in the records, `<STAGE>/<unit>/`: "
         f"its report, its measures per page list and page, and the differences themselves.", '']
    if not unit_rows:
        L += ['**No unit in both records: nothing was compared.**', '']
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
        cols = MODULES[stage].MEASURE_COLS[stage]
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
         f"- commits: new {info['commits_new']} against base {info['commits_base']}",
         f"- registries (new): {', '.join(f'`{r}`' for r in info['registries_new']) or '–'}",
         f"- environment: {'same' if not info['environment_differences'] else 'differs (' + str(len(info['environment_differences'])) + ' items)'}"]
    if info['logits_compatibility']:
        L[0] = L[0][:-2] + ' — ⚠ LOGITS COMPATIBILITY WARNING**'
        L += ['', '**⚠ Logits compatibility:**', ''] + [f'- {w}' for w in info['logits_compatibility']]
    if info['units_base_only'] or info['units_new_only']:
        L.append(f"- units not compared: {len(info['units_base_only'])} only in base, {len(info['units_new_only'])} only in new")
    if not unit_rows:
        L += ['', '**No unit in both records: nothing was compared.**']
    rows_of = {stage: [r for r in unit_rows if r['stage'] == stage] for stage in STAGES}
    rows_of = {stage: rows for stage, rows in rows_of.items() if rows}
    L += ['', '| stage | units | verdicts |', '|---|---|---|']
    for stage, rows in rows_of.items():
        L.append(f"| {stage} | {len(rows)} | {', '.join(f'{v} {n}' for v, n in counts(rows))} |")
    # a table per module (OCR and decoder share theirs): its measures as rows, its stages as columns
    L += ['', 'The largest difference over the units of each stage (each value can be another unit\'s):']
    for mod in dict.fromkeys(MODULES[stage] for stage in rows_of):
        stages = [s for s in mod.STAGES if s in rows_of]
        L += ['', f'**{mod.SUMMARY_TITLE}**', '', '| measure | ' + ' | '.join(stages) + ' |',
              '|---|' + '---|' * len(stages)]
        for measure, cells in mod.summary_rows({s: rows_of[s] for s in stages}):
            L.append(f'| {measure} | ' + ' | '.join(cells[s] for s in stages) + ' |')
    changed = sum(1 for r in unit_rows if r['engine_changed'])
    if changed:
        L += ['', f'{changed} units have a changed engine (model files or config).']
    with open(path, 'w') as f:
        f.write('\n'.join(L) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--base', help='a commit with records in --evaluation-dir, or a free run\'s folder')
    p.add_argument('--new', help='the same (default: the current commit)')
    p.add_argument('--evaluation-dir', default=os.environ.get('PERO_OCR_EVALUATION'))
    p.add_argument('--benchmarks-dir', default=os.environ.get('PERO_OCR_BENCHMARKS'), help='the benchmarks, optional: only their page lists and test lists, for detail')
    p.add_argument('--benchmarks', nargs='*', help='only these benchmarks')
    p.add_argument('--expected', nargs='*', default=[],
                   help='units whose failure is a deliberate change: a unit name, a stage, or a glob over <STAGE>/<unit>')
    p.add_argument('--base-unit', help='instead of --base: one unit, <records>/<benchmark>/<STAGE>/<unit>, to compare with '
                                        '--new-unit (e.g. two networks of one run), into --out')
    p.add_argument('--new-unit', help='the unit compared with --base-unit, of the same stage and benchmark')
    p.add_argument('--out', help='with --base-unit: the folder the comparison is written to')
    p.add_argument('--pages-to-show', type=int, default=20,
                   help='two different engines: the pages that differ most by each measure of the stage shown, with '
                        'what differs on them (default 20)')
    args = p.parse_args()
    if args.base_unit or args.new_unit or args.out:
        if not (args.base_unit and args.new_unit and args.out) or args.base or args.new:
            sys.exit('--base-unit, --new-unit and --out go together, without --base and --new')
        verdict = compare_pair(args.base_unit, args.new_unit, args.out, args.benchmarks_dir, args.pages_to_show)
        sys.exit(1 if verdict == FAIL else 0)
    if not args.base:
        sys.exit('--base is required (or --base-unit, --new-unit and --out)')
    new = args.new or subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'], check=True, capture_output=True,
                                     text=True).stdout.strip()
    base_root, base_label = records_root(args.base, args.evaluation_dir)
    new_root, new_label = records_root(new, args.evaluation_dir)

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
                                 new_label, os.path.join(args.benchmarks_dir, name) if args.benchmarks_dir else None, args.expected)
        print(f'{name}: {overall(rows)}')
        for w in compat:
            print(f'{name}: WARNING, logits compatibility: {w}', file=sys.stderr)
        failed |= overall(rows) == FAIL
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
