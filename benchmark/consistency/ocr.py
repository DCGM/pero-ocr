"""OCR and DECODER: the comparison of two engines' text and outputs (records, logits, ALTO, PAGE XML), its measures,
limits, report columns and the files of the pages that differ."""
import functools
import io
import os
import pickle

import numpy as np
import Levenshtein

from common import (ALL, IMAGE_EXT, add, caption, extreme, fmt, fmt_all, page_image, panel_scale, ratio, read_json,
                    stack, write_image)
from records import held_pages, kept_outputs, read_file, read_page
from references import clean, modernize

STAGES = ('OCR', 'DECODER')

# {measure: (warn above, fail above)} (see consistency.py, TOLERANCES). A change of libraries changes the text by a
# fraction of the warn limit, loses or adds a line now and then in the .tNN units (a confidence crossing their
# threshold), and changes a fraction of a per cent of the CTC models' logit frames; another Python with the same
# libraries gives the same text. A broken character set changes far more than the fail limit
TOLERANCES = {
    'OCR': {
        'text_change_ratio': (0.005, 0.01),        # edit distance / base characters
        'ann_text_change_ratio': (0.005, 0.01),    # the same on the annotated lines / reference characters
        'lost_added_lines_ratio': (0.0, 0.01),     # lines output by one side only / base lines: any one warns
        'frames_changed_ratio': (0.005, None),     # logit frames changed (see FRAME_CHANGE) / frames compared
        # the CER on the annotated lines got worse (new - base; an improvement never warns): the text measures warn on
        # any change, this one on a harmful one; a change of libraries moves the CER by a fraction of the limit
        'cer_change': (0.001, None),
        # the ALTO words: F1 of those that did not move (see WORD_SHIFT_REL); a change of libraries stays above the
        # warn limit (words split, merged or reshaped by a changed text); a broken alignment moves most words of a line
        'alto_words_f1': (0.995, 0.95),
        # logits of another charset (charset_diff: the symbols not in both): another model's output, or a broken export
        'logits_charset_diff': (None, 0),
        # the new side's outputs disagree with its records (PAGE XML text, ALTO words): a broken export
        'outputs_mismatch_new_ratio': (None, 0),
    },
}
# DECODER: as OCR, without the logits (it writes none)
TOLERANCES['DECODER'] = {k: v for k, v in TOLERANCES['OCR'].items()
                         if k not in ('frames_changed_ratio', 'logits_charset_diff')}
LOWER_IS_WORSE = {'alto_words_f1'}

# {measure: (limit, (size, least))} (see consistency.py, HEAVY_PAGE_LIMITS). 5 % of the page's text changed, on a page
# with 500 characters of text (about 10 lines) both output; 5 % of its lines output by one side only, on a page of at
# least 20 base lines, where it takes two lines (one line crossing a .tNN confidence threshold is the usual noise; lost
# lines do not shrink base_lines)
HEAVY_PAGE_LIMITS = {
    'OCR': {
        'text_change_ratio': (0.05, ('base_chars', 500)),
        'lost_added_lines_ratio': (0.05, ('base_lines', 20)),
        # 1 % of the characters both sides were sure of (confidence >= 0.9) changed, on a page with 250 of them (about
        # 6 lines with logits): without the noise of uncertain places a much lower limit, far above a change of libraries
        'text_change_c90_ratio': (0.01, ('chars_c90', 250)),
        # F1 of the ALTO words below 0.67: about a third of the page's words moved, as for the layout's lines
        'alto_words_f1': (0.67, ('base_lines', 10)),
    },
}
HEAVY_PAGE_LIMITS['DECODER'] = HEAVY_PAGE_LIMITS['OCR']

# Added up over pages as the largest, not summed
SUM_MAX = {'logits_charset_diff'}  # a model's charset is the same on every line
INFER_DROP = set()  # infer.py's per page differences not written

# Comparing two different engines (see consistency.py, --base-unit): the measures that rank the pages shown, worst
# first, each (measure, lower is worse): a page is shown for a measure when it differs at all (text change and a worse
# CER, plain or modernized, above 0, ALTO words F1 below 1). The confidence and the logits are compared as for one
# engine (what each says about the same input), the logit frames only between two models of the same kind (CTC or
# transformer); two charsets on the symbols both have (shared_symbols)
SHOW_BY = {stage: [('text_change_ratio', False), ('cer_change', False), ('cer_modern_change', False),
                   ('alto_words_f1', True)] for stage in STAGES}

# A frame (step) of a line's logits changed when its probabilities changed by more than FRAME_CHANGE (total variation,
# 0 to 1). A change of libraries keeps a transformer's frames within it; in a CTC model it changes a fraction of a per
# cent of the frames by more, flips of the most likely character (blank and a letter one frame apart)
FRAME_CHANGE = 0.1
# ... and changed a lot when by more than FRAME_CHANGE_LARGE: more than half its probability mass moved, its most likely
# symbol almost surely another: rare under a change of libraries, common between two networks
FRAME_CHANGE_LARGE = 0.5

# A line's confidence (0 to 1) changed when by more than CONF_CHANGE, on every line both output (the same input: how
# sure each side is of it, whatever text it read): a change of libraries moves about a per cent of the lines beyond it,
# almost all of them only a little. A line with a confidence on one side only changed by 1
CONF_CHANGE = 0.01
# ... and changed a lot when by more than CONF_CHANGE_LARGE: enough to cross a threshold (a .tNN confidence filter, a
# limit a user reviews lines by): a few lines per unit at most under a change of libraries
CONF_CHANGE_LARGE = 0.1

TRANSFORMER = 'pytorch_ocr-transformer'  # the [OCR] METHOD of a transformer, in a unit's engine.json config

# The text change counted only where both sides were sure of the characters, to set apart the noise of uncertain
# places (a slightly different crop tipping a close call): per level, the edits whose characters all have at least that
# confidence (pero-ocr's character confidence, char_confidences) over the base characters that have it, on the lines
# with logits on both sides (the full logits, or the sparse ones where only they are); 0: every character, the plain
# text change on those lines. Under a change of libraries the change falls with the level, to none in the CTC models
# at 0.9 (in a transformer an early change carries on in the decoded text)
CONF_LEVELS = (0, 0.5, 0.8, 0.9)

# An ALTO word moved when the shifts of its start and end add up to more than WORD_SHIFT_REL of its line's height h,
# plus WORD_LENGTH_CHARS average character widths of the base word per character its length changed; words are paired
# as the layout's lines (by IoU, valid from PAIR_IOU). Under a change of libraries a word of the same length shifts by
# about a CTC frame (more in a decoder), and WORD_LENGTH_CHARS lets almost every word of another length pass. A
# character is about a third of the line height wide
PAIR_IOU = 0.5
WORD_SHIFT_REL = 0.25
WORD_LENGTH_CHARS = 2
# Only words the engine was sure of count (ALTO WC >= WORD_CONF; a pair: both): words output where the page has no
# text (bleed-through, a page number a transformer filled with a hallucinated sentence) differ between runs at
# a low confidence, real words at about 1.0; a few per cent of the words are below 0.5
WORD_CONF = 0.5


# The outputs: which versions a unit keeps, reading ALTO and PAGE XML

def kept_by_all(kind, *folders):
    """The folder of the version of an output (logits, alto, page_xml) all the units keep: the full one, else a sparse
    one, else None."""
    common = set.intersection(*({f for f, (k, _) in kept_outputs(folder).items() if k == kind} for folder in folders))
    if kind in common:
        return kind
    return sorted(common)[0] if common else None


def _tag(el):
    return el.tag.rsplit('}', 1)[-1]


def read_alto(folder, kind, page):
    """{line id: (height, [(word, start, end, top, bottom, confidence)])} of a page's ALTO, {} without it (a word
    without WC: confidence 1)."""
    import xml.etree.ElementTree as ET
    data = read_file(folder, kind, page + '.xml') if kind else None
    if data is None:
        return {}
    out = {}
    for el in ET.parse(io.BytesIO(data)).iter():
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
    data = read_file(folder, kind, page + '.xml') if kind else None
    if data is None:
        return {}
    out = {}
    for el in ET.parse(io.BytesIO(data)).iter():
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


@functools.lru_cache(maxsize=1)
def _arabic_helper():
    from pero_ocr.core.arabic_helper import ArabicHelper
    return ArabicHelper()


def alto_words(text):
    """The words the ALTO export can write for a line's text: split at white space; of a right-to-left (Arabic) line
    also each word turned from the model's label form into text (TextLine.to_altoxml_text), which the export skips for
    a line it cannot align."""
    words = text.split()
    helper = _arabic_helper()
    if not helper.is_arabic_line(text):
        return [words]
    return [words, [helper.label_form_to_string(w) for w in words]]


def outputs_mismatch(texts, pagexml, alto, full_alto):
    """(lines checked, lines whose outputs disagree) of one side's page: the PAGE XML text and the ALTO words of a
    line against its text in the records (the words: alto_words; a line without words may be missing in ALTO). Of
    sparse outputs only the lines they hold."""
    checked = bad = 0
    for i, t in texts.items():
        in_px, in_alto = i in pagexml, i in alto
        if not in_px and not (in_alto or (full_alto and t.split())):
            continue
        checked += 1
        if in_px and pagexml[i] != t:
            bad += 1
        elif in_alto and [w[0] for w in alto[i][1]] not in alto_words(t):
            bad += 1
        elif not in_alto and full_alto and t.split():
            bad += 1
    return checked, bad


# The logits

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
    raw = read_file(folder, kind, page + '.logits') if kind else None
    if raw is None:
        return {}, {}
    data = _Unpickler(io.BytesIO(raw)).load()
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


FILLERS = range(0x100000, 0x110000)  # the private-use plane the charsets fill their unused output slots with


def charset_diff(chars_a, chars_b):
    """How far two charsets of a line's logits are apart: the characters not in both (only in base and only in new),
    without the fillers of unused output slots (FILLERS: placeholders, never characters). Their order does not matter:
    each side's logits come with its own charset (frames are compared by character, shared_symbols)."""
    def characters(chars):
        return {c for c in chars or [] if not (len(c) == 1 and ord(c) in FILLERS)}
    return len(characters(chars_a) ^ characters(chars_b))


def shared_symbols(chars_a, chars_b):
    """(columns of base, columns of new) of the symbols both charsets have, matched by character, in the base's order;
    None when a side's charset is not known."""
    if not chars_a or not chars_b:
        return None
    at = {c: j for j, c in enumerate(chars_b)}
    shared = [(j, at[c]) for j, c in enumerate(chars_a) if c in at]
    return np.array([j for j, _ in shared], dtype=int), np.array([k for _, k in shared], dtype=int)


def frame_changes(a, b, columns=None):
    """The change of every frame (step) of a line's logits: the total variation of its probabilities, 1/2 sum |p_new -
    p_base|, 0 to 1; None when the shapes differ. In probabilities, not log-probabilities: a CTC frame whose most likely
    character flips (blank and a letter swapping by one frame, the text the same) changes its log-probabilities by ~8,
    the small probabilities of noise hardly at all. With columns (shared_symbols; two charsets): only the symbols both
    have, each side's probabilities renormalized over them (the symbols of one side only, mostly of low probability,
    left out)."""
    (la, _), (lb, _) = logprobs(a), logprobs(b)
    if columns is None:
        if la.shape != lb.shape:
            return None
        return 0.5 * np.abs(np.exp(la) - np.exp(lb)).sum(axis=1)
    if la.shape[0] != lb.shape[0] or not len(columns[0]):
        return None
    pa, pb = np.exp(la)[:, columns[0]], np.exp(lb)[:, columns[1]]
    pa /= np.maximum(pa.sum(axis=1, keepdims=True), 1e-300)
    pb /= np.maximum(pb.sum(axis=1, keepdims=True), 1e-300)
    return 0.5 * np.abs(pa - pb).sum(axis=1)


# The annotated lines

ANN_KEYS = ('ann_lines', 'ann_lines_changed', 'ann_ref_chars', 'ann_edits', 'ann_errors_base', 'ann_errors_new',
            'ann_ref_chars_modern', 'ann_errors_modern_base', 'ann_errors_modern_new')


def compare_annotated(a, b, refs):
    """{test list or ALL: sums} over the annotated lines of a page (ALL: every annotated line once)."""
    out = {}
    for line_id, entries in refs.items():
        ta, tb = (a.get(line_id) or ('', ''))[0], (b.get(line_id) or ('', ''))[0]
        ref, mref = entries[0][1].accurate, entries[0][1].modern
        one = dict(ann_lines=1, ann_lines_changed=int(ta != tb), ann_ref_chars=len(ref),
                   ann_edits=Levenshtein.distance(ta, tb), ann_errors_base=Levenshtein.distance(clean(ta), ref),
                   ann_errors_new=Levenshtein.distance(clean(tb), ref))
        # the modernized CER (as score.py): old letters and signs united in both texts, long s and s alike
        one.update(ann_ref_chars_modern=len(mref),
                   ann_errors_modern_base=Levenshtein.distance(modernize(clean(ta)), mref),
                   ann_errors_modern_new=Levenshtein.distance(modernize(clean(tb)), mref))
        for name in {n for n, _ in entries} | {ALL}:
            add(out.setdefault(name, {}), one)
    return out


# A page

def compared_frames(ta, tb, na, nb, steps):
    """How many of a line's first frames (steps) are compared: CTC (steps False), the frames both have (a frame is a
    slice of the line image: frame i is the same piece of the crop on both sides, whatever text was read; a crop of
    another width has frames of one side only, not compared); a transformer (steps True), its steps up to and with the
    first character where the texts differ (step i predicts the i-th character from those before it: after the texts
    part, the steps of both predict different characters), all of them when the texts are the same."""
    n = min(na, nb)
    if steps and ta != tb:
        k = next((j for j, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
        n = min(n, k + 1)
    return n


def compare_text_page(base, new, page, kind, refs, logits_dirs=None, outputs=None, steps=False):
    a = {i: (t, c) for i, t, c in read_page(base, page)}
    b = {i: (t, c) for i, t, c in read_page(new, page)}
    sums = dict(base_lines=len(a), new_lines=len(b), lines_lost=0, lines_added=0, _lines_changed=0, base_chars=0,
                edits=0, _conf_lines=0, _conf_changed=0, _conf_changed_large=0)
    for i in a:
        if i not in b:
            sums['lines_lost'] += 1
            continue
        (ta, ca), (tb, cb) = a[i], b[i]
        sums['base_chars'] += len(ta)
        if ca or cb:
            d = abs(float(ca) - float(cb)) if ca and cb else 1.0
            sums['_conf_lines'] += 1
            sums['_conf_changed'] += d > CONF_CHANGE
            sums['_conf_changed_large'] += d > CONF_CHANGE_LARGE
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
        for i in (i for i in aa if i in ab):  # in the base's order: the page's image the same on every run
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
        # the text change by the confidence of the characters (the logits are its OCR run's, compared there)
        (la, ca), (lb, cb) = (load_logits(d, kind, page) for d in logits_dirs)
    elif kind:
        # every line both output, with logits on both sides: the same input, and what each side's signal says about it
        (la, ca), (lb, cb) = load_logits(base, kind, page), load_logits(new, kind, page)
        paired = [i for i in la.keys() & lb.keys() if i in a and i in b]
        # the charset: the symbols that differ (charset_diff), the largest over the lines; a line of another charset is
        # compared on the symbols both charsets have (shared_symbols)
        diff = {i: charset_diff(ca.get(i), cb.get(i)) if (ca.get(i) or cb.get(i))
                else int(la[i].shape[1] != lb[i].shape[1]) for i in paired}
        # frames are matched by character wherever the charsets are not the same list (other symbols, or another order)
        other = {i for i in paired
                 if list(ca.get(i) or []) != list(cb.get(i) or []) or la[i].shape[1] != lb[i].shape[1]}
        if paired:
            sums['logits_charset_diff'] = max(diff.values())
        # the frames (steps) compared (compared_frames): CTC the frames both have, a transformer its steps up to the
        # first character the texts differ in; those of one side only are not compared, not counted as changed
        changes = []
        for i in paired:
            if steps is None:
                continue
            columns = shared_symbols(ca.get(i), cb.get(i)) if i in other else None
            if i in other and columns is None:
                continue
            n = compared_frames(a[i][0], b[i][0], la[i].shape[0], lb[i].shape[0], steps)
            changes.append(frame_changes(la[i][:n], lb[i][:n], columns))
        # the lines whose logits changed their length (frames, steps; reported): CTC every line compared, a
        # transformer those with the same text (with another text its steps are another number anyway)
        length = [i for i in paired if steps is not None and (not steps or a[i][0] == b[i][0])]
        sums['_logits_lines'] = len(length)
        sums['_logits_length_changed'] = sum(la[i].shape[0] != lb[i].shape[0] for i in length)
        changes = [c for c in changes if c is not None]
        sums['_frames'] = sum(len(c) for c in changes)
        sums['_frames_changed'] = sum(int((c > FRAME_CHANGE).sum()) for c in changes)
        sums['_frames_changed_large'] = sum(int((c > FRAME_CHANGE_LARGE).sum()) for c in changes)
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


def measures(t):
    """The judged and reported measures of a row from its sums."""
    out = dict(text_change_ratio=ratio(t.get('edits', 0), t.get('base_chars', 0)),
               lines_changed_ratio=ratio(t.get('_lines_changed', 0), t.get('base_lines', 0)),
               lost_added_lines_ratio=ratio(t.get('lines_lost', 0) + t.get('lines_added', 0), t.get('base_lines', 0)))
    if t.get('_conf_lines'):
        out['conf_changed_ratio'] = round(t['_conf_changed'] / t['_conf_lines'], 6)
        out['conf_changed_large_ratio'] = round(t['_conf_changed_large'] / t['_conf_lines'], 6)
    for level in CONF_LEVELS:
        k = conf_key(level)
        if t.get(f'_{k}_chars') is not None:
            out[k] = ratio(t[f'_{k}_edits'], t[f'_{k}_chars'])
    if t.get('_text_change_c90_ratio_chars') is not None:  # the size of the page for its HEAVY limit
        out['chars_c90'] = t['_text_change_c90_ratio_chars']
    if t.get('_logits_lines'):
        out['logits_length_changed_ratio'] = ratio(t['_logits_length_changed'], t['_logits_lines'])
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
        out['frames_changed_large_ratio'] = round(t.get('_frames_changed_large', 0) / t['_frames'], 6)
    if t.get('ann_lines'):
        chars = t['ann_ref_chars']
        out.update(ann_text_change_ratio=ratio(t['ann_edits'], chars), cer_base=ratio(t['ann_errors_base'], chars),
                   cer_new=ratio(t['ann_errors_new'], chars))
        out['cer_change'] = round(out['cer_new'] - out['cer_base'], 6)
        if t.get('ann_ref_chars_modern') is not None:
            m = t['ann_ref_chars_modern']
            out.update(cer_modern_base=ratio(t['ann_errors_modern_base'], m),
                       cer_modern_new=ratio(t['ann_errors_modern_new'], m))
            out['cer_modern_change'] = round(out['cer_modern_new'] - out['cer_modern_base'], 6)
    return out


# A unit

class Unit:
    """An OCR or decoder unit of base and new: the pages both hold (their records), compared one by one, with their
    logits (a decoder: those of its OCR run) and outputs."""

    def __init__(self, uid, base, new, base_rows, new_rows, dataset, refs):
        self.base, self.new, self.dataset, self.refs = base, new, dataset, refs
        self.logits_dirs = None
        if uid.split('/')[0] == 'OCR':
            self.kind = kept_by_all('logits', base, new)
        else:
            # DECODER/<lm>@<ocr>@<cropper> decodes the logits of OCR/<ocr>@<cropper> of the same records (each side
            # its own: two different decoders may decode different OCR runs)
            self.logits_dirs = tuple(os.path.join(os.path.dirname(os.path.dirname(f)), 'OCR',
                                                  os.path.basename(os.path.normpath(f)).split('@', 1)[1])
                                     for f in (base, new))
            self.kind = kept_by_all('logits', *self.logits_dirs)

        # a transformer's logits are decoder steps, not slices of the line image (compared_frames); a CTC model's
        # frames and a transformer's steps are not compared (None: two engines of different kinds)
        kinds = {TRANSFORMER in (read_json(os.path.join(f, 'engine.json')).get('config') or '') for f in (base, new)}
        self.steps = kinds.pop() if len(kinds) == 1 else None

        def own(folder):
            return {name: kept_by_all(name, folder) for name in ('alto', 'page_xml')}
        self.outputs = dict(alto=kept_by_all('alto', base, new), base=own(base), new=own(new))

    def held(self):
        """(pages of base, pages of new)."""
        return held_pages(self.base), held_pages(self.new)

    def compare_page(self, page):
        """(sums, what to write, annotated sums per test list)."""
        return compare_text_page(self.base, self.new, page, self.kind, self.refs.get(page), self.logits_dirs,
                                 self.outputs, self.steps)

    def write_page_files(self, folder, row, drawn, reasons):
        """What differs on a page shown (reasons: the measures it is shown for: those it warns on or is HEAVY for, or
        ranks among the most different by): its text, its ALTO words when they are a reason."""
        if drawn['text']:
            write_differ(os.path.join(folder, DIFFER_TEXT, row['page']), drawn['text'])
        if drawn['words'] and 'alto_words_f1' in reasons:
            draw_words(os.path.join(folder, DIFFER_ALTO, row['page']), row['page'], drawn['words'],
                       self.dataset, row)


# What differs on a WARN or HEAVY page, next to pages.tsv: the text of base and new, an image of the ALTO words. They
# show the page's content: only for the private records, never referred to from summary.md.

DIFFER_TEXT = 'pages_that_differ_in_text'                     # the text of base and new
DIFFER_ALTO = 'pages_that_differ_in_alto_alignment'           # the ALTO words of base and new


def write_differ(path, lines):
    """A page's text as two files, <page>.base.txt and <page>.new.txt, to compare with a diff tool (meld): every line of
    the page as `line_id<TAB>text`, the same lines in the same order in both (empty text: a line only the other side
    output)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for side, k in (('base', 1), ('new', 2)):
        with open(f'{path}.{side}.txt', 'w', encoding='utf-8') as f:
            f.writelines(f'{line[0]}\t{line[k]}\n' for line in lines)


# (BGR colour, thickness): the same (TP) thin, the rest thick; unsure words (not counted) thin grey
WORD_STYLE = {'tp': ((60, 160, 60), 1), 'moved': ((0, 140, 255), 3), 'fn': ((0, 0, 230), 3), 'fp': ((0, 0, 230), 3),
              'unsure': ((150, 150, 150), 1)}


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
    scale = panel_scale(img, [b[3] - b[1] for b, _ in words['base']])  # a word box is as high as its line's text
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
    head = caption(body.shape[1], f"{page}  {row.get('verdict') or ''}  {row.get('why') or row.get('shown') or ''}  ALTO words, thin: the same "
                                  f"(grey: unsure, WC < {WORD_CONF}, not counted); thick: moved (orange), no counterpart (red)")
    write_image(path, stack([head, body], max(head.shape[1], body.shape[1])))  # the caption may be the wider


def page_cell(folder, page):
    """A page in the unit's report, linking to what differs on it (its text base and new; its ALTO words)."""
    base, new = (os.path.join(DIFFER_TEXT, page + ext) for ext in ('.base.txt', '.new.txt'))
    words = os.path.join(DIFFER_ALTO, page + IMAGE_EXT)
    links = ([f"[text base]({base}), [new]({new})"] if os.path.exists(os.path.join(folder, base)) else []) \
        + ([f"[ALTO words]({words})"] if os.path.exists(os.path.join(folder, words)) else [])
    return f"`{page}`" + (f" ({', '.join(links)})" if links else '')


# The report

MEASURE_COLS = {
    'OCR': [('text_change_ratio', 'text change (of base chars)'),
            ('text_change_c0_ratio', 'text change, lines with logits'),
            ('text_change_c50_ratio', 'text change, chars conf >= 0.5'),
            ('text_change_c80_ratio', 'text change, chars conf >= 0.8'),
            ('text_change_c90_ratio', 'text change, chars conf >= 0.9'),
            ('lines_changed_ratio', 'lines changed (of base lines)'),
            ('lost_added_lines_ratio', 'lost+added (of base lines)'),
            ('conf_changed_ratio', 'conf changed (of paired lines)'),
            ('conf_changed_large_ratio', 'conf changed a lot (of paired lines)'),
            ('frames_changed_ratio', 'logit frames changed (of compared)'),
            ('frames_changed_large_ratio', 'logit frames changed a lot (of compared)'),
            ('logits_length_changed_ratio', 'logits length changed'),
            ('logits_charset_diff', 'logits charset: symbols that differ'),
            ('alto_words_f1', 'ALTO words F1'), ('alto_words_moved', 'ALTO words moved'),
            ('alto_words_fn', 'ALTO words FN'), ('alto_words_fp', 'ALTO words FP'),
            ('outputs_mismatch_new_ratio', 'outputs disagree, new (of lines)'),
            ('outputs_mismatch_base_ratio', 'outputs disagree, base (of lines)'),
            ('ann_text_change_ratio', 'annotated: text change (of ref chars)'),
            ('cer_base', 'CER base'), ('cer_new', 'CER new'), ('cer_change', 'CER change'),
            ('cer_modern_base', 'modernized CER base'), ('cer_modern_new', 'modernized CER new'),
            ('cer_modern_change', 'modernized CER change')],
    'DECODER': [('text_change_ratio', 'text change (of base chars)'),
                ('text_change_c0_ratio', 'text change, lines with logits'),
                ('text_change_c50_ratio', 'text change, chars conf >= 0.5'),
                ('text_change_c80_ratio', 'text change, chars conf >= 0.8'),
                ('text_change_c90_ratio', 'text change, chars conf >= 0.9'),
                ('lines_changed_ratio', 'lines changed (of base lines)'),
                ('lost_added_lines_ratio', 'lost+added (of base lines)'), ('conf_changed_ratio', 'conf changed (of paired lines)'),
                ('conf_changed_large_ratio', 'conf changed a lot (of paired lines)'),
                ('alto_words_f1', 'ALTO words F1'), ('alto_words_moved', 'ALTO words moved'),
                ('alto_words_fn', 'ALTO words FN'), ('alto_words_fp', 'ALTO words FP'),
                ('outputs_mismatch_new_ratio', 'outputs disagree, new (of lines)'),
                ('outputs_mismatch_base_ratio', 'outputs disagree, base (of lines)'),
                ('ann_text_change_ratio', 'annotated: text change (of ref chars)'), ('cer_base', 'CER base'),
                ('cer_new', 'CER new'), ('cer_change', 'CER change'), ('cer_modern_base', 'modernized CER base'),
                ('cer_modern_new', 'modernized CER new'), ('cer_modern_change', 'modernized CER change')],
}

# The order of the columns of a unit's pages.tsv and page_lists.tsv (columns not named follow in their own order)
STAGE_COLS = {
    'OCR': ('base_lines', 'text_change_ratio',
            'text_change_c0_ratio', 'text_change_c50_ratio', 'text_change_c80_ratio', 'text_change_c90_ratio',
            'chars_c90', 'conf_lines_failed',
            'lines_changed_ratio', 'lost_added_lines_ratio', 'lines_lost', 'lines_added',
            'conf_changed_ratio', 'conf_changed_large_ratio',
            'frames_changed_ratio', 'frames_changed_large_ratio', 'logits_length_changed_ratio',
            'logits_charset_diff',
            'alto_words_f1', 'alto_words_precision', 'alto_words_recall', 'alto_words_fn', 'alto_words_moved',
            'alto_words_fp', 'outputs_mismatch_new_ratio', 'outputs_mismatch_base_ratio',
            'ann_text_change_ratio', 'cer_base', 'cer_new', 'cer_change', 'cer_modern_base', 'cer_modern_new',
            'cer_modern_change'),
}
STAGE_COLS['DECODER'] = STAGE_COLS['OCR']


def severity(row):
    """The sort key of a page within its verdict, the worst first: the text change, the lines lost or added, the logit
    frames changed."""
    def num(k, default):
        return default if row.get(k) in (None, '') else float(row[k])
    return tuple(-num(k, 0.0) for k in ('text_change_ratio', 'lost_added_lines_ratio', 'frames_changed_ratio'))


SUMMARY_TITLE = 'OCR and decoder'


def summary_rows(rows_of):
    """summary.md's table of the stages: [(measure, {stage: cell})], the largest difference over each stage's units
    (the CER change: its highest and lowest, so that an improvement does not hide a unit that got worse)."""
    def cells(*keys, lowest=False):
        return {s: fmt_all(*(extreme(rows, k, lowest) for k in keys)) for s, rows in rows_of.items()}

    def signed(v):
        return v if v in (None, '') else ('+' if v > 0 else '') + fmt(v)

    levels = [level for level in CONF_LEVELS if level]
    return [
        ('text change (edits / base chars)', cells('text_change_ratio')),
        ('… chars with confidence ' + ' / '.join(f'≥ {level}' for level in levels),
         cells(*(conf_key(level) for level in levels))),
        ('lines lost + added (of base lines)', cells('lost_added_lines_ratio')),
        (f'confidence changed by > {CONF_CHANGE} / > {CONF_CHANGE_LARGE} (of lines)',
         cells('conf_changed_ratio', 'conf_changed_large_ratio')),
        (f'logit frames changed, TV > {FRAME_CHANGE} / > {FRAME_CHANGE_LARGE} (of frames)',
         cells('frames_changed_ratio', 'frames_changed_large_ratio')),
        ('ALTO words F1 (lowest)', cells('alto_words_f1', lowest=True)),
        ('annotated lines: text change (of ref chars)', cells('ann_text_change_ratio')),
        ('annotated lines: CER change, highest / lowest',
         {s: fmt_all(signed(extreme(rows, 'cer_change')), signed(extreme(rows, 'cer_change', True)))
          for s, rows in rows_of.items()}),
    ]
