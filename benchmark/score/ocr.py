"""OCR and DECODER: the score of a text unit against the test lists (CER), its table rows, report sections and the
unit's output on the lines of each test list.

On every line of every test list, CER = edit distance / reference length, summed over the list's lines. Both texts are
NFC with single spaces and no space at the start or end (references.clean; the references are stored that way). A line
the engine did not output (e.g. removed by the PAGE_PARSER confidence filter) counts as an empty transcription.
Two versions: CER against the references as transcribed, and modernized CER, where both the reference and the output
are rewritten by the modern German rules of the training data (a vowel with a combining small e above, U+0364, to the
vowel with umlaut or diaeresis, and long s to s; the "modern_german" test sets of the PERO training scripts). Models
that write long s and models that write s are then scored alike; the modernized CER is what the older benchmarks
reported.
"""
import os

import Levenshtein

from common import table
from records import held_pages, line_key, read_page
from references import clean, list_pages

STAGES = ('OCR', 'DECODER')

MODERN = [(v + 'ͤ', u) for v, u in zip('AEIOUaeiou', 'ÄËÏÖÜäëïöü')] + [('ſ', 's')]


def modernize(text):
    """The modern German rules of the training data's modern_german test sets."""
    for old, new in MODERN:
        text = text.replace(old, new)
    return text


def score(records, lists, out):
    """A row for every text unit and test list; NA (cer None) when the unit does not hold every page of the list.
    Writes the unit's output on each list it holds to <out>/lines/<kind>/<unit>/<list>.txt."""
    rows = []
    pages_of = list_pages(lists)
    for kind in STAGES:
        folder = os.path.join(records, kind)
        if not os.path.isdir(folder):
            continue
        for unit in sorted(os.listdir(folder)):
            if not os.path.exists(os.path.join(folder, unit, 'engine.json')):
                continue
            held = held_pages(os.path.join(folder, unit))
            hyp = {}
            for page in set().union(*pages_of.values()) & held:
                for line_id, text, conf in read_page(os.path.join(folder, unit), page):
                    hyp[(page, line_id)] = text
            for name, refs in lists.items():
                if not pages_of[name] <= held:
                    rows.append(dict(kind=kind, unit=unit, list=name, lines=0, chars='', errors='', cer=None,
                                     chars_modern='', errors_modern='', cer_modern=None, missing_lines=''))
                    continue
                n = chars = errors = chars_m = errors_m = missing = 0
                compare = []
                for page, line_id, ref in refs:
                    hyp_text = hyp.get((page, line_id))
                    missing += hyp_text is None
                    hyp_text = hyp_text or ''
                    one_line = hyp_text.replace('\r', ' ').replace('\n', ' ')  # the test-list format: a line per line
                    compare.append(f"{line_key(page, line_id)} {one_line}\n")
                    n += 1
                    text = clean(hyp_text)
                    chars += len(ref)
                    errors += Levenshtein.distance(text, ref)
                    chars_m += len(modernize(ref))
                    errors_m += Levenshtein.distance(modernize(text), modernize(ref))
                lines_folder = os.path.join(out, 'lines', kind, unit)
                os.makedirs(lines_folder, exist_ok=True)
                with open(os.path.join(lines_folder, name + '.txt'), 'w', encoding='utf-8', newline='') as f:
                    f.write(''.join(compare))
                rows.append(dict(kind=kind, unit=unit, list=name, lines=n, chars=chars, errors=errors,
                                 cer=round(100 * errors / max(1, chars), 3), chars_modern=chars_m,
                                 errors_modern=errors_m, cer_modern=round(100 * errors_m / max(1, chars_m), 3),
                                 missing_lines=missing))
    return rows


def report(rows, lists):
    """The report's sections of the text units: their CER and modernized CER per test list, and the lines they did
    not output."""
    lines = []
    for value, title in (('cer', 'CER [%]'), ('cer_modern', 'Modernized CER [%] (long s as s, combining e as umlaut)')):
        lines += [f'## {title} of the OCR engines', '']
        lines += table([dict(r, ocr=r['unit']) for r in rows if r['kind'] == 'OCR'], 'ocr', value, lists)
        if any(r['kind'] == 'DECODER' for r in rows):
            lines += ['', f'## {title} with a decoder', '']
            lines += table([dict(r, decoder=r['unit']) for r in rows if r['kind'] == 'DECODER'], 'decoder',
                           value, lists)
        lines.append('')
    missing = [r for r in rows if r['missing_lines']]
    if missing:
        lines += ['', '## Lines of the test lists the engine did not output (counted as empty)', '']
        lines += table([dict(r, unit=f"{r['kind']}/{r['unit']}") for r in missing], 'unit', 'missing_lines', lists)
    return lines
