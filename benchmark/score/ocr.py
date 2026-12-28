"""OCR and DECODER: the score of a text unit (CER) by test list, and by language and script, its table rows, report
sections and the unit's output on the lines of each test list.

CER = edit distance / reference length, both summed over the lines. Both texts are
NFC with single spaces and no space at the start or end (references.clean; the references are stored that way). A line
the engine did not output (e.g. removed by the PAGE_PARSER confidence filter) counts as an empty transcription.
Two versions: CER against the accurate references, and modernized CER against the modern ones, where old letters and
signs are united in the reference and in the output (references.modernize: long s and s, a combining e and an umlaut,
the double hyphen and the hyphen, ...). Models that write long s and models that write s are then scored alike.

By language and script (cer_by_content.tsv, a benchmark with page_content.tsv): every line of the test lists once, by
the language and script of its page.
"""
import os
import sys

import Levenshtein

from common import table
from records import held_pages, line_key, read_page
from references import clean, list_pages, modernize

STAGES = ('OCR', 'DECODER')
ALL = 'all'


SUMS = ('chars', 'errors', 'chars_modern', 'errors_modern', 'missing_lines')


def score_line(ref, output):
    """The counts SUMS of a line, output None when the engine did not output it."""
    text = clean(output)
    return (len(ref.accurate), Levenshtein.distance(text, ref.accurate),
            len(ref.modern), Levenshtein.distance(modernize(text), ref.modern), int(output is None))


def add_up(refs, scored):
    """The columns of a row over the lines refs; NA (cer None) when refs is None."""
    if refs is None:
        return dict(lines=0, chars='', errors='', cer=None, chars_modern='', errors_modern='', cer_modern=None,
                    missing_lines='')
    s = dict(zip(SUMS, map(sum, zip(*(scored[ref] for ref in refs)))))
    return dict(lines=len(refs), chars=s['chars'], errors=s['errors'],
                cer=round(100 * s['errors'] / max(1, s['chars']), 3), chars_modern=s['chars_modern'],
                errors_modern=s['errors_modern'],
                cer_modern=round(100 * s['errors_modern'] / max(1, s['chars_modern']), 3),
                missing_lines=s['missing_lines'])


def content_groups(lists, content):
    """{(language, script): lines} of every line of the test lists once, by the content of its page; ALL for lines of
    any language or script. {} without content."""
    groups = {}
    for ref in dict.fromkeys(ref for refs in lists.values() for ref in refs) if content else ():
        if ref.page not in content:
            sys.exit(f'page_content.tsv does not have the page {ref.page}')
        language, script = content[ref.page]
        for group in ((ALL, ALL), (language, ALL), (ALL, script), (language, script)):
            groups.setdefault(group, []).append(ref)
    return dict(sorted(groups.items(), key=lambda g: (g[0][0] != ALL, g[0][1] != ALL, g[0])))


def score(records, lists, content, out):
    """Two lists of rows: for every text unit and test list, and for every text unit, language and script (none without
    content). NA (cer None) when the unit does not hold every page of the lines. Writes the unit's output on each list
    it holds to <out>/lines/<kind>/<unit>/<list>.txt."""
    rows, content_rows = [], []
    pages_of, groups = list_pages(lists), content_groups(lists, content)
    group_pages = list_pages(groups)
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
            scored = {ref: score_line(ref, hyp.get((ref.page, ref.line_id)))
                      for ref in {ref for refs in lists.values() for ref in refs} if ref.page in held}
            for name, refs in lists.items():
                complete = pages_of[name] <= held
                rows.append(dict(kind=kind, unit=unit, list=name, **add_up(refs if complete else None, scored)))
                if not complete:
                    continue
                lines_folder = os.path.join(out, 'lines', kind, unit)
                os.makedirs(lines_folder, exist_ok=True)
                with open(os.path.join(lines_folder, name + '.txt'), 'w', encoding='utf-8', newline='') as f:
                    for ref in refs:  # a line per line
                        text = (hyp.get((ref.page, ref.line_id)) or '').replace('\r', ' ').replace('\n', ' ')
                        f.write(f'{line_key(ref.page, ref.line_id)} {text}\n')
            for (language, script), refs in groups.items():
                complete = group_pages[language, script] <= held
                content_rows.append(dict(kind=kind, unit=unit, language=language, script=script,
                                         **add_up(refs if complete else None, scored)))
    return rows, content_rows


def report(rows, content_rows, lists):
    """The report's sections of the text units: their CER and modernized CER per test list, by language and by script,
    and the lines they did not output."""
    lines = []
    for value, title in (('cer', 'CER [%]'),
                         ('cer_modern', 'Modernized CER [%] (old letters and signs united, e.g. long s as s)')):
        lines += [f'## {title} of the OCR engines', '']
        lines += table([dict(r, ocr=r['unit']) for r in rows if r['kind'] == 'OCR'], 'ocr', value, lists)
        if any(r['kind'] == 'DECODER' for r in rows):
            lines += ['', f'## {title} with a decoder', '']
            lines += table([dict(r, decoder=r['unit']) for r in rows if r['kind'] == 'DECODER'], 'decoder',
                           value, lists)
        lines.append('')
    for column, other in (('language', 'script'), ('script', 'language')):
        by = [dict(r, unit=f"{r['kind']}/{r['unit']}", list=r[column]) for r in content_rows if r[other] == ALL]
        scored = {r['unit'] for r in by if r['cer'] is not None}
        by = [r for r in by if r['unit'] in scored]
        for value, title in (('cer', 'CER [%]'), ('cer_modern', 'Modernized CER [%]')) if by else ():
            lines += [f'## {title} by {column}', '']
            lines += table(by, 'unit', value, list(dict.fromkeys(r['list'] for r in by)))
            lines.append('')
    missing = [r for r in rows if r['missing_lines']]
    if missing:
        lines += ['', '## Lines of the test lists the engine did not output (counted as empty)', '']
        lines += table([dict(r, unit=f"{r['kind']}/{r['unit']}") for r in missing], 'unit', 'missing_lines', lists)
    return lines
