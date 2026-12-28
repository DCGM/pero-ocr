"""The references of a benchmark: its test lines (<benchmark>/test_lines.tsv), its test lists (<benchmark>/test_lists/),
the language and script of its pages (<benchmark>/page_content.tsv), and the form the texts are compared in. score/
scores against them, consistency/ measures the annotated lines on them.

test_lines.tsv has one line per row, tab separated, the first row names the columns: line (<page_id>-<line_id>.jpg),
page_id, accurate (the text as it is in the image) and modern (the same with old letters and signs united); other
columns are not read. The page of a line is always its page_id, never guessed from the name of the line. A test list,
<name>.txt, has only the names of its lines, one per row. page_content.tsv has the columns page_id, language and script.
The texts are NFC with single spaces and no space at the start or end: clean(). modernize() unites old letters and
signs, for the modernized CER.
"""
import os
import sys
import unicodedata
from typing import NamedTuple


class Reference(NamedTuple):
    page: str
    line_id: str
    accurate: str
    modern: str


def clean(text):
    """The text in the form of the references: NFC, single spaces, none at the start or end."""
    return ' '.join(unicodedata.normalize('NFC', text or '').split())


# The rules the modern texts of the benchmarks are made by (text_mappings/modern.txt of the production data in
# pero-ocr-private, with the abbreviation line written as an arch), longer ones first
MODERN = {
    'A\u0364': 'Ä', 'E\u0364': 'Ë', 'I\u0364': 'Ï', 'O\u0364': 'Ö', 'U\u0364': 'Ü', 'a\u0364': 'ä',
    'e\u0364': 'ë', 'i\u0364': 'ï', 'o\u0364': 'ö', 'u\u0364': 'ü', 'v\u0364': 'ü', 'V\u0364': 'Ü',
    'ä\u0364': 'ä', 'ö\u0364': 'ö', 'ü\u0364': 'ü', 'Ä\u0364': 'Ä', 'Ö\u0364': 'Ö', 'Ü\u0364': 'Ü',
    'u\u0366': 'uo', 'U\u0366': 'Uo', 'v\u0366': 'uo', 'V\u0366': 'Uo', 'ſ': 's', 'ẛ': 'ṡ', 'ꝛ': 'r', 'Ꝛ': 'R',
    'ÿ': 'y', 'Ÿ': 'Y', 'ⱥ': 'ą', 'Ⱥ': 'Ą', 'ɇ': 'ę', 'Ɇ': 'Ę', '⸗': '-', '℞': 'R', '⁰': '0', '¹': '1',
    '²': '2', '³': '3', '⁴': '4', '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9', 'ᵃ': 'a', 'ᵉ': 'e',
    'ⁱ': 'i', 'ᵒ': 'o', 'ᵘ': 'u', 'ᶜ': 'c', 'ᵈ': 'd', 'ʰ': 'h', 'ᵐ': 'm', 'ⁿ': 'n', 'ʳ': 'r', 'ˢ': 's',
    'ᵗ': 't', 'ˣ': 'x', 'ᵛ': 'u', '\u036e': 'u', '\u0363': 'a', '\u0364': 'e', '\u0365': 'i', '\u0366': 'o',
    '\u0367': 'u', '\u0368': 'c', '\u0369': 'd', '\u036a': 'h', '\u036b': 'm', '\u036c': 'r', '\u036d': 't',
    '\u036f': 'x', 'ꝰ': '9', 'ꝯ': '9', 'ȃ': 'ā', 'ȇ': 'ē', 'ȋ': 'ī', 'ȏ': 'ō', 'ȗ': 'ū', 'ȓ': 'r\u0304',
    '\u0311': '\u0304',
}


def modernize(text):
    """The text with old letters and signs united (MODERN), for the modernized CER: models that write e.g. long s and
    models that write s are scored alike. Used on the outputs and on the modern references too, so that both
    sides are always in the same form."""
    for old, new in MODERN.items():
        if old in text:
            text = text.replace(old, new)
    return unicodedata.normalize('NFC', text)


def read_table(path):
    """[{column: value}] of a tab separated file, its first row names the columns (it can start with '# ')."""
    if not os.path.isfile(path):
        sys.exit(f'{path} is missing')
    with open(path, encoding='utf-8', newline='\n') as f:
        header, *rows = [line.rstrip('\n').split('\t') for line in f if line.strip()]
    header[0] = header[0].removeprefix('#').strip()
    return [dict(zip(header, row)) for row in rows]


def load_lists(dataset):
    """{list name: [Reference]} of <benchmark>/test_lists, the texts and pages from <benchmark>/test_lines.tsv."""
    path = os.path.join(dataset, 'test_lines.tsv')
    references = {}
    for row in read_table(path):
        name, page = row['line'], row['page_id']
        if not (name.startswith(page + '-') and name.endswith('.jpg')):
            sys.exit(f'{path}: {name} is not <page_id>-<line_id>.jpg of the page {page}')
        references[name] = Reference(page, name[len(page) + 1:-len('.jpg')], row['accurate'], modernize(row['modern']))
    folder = os.path.join(dataset, 'test_lists')
    lists = {}
    for f in sorted(os.listdir(folder)):
        if not f.endswith('.txt'):
            continue
        with open(os.path.join(folder, f), encoding='utf-8') as lines:
            names = [line.strip() for line in lines if line.strip() and not line.startswith('#')]
        unknown = [name for name in names if name not in references]
        if unknown:
            sys.exit(f'{os.path.join(folder, f)}: {len(unknown)} lines are not in {path}, e.g. {unknown[0]}')
        lists[f[:-len('.txt')]] = [references[name] for name in names]
    return lists


def load_content(dataset):
    """{page: (language, script)} of <benchmark>/page_content.tsv, {} without it."""
    path = os.path.join(dataset, 'page_content.tsv')
    if not os.path.isfile(path):
        return {}
    return {row['page_id']: (row['language'], row['script']) for row in read_table(path)}


def list_pages(lists):
    """{list name: the pages of its lines}."""
    return {name: {ref.page for ref in refs} for name, refs in lists.items()}
