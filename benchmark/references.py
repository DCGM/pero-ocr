"""The references of a benchmark: its test lists (<benchmark>/test_lists/<name>.test_list) and the form their text is
stored in. score/ scores against them, consistency/ measures the annotated lines on them.

A test list has one line per row, "<page>-<line_id>.jpg <reference text>", where <page> is the page's file name in
the benchmark. The reference text is NFC with single spaces and no space at the start or end: clean(). modernize()
rewrites a text by the modern German rules of the training data, for the modernized CER.
"""
import os
import sys
import unicodedata


def clean(text):
    """The text in the form of the references: NFC, single spaces, none at the start or end."""
    return ' '.join(unicodedata.normalize('NFC', text or '').split())


# The modern German rules of the training data (the "modern_german" test sets of the PERO training scripts): a vowel with
# a combining small e above (U+0364) to the vowel with umlaut or diaeresis, long s to s
MODERN = [(v + '\u0364', u) for v, u in zip('AEIOUaeiou', 'ÄËÏÖÜäëïöü')] + [('ſ', 's')]


def modernize(text):
    """The text by the modern German rules of the training data (MODERN), for the modernized CER: models that write
    long s and models that write s are scored alike."""
    for old, new in MODERN:
        text = text.replace(old, new)
    return text


def load_lists(dataset):
    """{list name: [(page, line_id, reference text)]} of <benchmark>/test_lists."""
    pages = sorted({os.path.splitext(f)[0] for f in os.listdir(os.path.join(dataset, 'page_xml'))}, key=len,
                   reverse=True)
    folder = os.path.join(dataset, 'test_lists')
    lists = {}
    for f in sorted(os.listdir(folder)):
        if not f.endswith('.test_list'):
            continue
        rows = []
        with open(os.path.join(folder, f), encoding='utf-8') as lines:
            for line in lines:
                key, _, text = line.rstrip('\n').partition(' ')
                key = key[:-len('.jpg')] if key.endswith('.jpg') else key
                page = next((p for p in pages if key.startswith(p + '-')), None)
                if page is None:
                    sys.exit(f'{os.path.join(folder, f)}: {key}: no page of the benchmark')
                rows.append((page, key[len(page) + 1:], text))
        lists[f[:-len('.test_list')]] = rows
    return lists


def list_pages(lists):
    """{list name: the pages of its lines}."""
    return {name: {page for page, _, _ in refs} for name, refs in lists.items()}
