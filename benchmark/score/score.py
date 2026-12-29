#!/usr/bin/env python3
"""Score the inference records of one commit against the test lists of each benchmark.

    python benchmark/score/score.py                          # the records of the current commit, every benchmark
    python benchmark/score/score.py --commit <hash>          # any commit with records in $PERO_OCR_EVALUATION
    python benchmark/score/score.py --benchmarks main        # only some benchmarks
    python benchmark/score/score.py --out ~/bench/try1       # the records of a free run (infer.py --out)

Reads the records of each benchmark, <commit>/<benchmark>/ (or <out>/<benchmark>/), and test_lines.tsv, test_lists/ and
page_content.tsv of <data>/<benchmark>/ (their format: references.py), writes <commit>/<benchmark>/score/: cer.tsv,
cer_by_content.tsv (by language and script) and report.md, and
lines/<OCR or DECODER>/<unit>/<test list>.txt: "<page_id>-<line_id>.jpg <text>", the unit's output on exactly the
lines of the test list, in its order, to compare with another unit's line by line, e.g. in meld. Run it again after more
units were inferred; it scores whatever is there.

A unit is scored on a test list (a language, a script) when it holds every page of it (the pages whose files it has);
otherwise its score there is NA. Which pages were inferred is up to infer.py and its registry; this script does not read it.

This script finds the records, runs the scoring of each stage and writes the report. What a stage scores, its rows and
report sections are in its own module next to it: ocr.py (OCR, DECODER: CER); common.py holds only what all use
alike.

Layout (LAYOUT_PARSER/ units) is not scored: the benchmarks have no reference layouts (their PAGE XML is right only
for the annotated lines, regions and unannotated lines are missing), so any score would be unfair. See docs/benchmark.md.
Nor is the line cropper (LINE_CROPPER/).
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(1, os.path.dirname(HERE))  # benchmark/: records.py, references.py

import ocr  # noqa: E402
from common import write_tsv  # noqa: E402
from records import commit_folder  # noqa: E402
from references import load_content, load_lists  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))


def write_report(path, commit, dataset_name, env, text_rows, content_rows, lists):
    lines = [f'# Benchmark {commit}: {dataset_name}', '',
             f"Python {env['python']}, torch {env['packages'].get('torch')}, GPU {env['gpu']}. "
             f"{len(lists)} test lists, {sum(len(v) for v in lists.values())} lines.", '',
             ]
    lines += ocr.report(text_rows, content_rows, lists)
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--benchmarks-dir', default=os.environ.get('PERO_OCR_BENCHMARKS'))
    p.add_argument('--evaluation-dir', default=os.environ.get('PERO_OCR_EVALUATION'))
    p.add_argument('--commit', help='the commit whose records to score: its full hash or a unique prefix (default: the '
                                    'current commit)')
    p.add_argument('--out', help='the folder of a free run (infer.py --out) instead of a commit')
    p.add_argument('--benchmarks', nargs='*', help='only these benchmarks')
    args = p.parse_args()
    if not args.benchmarks_dir or not (args.evaluation_dir or args.out):
        sys.exit('--benchmarks-dir and --evaluation-dir or --out (or PERO_OCR_BENCHMARKS and PERO_OCR_EVALUATION) are required')
    if args.out:
        root, label = args.out, os.path.basename(os.path.normpath(args.out))
    else:
        label = args.commit or subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'], check=True,
                                              capture_output=True, text=True).stdout.strip()
        label = commit_folder(args.evaluation_dir, label) or label
        root = os.path.join(args.evaluation_dir, label)
    if not os.path.isdir(root):
        sys.exit(f'no records in {root}')
    found = sorted(n for n in os.listdir(root) if os.path.isfile(os.path.join(root, n, 'benchmark.json')))
    missing = sorted(set(args.benchmarks or []) - set(found))
    if missing:
        sys.exit(f'no records of {", ".join(missing)} in {root}')
    if not found:
        sys.exit(f'no records in {root} (a benchmark\'s records are a folder with benchmark.json)')
    for name in found:
        records, dataset = os.path.join(root, name), os.path.join(args.benchmarks_dir, name)
        if args.benchmarks and name not in args.benchmarks:
            continue
        if not os.path.isdir(os.path.join(dataset, 'test_lists')):
            print(f'{name}: no test lists in {dataset}, not scored')
            continue
        with open(os.path.join(records, 'environment.json')) as f:
            env = json.load(f)
        lists = load_lists(dataset)
        out = os.path.join(records, 'score')
        os.makedirs(out, exist_ok=True)
        text_rows, content_rows = ocr.score(records, lists, load_content(dataset), out)
        write_tsv(os.path.join(out, 'cer.tsv'), text_rows)
        write_tsv(os.path.join(out, 'cer_by_content.tsv'), content_rows)
        write_report(os.path.join(out, 'report.md'), label, name, env, text_rows, content_rows, lists)
        print(os.path.join(out, 'report.md'))


if __name__ == '__main__':
    main()
