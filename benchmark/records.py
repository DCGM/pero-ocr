"""The per-page files of the OCR and DECODER units of the benchmark records (infer.py writes them, score/ and
consistency/ read them).

A unit holds a page when it holds its lines file:

    lines/<page>.tsv      every line of the engine's output, in its order: line_id, confidence (full precision, empty
                          when the line has none), text (as the engine wrote it); a line of the input the engine did
                          not output (e.g. removed by the PAGE_PARSER confidence filter) is not there; tab-separated,
                          a tab, newline or backslash in the text escaped by a backslash (csv, QUOTE_NONE,
                          escapechar '\\')

The other outputs of a unit are pero-ocr's exports, written by infer.py, each in a folder of its own: <kind>/ (page_xml,
logits, alto) for every line, <kind>.1in<N>/ for one line in N (sparse); output_folder names it, kept_outputs lists the
ones a unit keeps. logits_of_lines cuts the lines of a sparse subset out of a page's logits.

Every file is written under a temporary name and renamed, so a page is either there completely or not at all; deleting
a page's files makes the next run compute it again.

Packed records: finished records can be packed for keeping (`python benchmark/records.py --pack <folder>`): each of
these folders of a unit (lines/, the outputs, a layout unit's page_xml/) becomes <name>.zip holding <name>/<file>, the
same files, a third of the size in a few files instead of thousands (a page's file can still be listed and read
without unpacking: `unzip -l`, `unzip -p`). The readers (score.py, consistency.py) read both; infer.py refuses packed
records: `--unpack` them before running into them or adopting from them.
"""
import argparse
import csv
import functools
import io
import os
import pickle
import re
import shutil
import sys
import zipfile

LINES = 'lines'
HEADER = ['line_id', 'confidence', 'text']
DIALECT = dict(delimiter='\t', lineterminator='\n', quoting=csv.QUOTE_NONE, escapechar='\\')


def output_folder(kind, n=None):
    """Where a unit keeps an output: <kind>/ for every line, <kind>.1in<n>/ for one line in n."""
    return kind if n is None else f'{kind}.1in{n}'


def kept_outputs(folder):
    """{folder name: (kind, n)} of every subfolder of a unit named as output_folder names an output (n None: every
    line), packed (<name>.zip) or not; also lines/, as kind 'lines'. Empty for a folder that is not there."""
    if not os.path.isdir(folder):
        return {}
    kept = {}
    for f in sorted(os.listdir(folder)):
        name = f[:-len(ZIP)] if f.endswith(ZIP) and os.path.isfile(os.path.join(folder, f)) else f
        m = re.fullmatch(r'([a-z_]+)(?:\.1in(\d+))?', name)
        if m and (name != f or os.path.isdir(os.path.join(folder, f))):
            kept[name] = (m.group(1), None if m.group(2) is None else int(m.group(2)))
    return kept


# Reading a unit's files, packed or not

ZIP = '.zip'


@functools.lru_cache(maxsize=32)
def _zip(path):
    """(the open zip, {member name: its info}) of a packed folder."""
    z = zipfile.ZipFile(path)
    return z, {i.filename: i for i in z.infolist() if not i.is_dir()}


def names(folder, sub, ext=''):
    """The names of the files in a unit's subfolder sub (or in <sub>.zip), those ending in ext, without hidden ones;
    empty when it has neither."""
    d = os.path.join(folder, sub)
    if os.path.isdir(d):
        found = os.listdir(d)
    elif os.path.isfile(d + ZIP):
        found = [m[len(sub) + 1:] for m in _zip(d + ZIP)[1] if m.startswith(sub + '/')]
    else:
        return set()
    return {f for f in found if f.endswith(ext) and not f.startswith('.')}


def read_file(folder, sub, name):
    """The bytes of a file of a unit's subfolder sub (or of <sub>.zip), None without it."""
    path = os.path.join(folder, sub, name)
    if os.path.isfile(path):
        with open(path, 'rb') as f:
            return f.read()
    packed = os.path.join(folder, sub) + ZIP
    if os.path.isfile(packed):
        z, members = _zip(packed)
        info = members.get(f'{sub}/{name}')
        return z.read(info) if info is not None else None
    return None


def line_key(page, line_id):
    """The key of a line where the lines of all pages are together, only made from the ids and never taken apart."""
    return f'{page}-{line_id}.jpg'


def write_file(path, data):
    """Write a file under a temporary name and rename it: it is there completely or not at all."""
    _write(path, data)


def _write(path, data):
    tmp = os.path.join(os.path.dirname(path), f'.{os.path.basename(path)}.{os.getpid()}.tmp')
    with open(tmp, 'wb' if isinstance(data, bytes) else 'w', **({} if isinstance(data, bytes) else
                                                                 dict(encoding='utf-8', newline=''))) as f:
        f.write(data)
    os.replace(tmp, path)


def write_page(folder, page, rows):
    """rows: (line_id, text, confidence) of every line of the engine's output, confidence a string ('' for none)."""
    os.makedirs(os.path.join(folder, LINES), exist_ok=True)
    tsv = io.StringIO()
    w = csv.writer(tsv, **DIALECT)
    w.writerow(HEADER)
    w.writerows([(line_id, conf, text) for line_id, text, conf in rows])
    _write(os.path.join(folder, LINES, page + '.tsv'), tsv.getvalue())


def read_page(folder, page):
    """[(line_id, text, confidence)] of a page the unit holds."""
    data = read_file(folder, LINES, page + '.tsv')
    if data is None:
        raise FileNotFoundError(os.path.join(folder, LINES, page + '.tsv'))
    table = list(csv.reader(io.StringIO(data.decode('utf-8'), newline=''), **DIALECT))
    if table[0] != HEADER:
        raise ValueError(f'{os.path.join(folder, LINES, page)}.tsv: unexpected header {table[0]}')
    return [(line_id, text, conf) for line_id, conf, text in table[1:]]


def held_pages(folder):
    """The pages a unit holds: their lines file there."""
    return {f[:-4] for f in names(folder, LINES, '.tsv')}


def logits_of_lines(data, line_ids):
    """pero-ocr's logits of a page (PageLayout.save_logits_bytes) limited to the lines line_ids, in the same format;
    None when none of them has logits."""
    page = pickle.loads(data)
    ids = [k for k in line_ids if page.get(k) is not None]
    if not ids:
        return None
    out = {k: page[k] for k in ids}
    for key in ('line_characters', 'logit_coords'):
        out[key] = {k: page.get(key, {}).get(k) for k in ids}
    return pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL)


# A commit's records

def commit_folder(results, value):
    """The name of the records folder in results (the evaluation dir) of a commit given by its full hash or by a prefix
    of it that only one commit's records there have; None when no records match. Exits when the prefix is ambiguous."""
    if value and os.path.isdir(os.path.join(results, value)):
        return value
    if not re.fullmatch(r'[0-9a-f]{4,39}', value) or not os.path.isdir(results):
        return None
    found = sorted(n for n in os.listdir(results)
                   if n.startswith(value) and re.fullmatch(r'[0-9a-f]{40}', n) and os.path.isdir(os.path.join(results, n)))
    if len(found) > 1:
        sys.exit(f'{value} is ambiguous in {results}: {", ".join(found)}')
    return found[0] if found else None


# Packing finished records

STAGES = ('LAYOUT_PARSER', 'LINE_CROPPER', 'OCR', 'DECODER')


def unit_folders(root):
    """The unit folders under root: <root>/[<benchmark>/]<STAGE>/<unit>/ (root a commit's or a free run's records, or
    one benchmark of them); not the .partial ones of an interrupted run."""
    found = []
    for d, subs, _ in os.walk(root):
        if os.path.basename(d) in STAGES:
            found += [os.path.join(d, u) for u in sorted(subs) if not u.endswith('.partial')]
            subs[:] = []
        elif os.path.basename(d) == 'consistency':
            subs[:] = []
    return sorted(found)


def packed(folder):
    """The packed folders (<name>.zip) of a unit."""
    return sorted(f for f in kept_outputs(folder) if os.path.isfile(os.path.join(folder, f + ZIP)))


def pack_unit(folder):
    """Packs each output folder of a unit into <name>.zip (members <name>/<file>), checks the zip against the folder
    and removes the folder; (folders packed, files)."""
    folders = files = 0
    for sub in kept_outputs(folder):
        src = os.path.join(folder, sub)
        if not os.path.isdir(src):
            continue
        dst = src + ZIP
        if os.path.exists(dst):
            sys.exit(f'{src}: both the folder and {sub}{ZIP}; unpack first')
        found = sorted(os.listdir(src))
        if any(not os.path.isfile(os.path.join(src, f)) for f in found):
            sys.exit(f'{src}: holds more than files; not packed')
        tmp = os.path.join(folder, f'.{sub}{ZIP}.{os.getpid()}.tmp')
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for f in found:
                z.write(os.path.join(src, f), f'{sub}/{f}')
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None or sorted(i.filename for i in z.infolist()) != [f'{sub}/{f}' for f in found]:
                sys.exit(f'{tmp}: does not hold {src} as it is; nothing removed')
        os.replace(tmp, dst)
        shutil.rmtree(src)
        folders, files = folders + 1, files + len(found)
    return folders, files


def unpack_unit(folder):
    """Unpacks each <name>.zip of a unit back into its folder and removes the zip; (folders unpacked, files)."""
    folders = files = 0
    for sub in packed(folder):
        src = os.path.join(folder, sub + ZIP)
        if os.path.exists(os.path.join(folder, sub)):
            sys.exit(f'{folder}: both {sub}/ and {sub}{ZIP}; not unpacked')
        tmp = os.path.join(folder, f'.{sub}.{os.getpid()}.tmp')
        with zipfile.ZipFile(src) as z:
            members = [i for i in z.infolist() if not i.is_dir()]
            if any(os.path.dirname(i.filename) != sub or os.path.basename(i.filename) in ('', '.', '..')
                   for i in members):
                sys.exit(f'{src}: holds files outside {sub}/; not unpacked')
            os.makedirs(tmp)
            for i in members:
                with z.open(i) as f, open(os.path.join(tmp, os.path.basename(i.filename)), 'wb') as g:
                    shutil.copyfileobj(f, g)
        os.rename(tmp, os.path.join(folder, sub))
        os.remove(src)
        folders, files = folders + 1, files + len(members)
    return folders, files


def main():
    p = argparse.ArgumentParser(description='Pack finished records for keeping (each unit\'s many-file folders as '
                                            'zip), or unpack them to run into them again.')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--pack', metavar='FOLDER', help='records: a commit\'s, a free run\'s or one benchmark of them')
    g.add_argument('--unpack', metavar='FOLDER', help='the same, packed')
    args = p.parse_args()
    root = args.pack or args.unpack
    units = unit_folders(root)
    if not units:
        sys.exit(f'{root}: no units')
    if args.pack:
        partial = [d for d, subs, _ in os.walk(root) for s in subs if s.endswith('.partial')]
        if partial:
            sys.exit(f'{root}: an unfinished run (.partial folders in {sorted(set(partial))[0]}); not packed')
    done = folders = files = 0
    for unit in units:
        f, n = (pack_unit if args.pack else unpack_unit)(unit)
        done, folders, files = done + bool(f), folders + f, files + n
    print(f'{"packed" if args.pack else "unpacked"}: {folders} folders of {done} units, {files} files')


if __name__ == '__main__':
    main()
