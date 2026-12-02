"""LINE_CROPPER: the line cropper on the lines of the benchmark's PAGE XML, on the CPU in a process pool (it runs while
the GPU units run); a unit holds its crops in one LMDB, crops.png.lmdb (key "<page>/<line_id>", the crop as PNG), and
its pages are the rows of its pages.tsv. The OCR units read the crops from it (crops_env, stored_crops)."""
import configparser
import multiprocessing
import os
import sys
import time

import cv2
import numpy as np

from common import chunks, config_text, read_page_stats, start_page

STAGE = 'LINE_CROPPER'
COLUMNS = ('page', 'seconds', 'lines')  # pages.tsv: lines cropped, on the CPU
CROPS = 'crops.png.lmdb'  # a cropper's line crops, PNG images
LMDB_MAP_SIZE = 1 << 40


def held(folder):
    """The pages a unit holds: the pages of its pages.tsv (its crops are one LMDB, so the page's row says the page is in
    it)."""
    return set(read_page_stats(folder))


def merge_unit(partial, final):
    """Add the crops computed into <partial> to the unit's LMDB in <final> (a page's crops replace the ones there). Safe
    to repeat after an interruption."""
    import lmdb
    if not os.path.isdir(os.path.join(partial, CROPS)):
        return
    src = lmdb.open(os.path.join(partial, CROPS), subdir=True, readonly=True, lock=False)
    dst = lmdb.open(os.path.join(final, CROPS), map_size=LMDB_MAP_SIZE, subdir=True)
    with src.begin() as r, dst.begin(write=True) as w:
        for key, value in r.cursor():
            w.put(key, value)
    src.close()
    dst.close()


_croppers = {}


def _crop_page(args):
    page, configs = args
    from pero_ocr.core.layout import PageLayout
    from pero_ocr.document_ocr.page_parser import PageParser
    image = cv2.imread(page['image'], 1)
    result = {}
    for name, (text, folder) in configs.items():
        if name not in _croppers:
            config = configparser.ConfigParser()
            config.read_string(text)
            _croppers[name] = PageParser(config, config_path=folder)
        start_page(page['name'], _croppers[name])
        layout = PageLayout(file=page['page_xml'])
        t0 = time.perf_counter()
        layout = _croppers[name].process_page(image, layout)
        seconds = round(time.perf_counter() - t0, 3)
        items = [(f"{page['name']}/{line.id}", cv2.imencode('.png', line.crop)[1].tobytes())
                 for line in layout.lines_iterator() if line.crop is not None]
        result[name] = (items, seconds)
    return page['name'], result


def run_crops(units, registry, dataset, workers, stop=None):
    """Crop the pages the units miss, chunk by chunk; stops after the current chunk once stop (an Event) is set."""
    import lmdb
    engines = {u.name: registry.engines['LINE_CROPPER'][u.name] for u in units}
    configs = {n: (config_text(e.config()), e.folder) for n, e in engines.items()}
    need = {}
    for u in units:
        u.check_engine(engines[u.name].files(), configs[u.name][0])
        need[u.name] = {p['name'] for p in u.missing_pages()}
    jobs = [(page, {n: c for n, c in configs.items() if page['name'] in need[n]}) for page in dataset.all_pages
            if any(page['name'] in pages for pages in need.values())]
    with multiprocessing.get_context('spawn').Pool(workers, initializer=os.nice, initargs=(10,)) as pool:
        for chunk in chunks(jobs):
            if stop is not None and stop.is_set():
                break
            active = [u for u in units if any(u.name in job[1] for job in chunk)]
            envs = {}
            for u in active:
                u.start([page for page, cropper_configs in chunk if u.name in cropper_configs])
                envs[u.name] = lmdb.open(os.path.join(u.partial, CROPS), map_size=LMDB_MAP_SIZE, subdir=True)
            by_name = {u.name: u for u in active}
            for page_name, result in pool.imap(_crop_page, chunk, chunksize=2):
                for name, (items, seconds) in result.items():
                    with envs[name].begin(write=True) as txn:
                        for key, png in items:
                            txn.put(key.encode(), png)
                    by_name[name].page_done(page_name, seconds, lines=len(items))
            for u in active:
                envs[u.name].close()
                u.finish(dict(engine=u.name, files=engines[u.name].files(), config=configs[u.name][0]))


def crops_env(out, cropper):
    import lmdb
    folder = os.path.join(out, 'LINE_CROPPER', cropper)
    if not os.path.exists(os.path.join(folder, 'engine.json')):
        sys.exit(f'LINE_CROPPER/{cropper} is not done: the OCR runs on it read their line crops from it')
    return lmdb.open(os.path.join(folder, CROPS), subdir=True, readonly=True, lock=False)


def stored_crops(env):
    """For read_pages (prepare): puts the stored crop of every line of a page on the line (line.crop), from a cropper's
    LMDB (crops_env), read in the reader thread."""
    txn = []

    def prepare(page, layout):
        if not txn:  # begun in the thread that reads
            txn.append(env.begin())
        for line in layout.lines_iterator():
            png = txn[0].get(f"{page['name']}/{line.id}".encode())
            if png is None:
                raise KeyError(f"no stored crop of line {page['name']}/{line.id}")
            line.crop = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    return prepare
