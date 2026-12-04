"""What every stage's units use alike: the run-wide settings, every page processed on its own (seeding, PageState),
the benchmark's pages and reading them, measuring an engine's call, and a unit's folder (engine.json, unit.json,
pages.tsv, the chunks a run adds). Only general things: how a stage runs, what it records and which pages it holds
belong to its own module (layout.py, cropper.py, ocr.py, decoder.py)."""
import csv
import datetime
import hashlib
import io
import json
import logging
import os
import queue
import random
import shutil
import sys
import threading
import time

import cv2
import numpy as np

logger = logging.getLogger('infer')


STAGES = ('LAYOUT_PARSER', 'LINE_CROPPER', 'OCR', 'DECODER')
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.webp', '.jp2')
# A unit adds its computed pages to its folder every CHUNK_PAGES pages (--chunk-pages). 25 pages are under 10 minutes
# for the slowest units of the eb446a3 run (decoders, ~22 s a page) and half a minute for a median unit (~0.7 s a page).
CHUNK_PAGES = 25
KEEP_TORCHSCRIPT_FUSER = False  # --keep-torchscript-fuser
FORCE_ENGINE = False  # --force-model
DEVICE = 'cuda'  # --device of the process that runs the units: a GPU, cuda (the GPU it sees) or cuda:N; cpu in a CPU run


def device():
    """The torch device the units of this process run on (DEVICE), resolved at the first unit: an explicit GPU, so a
    unit fails without one instead of running on the CPU, or the CPU in a CPU run (--device cpu)."""
    global _device
    if _device is None:
        from pero_ocr.utils.device import resolve_device
        _device = resolve_device(DEVICE)
    return _device


_device = None


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def config_text(config):
    out = io.StringIO()
    config.write(out)
    return out.getvalue()


def chunks(items):
    """<items> in chunks of CHUNK_PAGES (the caller adds each chunk to its unit before taking the next, so an
    interruption loses at most one chunk)."""
    for i in range(0, len(items), CHUNK_PAGES):
        yield items[i:i + CHUNK_PAGES]


# ----------------------------------------------------------------------------------------------------------------------
# Every page on its own


def page_seed(name):
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16)


def seed_page(name):
    """Seed every random generator pero-ocr uses from the page name (issue #100)."""
    np.random.seed(page_seed(name))
    random.seed(page_seed(name))


_MISSING = object()


def _parser_objects(root):
    """pero-ocr's objects reachable from a PageParser (its engines and their helpers), not the models (torch modules,
    tensors) or arrays."""
    import torch
    seen, out, todo = set(), [], [root]
    while todo:
        obj = todo.pop()
        if id(obj) in seen or isinstance(obj, (torch.nn.Module, torch.Tensor, np.ndarray)):
            continue
        seen.add(id(obj))
        if isinstance(obj, dict):
            todo += list(obj.values())
        elif isinstance(obj, (list, tuple, set)):
            todo += list(obj)
        elif type(obj).__module__.startswith('pero_ocr') and hasattr(obj, '__dict__'):
            out.append(obj)
            todo += list(vars(obj).values())
    return out


def _in_place(obj):
    """What a restore of the attributes cannot undo: the content of an object's containers and arrays."""
    def item(x):
        return x if isinstance(x, (int, float, str, bool, type(None))) else id(x)
    fp = {}
    for k, v in vars(obj).items():
        if isinstance(v, np.ndarray):
            fp[k] = (v.shape, str(v.dtype), hashlib.md5(v.tobytes()).hexdigest() if v.size <= 10 ** 6 else v.size)
        elif isinstance(v, dict):
            fp[k] = tuple((item(a), item(b)) for a, b in v.items())
        elif isinstance(v, (list, set)):
            fp[k] = tuple(item(x) for x in v)
    return fp


class PageState:
    """Every page is processed as if it were the first: the attributes of pero-ocr's objects in a parser (not the
    models) as after loading, restored before every page. pero-ocr keeps state from page to page in production
    (LAYOUT_CNN: the downsample it adapted to, TorchParseNet.last_downsample; a decoder with CARRY_H_OVER: the last
    line of the page before, PageDecoder.last_line; issue #96); a page's records must not depend on the pages before
    it (their order, a page list, a resumed run). A container or array changed in place cannot be restored: the run
    stops and names it."""

    def __init__(self, parser):
        self.saved = [(obj, dict(vars(obj)), _in_place(obj)) for obj in _parser_objects(parser)]

    def restore(self):
        for obj, attrs, fp in self.saved:
            d = vars(obj)
            for k in [k for k in d if k not in attrs]:
                del d[k]
            for k, v in attrs.items():
                if d.get(k, _MISSING) is not v:
                    d[k] = v
            if _in_place(obj) != fp:
                changed = sorted(k for k in set(fp) | set(_in_place(obj)) if fp.get(k) != _in_place(obj).get(k))
                sys.exit(f'{type(obj).__module__}.{type(obj).__name__}: {", ".join(changed)} changed in place on a page; '
                         f'its state would carry over to the next page (PageState cannot restore it)')


_PAGE_STATES = {}  # parser -> its PageState, recorded before its first page


def start_page(name, parser):
    """Before every page an engine processes: the parser back to its state after loading (PageState) and the random
    generators seeded from the page name."""
    state = _PAGE_STATES.get(parser)
    if state is None:
        _PAGE_STATES[parser] = PageState(parser)
    else:
        state.restore()
    seed_page(name)


# ----------------------------------------------------------------------------------------------------------------------
# The benchmark and its pages


class Dataset:
    """<folder>/images/<page>.<ext> and <folder>/page_xml/<page>.xml; a page is {'name', 'image', 'page_xml'}."""

    def __init__(self, folder):
        self.folder = folder
        self.name = os.path.basename(os.path.normpath(folder))
        images, xmls = os.path.join(folder, 'images'), os.path.join(folder, 'page_xml')
        if not os.path.isdir(images) or not os.path.isdir(xmls):
            sys.exit(f'{folder}: a benchmark needs images/ and page_xml/')
        by_name = {}
        for f in sorted(os.listdir(images)):
            stem, ext = os.path.splitext(f)
            if ext.lower() not in IMAGE_EXTENSIONS:
                continue
            if stem in by_name:
                sys.exit(f'{folder}: two images of page {stem}')
            by_name[stem] = os.path.join(images, f)
        xml_names = {os.path.splitext(f)[0] for f in os.listdir(xmls) if f.endswith('.xml')}
        if set(by_name) != xml_names:
            only_images, only_xml = sorted(set(by_name) - xml_names), sorted(xml_names - set(by_name))
            sys.exit(f'{folder}: images and page_xml do not match; without PAGE XML: {only_images[:5]}, without an '
                     f'image: {only_xml[:5]}')
        self.all_pages = [dict(name=n, image=p, page_xml=os.path.join(xmls, n + '.xml')) for n, p in by_name.items()]
        self.pages = self.all_pages  # the pages to process (a trial takes the first few)

    def fingerprint(self):
        return {os.path.relpath(f, self.folder): md5_file(f)
                for p in self.all_pages for f in (p['image'], p['page_xml'])}


def read_pages(pages, with_layout=True, prepare=None, depth=3):
    """(page, image, layout) of every page, read by a thread while the GPU works; prepare(page, layout), when given,
    runs in that thread on every page (e.g. the line crops of a cropper put on the lines, cropper.stored_crops)."""
    from pero_ocr.core.layout import PageLayout
    q = queue.Queue(maxsize=depth)

    def worker():
        try:
            for page in pages:
                image = cv2.imread(page['image'], 1)
                layout = PageLayout(file=page['page_xml']) if with_layout else None
                if prepare is not None:
                    prepare(page, layout)
                q.put((page, image, layout))
            q.put(None)
        except Exception as e:
            q.put(e)

    threading.Thread(target=worker, daemon=True).start()
    while (item := q.get()) is not None:
        if isinstance(item, Exception):
            raise item
        yield item


def measured(fn, *args):
    """Run fn(*args) and return (its result, wall seconds, peak GPU memory in MB or '' without a GPU): the processing
    of one page by an engine, without reading its input or writing its output."""
    import torch
    gpu = torch.cuda.is_available() and torch.cuda.is_initialized()
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    result = fn(*args)
    if gpu or (torch.cuda.is_available() and torch.cuda.is_initialized()):
        torch.cuda.synchronize()
        peak = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    else:
        peak = ''
    return result, round(time.perf_counter() - t0, 3), peak


# ----------------------------------------------------------------------------------------------------------------------
# Units


ENGINE_FIELDS = ('unit', 'engine', 'files', 'config')  # engine.json: what every unit records, the engine it ran


def read_unit(folder):
    """A unit's record: engine.json (unit, engine, files, config; a unit is complete when it has it) and unit.json (only
    adopted_from, engine_changes when they apply), as one dict; None for a unit that does not exist."""
    path = os.path.join(folder, 'engine.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        info = json.load(f)
    extra = os.path.join(folder, 'unit.json')
    if os.path.exists(extra):
        with open(extra) as f:
            info.update(json.load(f))
    return info


def write_unit(folder, info):
    """Write a unit's record (read_unit): unit.json first, engine.json last (its presence marks a complete unit)."""
    for name, part in (('unit.json', {k: v for k, v in info.items() if k not in ENGINE_FIELDS}),
                       ('engine.json', {k: info[k] for k in ENGINE_FIELDS})):
        path = os.path.join(folder, name)
        if name == 'unit.json' and not part:
            if os.path.exists(path):
                os.remove(path)
            continue
        tmp = os.path.join(folder, f'.{name}.tmp')
        with open(tmp, 'w') as f:
            json.dump(part, f, indent=1, ensure_ascii=False)
        os.replace(tmp, path)


def recorded_pages(folder, held):
    """The pages a unit holds: held(folder), its stage's (each stage module's held); empty when it was never run."""
    if read_unit(folder) is None:
        return set()
    return held(folder)


def need_pages(uid, held, out, pages):
    """Stop unless the finished unit <uid> holds <pages> (page dicts): a unit reads them from it. held: the pages a
    unit of its stage holds (that stage module's held)."""
    have = recorded_pages(os.path.join(out, uid), held)
    lacking = [p['name'] for p in pages if p['name'] not in have]
    if lacking:
        sys.exit(f'{uid} does not hold {len(lacking)} of the pages needed from it ({", ".join(lacking[:5])}); run it '
                 f'first')


PAGE_STATS = 'pages.tsv'  # per unit: the processing of every page, the columns of its stage (its module's COLUMNS)


def read_page_stats(folder):
    path = os.path.join(folder, PAGE_STATS)
    if not os.path.exists(path):
        return {}
    with open(path, newline='') as f:
        return {r['page']: r for r in csv.DictReader(f, delimiter='\t')}


def write_page_stats(folder, rows, order, columns):
    """<folder>/pages.tsv: {page: row}, in the benchmark's page order, in columns (the stage's)."""
    tmp = os.path.join(folder, '.' + PAGE_STATS + '.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(columns), delimiter='\t',
                           lineterminator='\n')
        w.writeheader()
        for page in sorted(rows, key=lambda p: order.get(p, len(order))):
            w.writerow({k: rows[page].get(k, '') for k in w.fieldnames})
    os.replace(tmp, os.path.join(folder, PAGE_STATS))


class Unit:
    """A unit's folder holds the pages it was run on: one set of files per page (OCR, DECODER: records.py; layout:
    page_xml/<page>.xml), the line crops of a cropper in one LMDB (its pages: pages.tsv). A run computes the pages the
    registry gives it that the unit does not hold, a chunk at a time, into <unit>.partial/ and then moves them into
    the unit (a top-up), or, for a new unit, renames the folder. Deleting a page's files makes the next run compute
    the page again. Its stage's module (mod: layout, cropper, ocr, decoder) gives the pages it holds (held), the
    columns of its pages.tsv (COLUMNS) and how a chunk is added to it (merge_unit, if it has its own)."""

    def __init__(self, mod, name, out, dataset, wanted):
        self.mod, self.stage, self.name, self.dataset = mod, mod.STAGE, name, dataset
        self.wanted = wanted  # the pages the registry gives it (of the pages processed, --pages)
        self.final = os.path.join(out, self.stage, name)
        self.partial = self.final + '.partial'

    @property
    def id(self):
        return f'{self.stage}/{self.name}'

    def info(self):
        return read_unit(self.final)

    def recorded(self):
        return recorded_pages(self.final, self.mod.held)

    def missing_pages(self):
        """The pages to compute, in the benchmark's order."""
        have = self.recorded()
        return [p for p in self.dataset.all_pages if p['name'] in self.wanted and p['name'] not in have]

    def done(self):
        return not self.missing_pages()

    def check_engine(self, files, config):
        """A top-up only with the engine the unit was recorded with, unless --force-model: then the change is recorded
        in unit.json ("engine_changes") when the pages are added."""
        info = self.info()
        self.engine_change = None
        if info is None or (info.get('files') == files and info.get('config') == config):
            return
        if not FORCE_ENGINE:
            sys.exit(f'{self.id}: the engine (its files or config) is not the one the unit was recorded with; adding '
                     f'pages would mix two engines: delete {self.final} to run it again (--force-model to add them '
                     f'anyway)')
        old_files, old_config = info.get('files') or {}, info.get('config')
        change = {'files_before': {f: old_files.get(f) for f in sorted(set(old_files) | set(files))
                                   if old_files.get(f) != files.get(f)}}
        if old_config != config:
            change['config_before'] = old_config
        logger.warning(f'{self.id}: adding pages with another engine than the unit was recorded with (--force-model): '
                       + ', '.join(change['files_before']) + (' config' if 'config_before' in change else ''))
        change['started_utc'] = utc_now()
        self.engine_change = change

    def start(self, pages, replace=False):
        """Compute <pages> (page dicts); replace: compute the unit anew instead of adding to it."""
        self.pages = pages
        self.topup = not replace and self.info() is not None
        shutil.rmtree(self.partial, ignore_errors=True)
        os.makedirs(self.partial)
        self.started_utc = utc_now()  # identifies the run in engine_changes
        self.stats = {}
        if self.topup:
            logger.info(f'{self.id}: adding {len(pages)} pages to the {len(self.recorded())} it holds')

    def page_done(self, name, seconds, **counts):
        """The processing of one page: the wall seconds of the engine's call and what its stage counts
        (its COLUMNS): peak GPU memory in MB, the pixels of the input image and of each ParseNet pass (layout),
        lines cropped (cropper), lines read, the total width of their crops and characters written (as the engine
        wrote them, before any NFC of the output) (OCR), lines decoded (the lines over the decoder's confidence
        threshold keep the OCR text), logit frames of those lines and characters written in them (decoder): the input
        before the output."""
        row = dict(page=name, seconds=seconds, **counts)
        if set(row) != set(self.mod.COLUMNS):
            raise ValueError(f'{self.id}: page columns {sorted(row)}, expected {self.mod.COLUMNS}')
        self.stats[name] = row

    def finish(self, info):
        """Add the chunk computed into <unit>.partial/ to the unit. engine.json holds the engine, unit.json (when it
        applies) adopted_from and engine_changes; the pages are the files
        (a cropper's: the rows of pages.tsv), their processing is pages.tsv."""
        new = [p['name'] for p in self.pages]
        order = {p['name']: i for i, p in enumerate(self.dataset.all_pages)}
        if not self.topup:
            if self.stats:
                write_page_stats(self.partial, self.stats, order, self.mod.COLUMNS)
            write_unit(self.partial, dict(unit=self.id, **info))
            shutil.rmtree(self.final, ignore_errors=True)
            os.rename(self.partial, self.final)
        else:
            old = self.info()
            getattr(self.mod, 'merge_unit', merge_unit)(self.partial, self.final)
            if self.stats:  # before the record: a page's row may stay if interrupted here, the next run replaces it
                write_page_stats(self.final, dict(read_page_stats(self.final), **self.stats), order,
                                 self.mod.COLUMNS)
            merged = dict(old, **info)
            change = getattr(self, 'engine_change', None)
            if change:  # --force-model: the pages computed with the new engine, one entry per run
                changes = old.get('engine_changes', [])
                if changes and changes[-1].get('started_utc') == change['started_utc']:
                    changes[-1]['pages'] = changes[-1]['pages'] + new
                else:
                    changes = changes + [dict(change, pages=new)]
                merged['engine_changes'] = changes
            write_unit(self.final, merged)  # the unit holds the new pages from here on
            shutil.rmtree(self.partial)
        held = len(self.recorded() & set(self.wanted))
        seconds = sum(r['seconds'] for r in self.stats.values())
        logger.info(f'{self.id}: {len(new)} pages saved ({seconds:.0f} s processing), holds {held} of its '
                    f'{len(self.wanted)} pages' + (' (done)' if held == len(self.wanted) else ''))


def merge_unit(partial, final):
    """Move the pages computed into <partial> into the unit in <final> (a page's files replace the ones there). Safe to
    repeat after an interruption."""
    for sub in sorted(os.listdir(partial)):
        src = os.path.join(partial, sub)
        if os.path.isdir(src):
            os.makedirs(os.path.join(final, sub), exist_ok=True)
            for f in os.listdir(src):
                os.replace(os.path.join(src, f), os.path.join(final, sub, f))
