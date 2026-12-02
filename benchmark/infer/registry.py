"""The registry: which engines a run runs on which benchmark and pages (Registry), and an engine's folder and the
config it runs with (Engine)."""
import configparser
import json
import os
import sys

import common
from common import STAGES, md5_file

INPUT = {'OCR': 'LINE_CROPPER', 'DECODER': 'OCR'}  # the stage whose results an engine of this stage runs on
RUN_SWITCH = {'LAYOUT_PARSER': 'RUN_LAYOUT_PARSER', 'LINE_CROPPER': 'RUN_LINE_CROPPER', 'OCR': 'RUN_OCR',
              'DECODER': 'RUN_DECODER'}
THRESHOLD = 'FILTER_CONFIDENT_LINES_THRESHOLD'


def registry_benchmark(path):
    """The benchmark a registry runs on: its BENCHMARK, the name of a folder of --benchmarks-dir."""
    try:
        import yaml
    except ImportError:
        sys.exit('reading the registry needs PyYAML (pip install pyyaml)')
    if not os.path.isfile(path):
        sys.exit(f'no registry {path}')
    with open(path, encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}
    name = data.get('BENCHMARK') if isinstance(data, dict) else None
    if not isinstance(name, str) or not name or os.sep in name or name.startswith('.'):
        sys.exit(f'{path}: BENCHMARK must name the benchmark it runs on (a folder of --benchmarks-dir), got {name!r}')
    return name


def names(value, where):
    """A registry value: one name, a list of names, or names with their page lists ({name: page list or None}, also
    as list items "- name: page list"). Returns {name: page list or None}; None is every page."""
    def page_list(v, name):
        if v is None or isinstance(v, str):
            return v
        sys.exit(f'registry: {where}: {name}: expected a page list file, got {v!r}')
    items = value if isinstance(value, list) else [value]
    out = {}
    for item in items:
        if isinstance(item, str):
            pairs = [(item, None)]
        elif isinstance(item, dict) and item and all(isinstance(k, str) for k in item):
            pairs = [(k, page_list(v, k)) for k, v in item.items()]
        else:
            sys.exit(f'registry: {where}: expected a name, a list of names or names with page lists, got {value!r}')
        for name, pages in pairs:
            if name in out:
                sys.exit(f'registry: {where}: {name} is named twice')
            out[name] = pages
    if not out:
        sys.exit(f'registry: {where}: no name given')
    return out


class Engine:
    def __init__(self, stage, name, folder, inputs, pages=None):
        self.stage, self.name, self.folder = stage, name, folder
        self.inputs = inputs  # {name: page list or None} of the INPUT stage (OCR: croppers; DECODER: OCR runs)
        self.pages = pages  # LAYOUT_PARSER, LINE_CROPPER: the page list it runs on (None: every page)

    def config(self):
        """The engine's config.ini as it is, with the RUN_* switches of [PAGE_PARSER] set to its stage and
        TORCHSCRIPT_FUSER = no: with TorchScript's fuser on, a model's output on the GPU depends on the pages processed
        before it in the process, so a page would not get the same output in a full run, a resumed run or a top-up
        (--keep-torchscript-fuser leaves the config without it, to add to records made before)."""
        config = configparser.ConfigParser()
        config.read(os.path.join(self.folder, 'config.ini'))
        if not config.has_section('PAGE_PARSER'):
            config.add_section('PAGE_PARSER')
        for stage, switch in RUN_SWITCH.items():
            config['PAGE_PARSER'][switch] = 'yes' if stage == self.stage else 'no'
        if not common.KEEP_TORCHSCRIPT_FUSER:
            config['PAGE_PARSER']['TORCHSCRIPT_FUSER'] = 'no'
        return config

    def files(self):
        """{file: md5} of the engine folder (config included)."""
        return {f: md5_file(os.path.join(self.folder, f)) for f in sorted(os.listdir(self.folder))
                if os.path.isfile(os.path.join(self.folder, f))}

    def ocr_json(self):
        with open(os.path.join(self.folder, self.config()['OCR']['OCR_JSON'])) as f:
            return json.load(f)


class Registry:
    """A registry (any .yaml file, given with --registry): BENCHMARK, the benchmark it runs on (a folder of --benchmarks-dir),
    and for every stage (LAYOUT_PARSER, LINE_CROPPER, OCR, DECODER) its engines, by name; an
    engine's folder is <STAGE>/<name>/ in the model storage. An engine is a list item, or a key with what it runs on:
        LINE_CROPPER: <names>    OCR engines: the croppers whose line crops it reads (required)
        OCR: <names>             DECODER engines: the OCR runs whose output it decodes (required); <ocr>, or
                                 <ocr>@<cropper> for an OCR engine listed with several croppers
    <names> is one name or a list. Any subset of the stages is valid.

    Page lists: a run is on every page of the benchmark, or on the pages of a page list given with its name: a layout
    engine or cropper as "<name>: <page list>", an OCR or decoder run as "<input>: <page list>" in its LINE_CROPPER or
    OCR. A page list is a file relative to the benchmark folder, one page name per line (blank lines and # comments
    ignored). A run's pages must be among the pages of the run it reads (OCR: its cropper's; DECODER: its OCR run's;
    an OCR run derived by a higher threshold: its base run's)."""

    def __init__(self, path, engines_root, dataset):
        self.path, self.engines_root, self.dataset = path, engines_root, dataset
        self.page_lists = {}
        try:
            import yaml
        except ImportError:
            sys.exit('reading the registry needs PyYAML (pip install pyyaml)')
        if not os.path.isfile(path):
            sys.exit(f'no registry {path}')
        with open(path, encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            sys.exit(f'{path}: expected the stages as keys')
        data.pop('BENCHMARK', None)  # read by registry_benchmark()
        unknown = set(data) - set(STAGES)
        if unknown:
            sys.exit(f'{path}: unknown stages {sorted(unknown)}; the stages are {", ".join(STAGES)} (and BENCHMARK)')
        self.engines = {stage: {} for stage in STAGES}
        for stage in STAGES:
            entries = data.get(stage)
            if entries is None:
                continue
            if stage not in INPUT:
                entries = names(entries, stage)  # {name: page list or None}
            elif isinstance(entries, (str, list)):
                entries = {e: None for e in names(entries, stage)}
            if not isinstance(entries, dict):
                sys.exit(f'{path}: {stage}: expected a list of engines or engines with what they run on')
            for name, settings in entries.items():
                self.engines[stage][name] = self._engine(stage, name, settings)
        self._base = None
        self._check()
        self._check_pages()

    def _engine(self, stage, name, settings):
        where = f'{stage}: {name}'
        if '@' in name:
            sys.exit(f'registry: {where}: "@" separates the parts of a run name; an engine name must not contain it')
        folder = os.path.join(self.engines_root, stage, name)
        if not os.path.isfile(os.path.join(folder, 'config.ini')):
            sys.exit(f'registry: {where}: no {os.path.join(folder, "config.ini")}')
        if stage not in INPUT:
            return Engine(stage, name, folder, {}, settings)  # settings: its page list or None
        settings = settings or {}
        if not isinstance(settings, dict) or set(settings) - {INPUT[stage]}:
            sys.exit(f'registry: {where}: a {stage} engine takes {INPUT[stage]} (what it runs on)')
        if INPUT[stage] not in settings:
            sys.exit(f'registry: {where}: {INPUT[stage]} (what it runs on) is required')
        return Engine(stage, name, folder, names(settings[INPUT[stage]], f'{where}: {INPUT[stage]}'))

    def page_list(self, name, where):
        """The pages of a page list file (relative to the benchmark folder)."""
        if name is None:
            return frozenset(p['name'] for p in self.dataset.all_pages)
        if name not in self.page_lists:
            path = os.path.join(self.dataset.folder, name)
            if not os.path.isfile(path):
                sys.exit(f'registry: {where}: no page list {path}')
            with open(path, encoding='utf-8') as f:
                pages = {line.split('#', 1)[0].strip() for line in f} - {''}
            if not pages:
                sys.exit(f'registry: {where}: page list {name} is empty')
            unknown = sorted(pages - {p['name'] for p in self.dataset.all_pages})
            if unknown:
                sys.exit(f'registry: {where}: page list {name}: {len(unknown)} pages are not in the benchmark: '
                         f'{", ".join(unknown[:5])}')
            self.page_lists[name] = frozenset(pages)
        return self.page_lists[name]

    def _check_pages(self):
        """The pages of every run, and that a run reads only pages its input run has."""
        self.unit_pages = {}  # unit id: (pages, page list name or None)
        for stage in ('LAYOUT_PARSER', 'LINE_CROPPER'):
            for e in self.engines[stage].values():
                uid = f'{stage}/{e.name}'
                self.unit_pages[uid] = (self.page_list(e.pages, uid), e.pages)
        for e in self.engines['OCR'].values():
            for cropper, pages in e.inputs.items():
                uid = f'OCR/{e.name}@{cropper}'
                self.unit_pages[uid] = (self.page_list(pages, uid), pages)
        for e, run in self.decoder_runs():
            uid = f'DECODER/{e.name}@{run}'
            self.unit_pages[uid] = (self.page_list(e.inputs[run], uid), e.inputs[run])

        def describe(uid):
            pages, name = self.unit_pages[uid]
            return 'every page' if name is None else f'the {len(pages)} pages of {name}'

        def subset(uid, input_uid, how):
            extra = self.unit_pages[uid][0] - self.unit_pages[input_uid][0]
            if extra:
                sys.exit(f'registry: {uid} runs on {describe(uid)}, {input_uid} ({how}) on {describe(input_uid)}: '
                         f'{len(extra)} pages it needs are not there ({", ".join(sorted(extra)[:5])}); give the '
                         f'input run these pages too, or the run fewer')
        for run in self.ocr_runs():
            subset(f'OCR/{run}', f"LINE_CROPPER/{run.split('@', 1)[1]}", 'its cropper')
            if self.base(run) != run:
                subset(f'OCR/{run}', f'OCR/{self.base(run)}', 'it is derived from it by a higher threshold')
        for e, run in self.decoder_runs():
            subset(f'DECODER/{e.name}@{run}', f'OCR/{run}', 'the OCR run it decodes')

    def pages(self, uid):
        """The pages the registry gives a unit."""
        return self.unit_pages[uid][0]

    def _check(self):
        for e in self.engines['OCR'].values():
            for cropper in e.inputs:
                if cropper not in self.engines['LINE_CROPPER']:
                    sys.exit(f'registry: OCR: {e.name}: LINE_CROPPER {cropper} is not in the registry')
                height = self.engines['LINE_CROPPER'][cropper].config()['LINE_CROPPER'].getint('LINE_HEIGHT')
                if height != e.ocr_json()['line_px_height']:
                    sys.exit(f'registry: OCR: {e.name} takes lines of {e.ocr_json()["line_px_height"]} px, '
                             f'LINE_CROPPER {cropper} gives {height} px')
        runs = {r: self.ocr_engine(r) for r in self.ocr_runs()}
        for e in self.engines['DECODER'].values():
            resolved = {}
            for ref, pages in e.inputs.items():
                if ref not in runs:
                    ocr = self.engines['OCR'].get(ref)
                    if ocr is None:
                        sys.exit(f'registry: DECODER: {e.name}: OCR {ref} is not in the registry')
                    if len(ocr.inputs) > 1:
                        sys.exit(f'registry: DECODER: {e.name}: OCR {ref} runs with several croppers; name one as '
                                 f'{ref}@<cropper>')
                    ref = f'{ref}@{next(iter(ocr.inputs))}'
                if ref in resolved:
                    sys.exit(f'registry: DECODER: {e.name}: OCR run {ref} is named twice')
                resolved[ref] = pages
            e.inputs = resolved
            for run in e.inputs:
                ocr = runs[run]
                if ocr.config()['OCR'].get('METHOD') == 'pytorch_ocr-transformer':
                    sys.exit(f'registry: DECODER: {e.name}: OCR {ocr.name} is a transformer; a decoder needs CTC '
                             f'logits')

    def ocr_runs(self):
        """<ocr>@<cropper> of every OCR engine and cropper it is listed with."""
        return [f'{e.name}@{c}' for e in self.engines['OCR'].values() for c in e.inputs]

    def ocr_engine(self, run):
        return self.engines['OCR'][run.split('@', 1)[0]]

    def decoder_runs(self):
        """(decoder, OCR run) of every decoder and OCR run it decodes."""
        return [(e, run) for e in self.engines['DECODER'].values() for run in e.inputs]

    def threshold(self, run):
        return self.ocr_engine(run).config()['PAGE_PARSER'].getfloat(THRESHOLD, fallback=0.0)

    def base(self, run):
        """The OCR run that gives this run's output: itself, or for runs that differ only in FILTER_CONFIDENT_LINES_-
        THRESHOLD (same cropper, same files, same config otherwise) the one with the lowest threshold; the output of
        a higher threshold is that run with more lines removed."""
        if self._base is None:
            groups = {}
            for r in self.ocr_runs():
                engine = self.ocr_engine(r)
                config = engine.config()
                config['PAGE_PARSER'].pop(THRESHOLD, None)
                sections = {k: dict(v) for k, v in config.items() if k != 'DEFAULT'}
                files = {f: h for f, h in engine.files().items() if f != 'config.ini'}
                key = json.dumps([r.split('@', 1)[1], sections, files], sort_keys=True)
                groups.setdefault(key, []).append(r)
            self._base = {}
            for members in groups.values():
                first = min(members, key=lambda r: (self.threshold(r), r))
                self._base.update({r: first for r in members})
        return self._base[run]

    def kept_output(self):
        """The OCR runs whose full page output is kept: the bases of the decoded runs."""
        return {self.base(run) for _, run in self.decoder_runs()}

    def kept_pages(self, base):
        """The pages of an OCR run whose full output is kept: the pages its decoders decode."""
        return frozenset().union(*(self.pages(f'DECODER/{e.name}@{run}') for e, run in self.decoder_runs()
                                   if self.base(run) == base))
