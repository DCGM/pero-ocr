#!/usr/bin/env python3
"""Run the engines a registry names on the pages of its benchmark and store what they produce, under the pero-ocr
commit.

    python benchmark/infer/infer.py --registry R.yaml --jobs 6   # everything of the registry not in the records yet
    python benchmark/infer/infer.py --registry R.yaml S.yaml     # several registries (one per benchmark) in one run
    python benchmark/infer/infer.py --registry R.yaml --list     # the units and which are done
    python benchmark/infer/infer.py --registry R.yaml --units OCR/          # only some units (rarely needed)
    python benchmark/infer/infer.py --registry R.yaml --prune-logits  # delete the OCR logits no decoder still needs
    python benchmark/infer/infer.py --registry R.yaml --out ~/bench/try1    # a free run: any code, environment, engines

A registry (a .yaml file anywhere, see Registry) names the benchmark it runs on (BENCHMARK, a folder of the
benchmarks folder) and the engines to run on it. Official runs (the default) record what a commit produces: the working tree
must be clean and the records go to <PERO_OCR_EVALUATION>/<commit>/<benchmark>/. A free run (--out) writes the same
structure into any folder without looking at the commit, for experiments (another Python environment, uncommitted
code, one's own engines or data); it records the commit, the uncommitted changes and the command in
<folder>/<benchmark>/run.json.

The records of a benchmark are self-contained: <commit>/<benchmark>/ holds the units, environment.json (the
environment they were made in; a benchmark's units are all made in one), benchmark.json (its pages and their
checksums), adopted.json (units adopted from another commit), report.md, logs/ (one log per unit, every attempt
appended between a start and an end line) and, from score.py, score/. Nothing is
stored at the level of the commit, so different benchmarks of one commit can be made by different people on different
machines and put together by copying their folders.

This script plans the units, runs them (in this process or one process per unit) and writes the records of the run;
what a stage runs and records is in its own module next to it: layout.py (LAYOUT_PARSER), cropper.py (LINE_CROPPER),
ocr.py (OCR), decoder.py (DECODER). text_outputs.py writes the exports of the OCR and decoder units, registry.py reads
the registry, common.py holds only what all use alike (every page on its own, the benchmark's pages, a unit's folder).

Inference is not a test: it only records what the code at this commit produces. benchmark/score/score.py turns the
records into the benchmark, and benchmark/consistency/consistency.py compares the records of two commits.

Inputs (environment variables or options):
    --registry                             the registries to run, one per benchmark
    PERO_OCR_BENCHMARKS, --benchmarks-dir  the benchmarks folder: one folder per benchmark, <benchmark>/images/
                                           <page>.<ext>, <benchmark>/page_xml/<page>.xml (the input layout; the
                                           croppers crop its lines), and the page lists the registries name; a page is
                                           named by its file name. The test lists are read by score.py.
    PERO_OCR_MODELS, --models-dir          the model storage: <STAGE>/<name>/ with a config.ini holding the stage's
                                           section and the files it refers to (STAGE: LAYOUT_PARSER, LINE_CROPPER,
                                           OCR, DECODER)
    PERO_OCR_EVALUATION, --evaluation-dir  the records of official runs: <PERO_OCR_EVALUATION>/<commit>/<benchmark>/
                                           (a free run: <--out>/<benchmark>/)

Guards: adding to existing records (resuming a run, adding units or pages) is refused when it would mix them, unless
the guard's flag forces it; every forced addition is noted in <benchmark>/forced.json (what differed, when, where):
    environment   the same machine (hostname) and environment (python, packages, CUDA, cuDNN, GPU, GPU driver) as
                  environment.json, and the same pages as benchmark.json                     --force-environment
    commit        official records: the folder is the commit (a clean checkout), so other code never adds to them;
                  a free run: the commit and uncommitted changes of its first run (run.json)  --force-commit
    model         a unit: the model files and config it was recorded with (engine.json)      --force-model
A run holds
<benchmark>/.lock while it adds to the records: a second run on the same records stops with who holds it (released
however a run ends; the file is deleted at its normal end).

The configs are used as they are; the code only sets the RUN_* switches of [PAGE_PARSER] to the engine's stage. Adding
an engine to a registry and running infer.py again computes only what is missing.

A run is on every page of the benchmark, or on the pages of a page list the registry gives it (see Registry). A unit
records the pages it holds; when the registry gives it pages it does not hold (a longer page list, or none: every
page), a run computes only those and adds them to the unit (with the engine it was recorded with). A run adds its
pages in chunks of --chunk-pages pages, so an interrupted run loses at most one chunk: running the same command
again computes the pages the units do not hold yet. A run reads only
pages its input holds: the registry is refused at the start when it gives a run pages its input run does not get.

Units (one folder each in <commit>/<benchmark>/, complete when it holds engine.json):
    LAYOUT_PARSER/<layout>          the layout engine on every page image: page_xml/<page>.xml
    LINE_CROPPER/<cropper>          the line cropper on the lines of the benchmark's PAGE XML: crops.png.lmdb, key
                                    "<page>/<line_id>", the crop as PNG (lossless); its pages: pages.tsv
    OCR/<ocr>@<cropper>             the OCR engine on the stored crops of the cropper, per page: lines/<page>.tsv
                                    (records.py: line id, confidence, text of every line it output) and its outputs,
                                    as pero-ocr exports them: page_xml/<page>.xml, logits/<page>.logits
                                    (PageLayout.save_logits_bytes) and alto/<page>.xml, the text as the engine wrote
                                    it (no OUTPUT_NFC).
                                    An OCR engine that differs from another only in a higher [PAGE_PARSER]
                                    FILTER_CONFIDENT_LINES_THRESHOLD (same files, same config otherwise, same cropper)
                                    is not run: its unit is the other's output without the lines of confidence <= the
                                    threshold (the full-precision confidences of lines/), as PageParser removes them,
                                    exported again.
    DECODER/<lm>@<ocr>@<cropper>    the decoder on the PAGE XML and logits of the OCR run (as a production worker
                                    stores them for the LM stage; where they are not stored, the OCR engine runs
                                    again and must give the recorded lines): lines/<page>.tsv, page_xml/<page>.xml,
                                    alto/<page>.xml.
    --page-xml, --logits, --alto    which outputs a run writes: all three by default, only those given otherwise.
    --full-output, --sparse-output N
                                    in which version: every line (<kind>/, the default) or one line in N (for large
                                    benchmarks; chosen by a hash of "<page>/<line_id>", the same lines in every unit),
                                    cut out of the page's export, in <kind>.1in<N>/ (no file for a page with no line in
                                    the subset; ALTO lines exported with their neighbours in the region, which decide a
                                    word hyphenated across lines). --sparse-output alone writes only the sparse
                                    version, with --full-output both. Without the full PAGE XML and logits, an OCR run
                                    keeps them for the pages its decoders and derived runs read. A run refuses to add
                                    to a unit that holds pages without an output it writes, or sparse outputs of
                                    another N.
    --prune-page-xml, --prune-logits, --prune-alto, --prune-full-output, --prune-sparse-output
                                    delete outputs and run nothing, mirroring the output flags: the kinds given (all
                                    without any), the full version unless only --prune-sparse-output is given, both
                                    with both; an OCR run's full PAGE XML and logits once its decoders and derived runs
                                    are done.

A unit holds the pages whose files it has (a cropper: the pages of its pages.tsv); a page is written completely or not at
all, so an interrupted run loses at most the chunk it was computing (--chunk-pages), and deleting a page's files makes
the next run compute it again. engine.json holds the engine (unit, engine, files, config); unit.json exists only for
an adopted unit (adopted_from) or one extended with --force-model (engine_changes); pages.tsv the processing of every
page in the columns of its stage (page, seconds: wall time of the engine's call, gpu_peak_mb; layout: image_px,
pass1_px, pass2_px (the ParseNet's input in each pass; empty: no such pass); cropper: lines cropped; OCR: lines read, width_px of the crops, chars written; decoder: lines decoded (the lines over its
confidence threshold keep the OCR text), frames of those lines, chars written; with --jobs over 1 units share a GPU,
so the times include waiting for each other). Pages are added only
with the engine the unit was recorded with; --force-model adds them anyway and records which pages got the new engine
(unit.json "engine_changes"). Every line of a page is inferred. Every page is processed as if it were the first: the
state pero-ocr's engines keep from page to page (PageState) is reset before it, so a page's records do not depend on the
pages before it (their order, a page list, a resumed run). Every page is processed with numpy's and Python's random generators seeded
from its name, so a rerun gives the same result (the layout engine breaks ties with np.random and orders the lines of a
region with random.uniform, issue #100).

Adopting units (--adopt-from <commit or folder> --adopt <unit id prefixes>): a run whose code changes only some stages
copies the complete units of the other stages from the records of another commit instead of computing them again, e.g.
a change of the layout engine adopts LINE_CROPPER/ OCR/ DECODER/ and computes only LAYOUT_PARSER/. The source must have
been inferred on the same machine, in the same environment and on the same pages (all checked, per benchmark; or
--force-environment); that the code change
does not touch the adopted stages is the caller's claim. <commit>/<benchmark>/adopted.json records the source, the
files the code changed between the two commits and the adopted units; each adopted unit.json gets "adopted_from";
report.md says so.
"""
import argparse
import fcntl
import functools
import hashlib
import json
import logging
import os
import platform
import re
import shlex
import socket
import shutil
import subprocess
import sys
import threading
import zipfile

from pero_ocr.utils.device import DeviceChoice, DeviceSpec, claim_gpus, cuda_visible_value, devices_option

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(1, os.path.dirname(HERE))  # benchmark/: records.py

import common  # noqa: E402
import cropper  # noqa: E402
import decoder  # noqa: E402
import layout  # noqa: E402
import ocr  # noqa: E402
import records  # noqa: E402
import text_outputs  # noqa: E402
from common import (STAGES, Dataset, Unit, read_page_stats, read_unit, recorded_pages, utc_now,  # noqa: E402
                    write_unit)
from registry import Registry, registry_benchmark  # noqa: E402

logger = logging.getLogger('infer')

REPO = os.path.dirname(os.path.dirname(HERE))
MODULES = {m.STAGE: m for m in (layout, cropper, ocr, decoder)}  # the module of each stage
RUN = {}  # where this process runs (host, commit): noted with a forced addition (forced.json)
BIG_MODEL_PARAMETERS = 150e6  # an OCR model with more parameters is big (--big-jobs): the large transformers;
#                               the smaller transformers and the CTC models are well below it


# ----------------------------------------------------------------------------------------------------------------------
# Commit and environment


def git(*args):
    return subprocess.run(['git', '-C', REPO] + list(args), check=True, capture_output=True, text=True).stdout.strip()


def official_commit():
    """The commit of an official run; the working tree must be clean."""
    commit = git('rev-parse', 'HEAD')
    dirty = git('status', '--porcelain', '--untracked-files=no')
    if dirty:
        sys.exit('The working tree has uncommitted changes; the records would not belong to the commit. Commit them, '
                 'or make a free run into a folder of your own (--out).\n' + dirty)
    return commit


def current_commit():
    """The commit of the checkout, '+' when it has uncommitted changes (None outside a git checkout)."""
    try:
        return git('rev-parse', 'HEAD') + ('+' if git('status', '--porcelain', '--untracked-files=no') else '')
    except (subprocess.CalledProcessError, OSError):
        return None


LOCKS = []  # (path, file) of the lock files held by this process (closing one releases its lock)


def lock_records(out):
    """Hold <benchmark records>/.lock for the rest of this process: two runs adding to the same records at once
    would write the same units. A second run stops with who holds it. The lock is the operating system's lock on the
    open file, released when the process ends in any way (a crash or kill leaves no stale lock); the file is deleted
    when the run ends normally (release_locks), a file left by a crash only says who ran last. After taking the lock,
    the file locked must still be the file at the path (another run may have deleted it meanwhile); otherwise take it
    again."""
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, '.lock')
    while True:
        f = open(path, 'a+')
        try:
            fcntl.lockf(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.seek(0)
            holder = f.read().strip() or 'unknown'
            f.close()
            sys.exit(f'{out}: another run is adding to these records ({holder}); wait for it or stop it')
        try:
            same = os.stat(path).st_ino == os.fstat(f.fileno()).st_ino
        except FileNotFoundError:
            same = False
        if same:
            break
        f.close()  # locked a file that was deleted meanwhile: take the lock of the current one
    f.seek(0)
    f.truncate()
    f.write(f'pid {os.getpid()} on {socket.gethostname()} since {utc_now()}: {shlex.join(sys.argv)}\n')
    f.flush()
    LOCKS.append((path, f))


def release_locks():
    """Delete the lock files and release the locks (at the normal end of a run)."""
    while LOCKS:
        path, f = LOCKS.pop()
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        f.close()


def record_free_run(out, force):
    """Append to <benchmark records>/run.json what a free run ran with: the commit, uncommitted changes, the command.
    Adding to a free run's records needs the code of its first run (the commit and the uncommitted changes), unless
    --force-commit (noted in forced.json)."""
    run = dict(started_utc=utc_now(), argv=sys.argv, python=sys.executable, cwd=os.getcwd(), host=RUN.get('hostname'))
    try:
        run['commit'] = git('rev-parse', 'HEAD')
        run['dirty'] = git('status', '--porcelain', '--untracked-files=no').splitlines()
        run['diff'] = git('diff', 'HEAD')
    except (subprocess.CalledProcessError, OSError):
        run['commit'] = None  # pero-ocr not in a git checkout
    path = os.path.join(out, 'run.json')
    runs = []
    if os.path.exists(path):
        with open(path) as f:
            runs = json.load(f)
    if runs:
        first = runs[0]
        def show(diff):  # uncommitted changes: their fingerprint and size, not the text
            return 'none' if not diff else f'md5 {hashlib.md5(diff.encode()).hexdigest()[:12]} ({diff.count(chr(10)) + 1} lines)'
        details = ([f"commit: {first.get('commit')} -> {run.get('commit')}"] if first.get('commit') != run.get('commit')
                   else []) + ([f"uncommitted changes: {show(first.get('diff'))} -> {show(run.get('diff'))}"]
                               if first.get('diff') != run.get('diff') else [])
        if details and not force:
            sys.exit(f'{out} was inferred with other code; adding to it would mix them (--force-commit to do it '
                     f'anyway):\n' + '\n'.join('  ' + d for d in details))
        if details:
            logger.warning(f'{out}: adding with other code (--force-commit): ' + '; '.join(details))
            note_forced(out, 'with other code', '--force-commit', details)
    with open(path, 'w') as f:
        json.dump(runs + [run], f, indent=1, ensure_ascii=False)


def environment():
    import importlib.metadata as metadata
    import torch
    env = {
        'hostname': socket.gethostname(),
        'gpu_driver': gpu_driver(),
        'python': platform.python_version(),
        'platform': platform.platform(),
        'packages': {d.metadata['Name'].lower(): d.version for d in metadata.distributions() if d.metadata['Name']},
        'torch_cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'gpu': gpu_name(),
        'cpu': cpu_name(),
    }
    env['packages'].pop('pero-ocr', None)  # the commit identifies pero-ocr
    return env


DEFAULT_DEVICE = DeviceSpec(DeviceChoice.CUDA)  # --device: the first GPU this process sees


def device_list(text):
    """--device: GPUs (cuda, cuda:N, a list), or cpu alone (a free run on the CPU, cpu_run)."""
    specs = devices_option(text)
    if [d.choice for d in specs] == [DeviceChoice.CPU]:
        return specs
    if any(d.choice is not DeviceChoice.CUDA for d in specs):
        raise argparse.ArgumentTypeError(f'GPUs (cuda or cuda:N) or cpu alone, not {text!r}')
    return specs


def gpu_list(text):
    """--decoder-device: GPUs only."""
    specs = devices_option(text)
    if any(d.choice is not DeviceChoice.CUDA for d in specs):
        raise argparse.ArgumentTypeError(f'the decoder units run on GPUs: cuda or cuda:N, not {text!r}')
    return specs


def cpu_run(args):
    """--device cpu: every unit on the CPU, which loads each model's CPU version (pero_ocr/utils/paths.py)."""
    return bool(args.device) and args.device[0].choice is DeviceChoice.CPU


THREAD_VARIABLES = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')  # read when torch and numpy load


def limit_cpu_threads(n):
    """--cpu-threads N: torch, numpy's math library and opencv use N threads, as on a machine with N cores. Their
    libraries read the thread variables when they load, which infer.py's imports have done already, so the first call
    sets the variables and restarts the script; then torch's and opencv's thread counts are set as well."""
    if any(os.environ.get(v) != str(n) for v in THREAD_VARIABLES):
        os.environ.update({v: str(n) for v in THREAD_VARIABLES})
        os.execv(sys.executable, [sys.executable] + sys.argv)
    import cv2
    import torch
    torch.set_num_threads(n)
    cv2.setNumThreads(n)
    logger.info(f'--cpu-threads {n}: torch on {torch.get_num_threads()} threads, opencv on {cv2.getNumThreads()}, '
                + ', '.join(f'{v}={os.environ[v]}' for v in THREAD_VARIABLES))


def cpu_name():
    """The CPU of this machine (its model name and logical cores) and the threads torch uses on it: they decide the
    speed of the CPU's work, the whole run's in a CPU run (--device cpu), the crops' in every run."""
    import torch
    name = platform.processor() or platform.machine()
    try:
        with open('/proc/cpuinfo') as f:
            name = next((line.split(':', 1)[1].strip() for line in f if line.startswith('model name')), name)
    except OSError:
        pass
    return f'{name}, {os.cpu_count()} logical cores, torch on {torch.get_num_threads()} threads'


def unit_gpus(args):
    """The CUDA_VISIBLE_DEVICES values of the unit processes, of the layout and OCR units and of the decoder units:
    the GPUs of --device (numbered among the GPUs this process sees, pero_ocr/utils/device.py) or the N GPUs --claim-gpus N
    claims with safe-gpu, held until the run ends."""
    try:
        devices = claim_gpus(args.claim_gpus) if args.claim_gpus else (args.device or [DEFAULT_DEVICE])
        gpus = [cuda_visible_value(d) for d in devices]
        decoder_gpus = gpus if args.decoder_device is None else [cuda_visible_value(d) for d in args.decoder_device]
    except (RuntimeError, ValueError) as e:
        sys.exit(str(e))
    return gpus, decoder_gpus


@functools.lru_cache(maxsize=1)
def gpu_name():
    """The name of the first GPU this process sees (CUDA_VISIBLE_DEVICES; None without one), read by torch in a child
    process: in this one it would initialize CUDA in the run's main process, on the machine's first GPU when the units
    run on others."""
    code = 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")'
    out = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True).stdout.strip()
    return out or None


def gpu_driver():
    """The NVIDIA driver version (None without nvidia-smi)."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], check=True,
                             capture_output=True, text=True, timeout=30).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return None
    return out[0] if out else None


# The environment of a benchmark's records: the machine (hostname) and the software and GPU of its runs. Adding to the
# records needs the same, unless --force-environment. hostname and gpu_driver are compared only with records that have
# them (records made before they were recorded do not).
ENV_KEYS = ('hostname', 'gpu_driver', 'python', 'packages', 'torch_cuda', 'cudnn', 'gpu', 'cpu')
ENV_KEYS_ADDED_LATER = ('hostname', 'gpu_driver', 'cpu')


def record_differences(old, record, keys):
    differ = [k for k in keys if old.get(k) != record.get(k)
              and not (k in ENV_KEYS_ADDED_LATER and k not in old)]
    details = []
    for k in differ:
        a, b = old.get(k), record.get(k)
        if isinstance(a, dict) and isinstance(b, dict):
            details += [f'{k}: {p}: {a.get(p)} -> {b.get(p)}' for p in sorted(set(a) | set(b)) if a.get(p) != b.get(p)]
        else:
            details.append(f'{k}: {a} -> {b}')
    return details


def note_forced(out, what, flag, details):
    """<benchmark records>/forced.json: every guard a run broke through with its --force flag, and what differed."""
    path = os.path.join(out, 'forced.json')
    entries = []
    if os.path.exists(path):
        with open(path) as f:
            entries = json.load(f)
    entries.append(dict(utc=utc_now(), what=what, flag=flag, host=RUN.get('hostname'), commit=RUN.get('commit'),
                        argv=sys.argv, differences=details))
    with open(path, 'w') as f:
        json.dump(entries, f, indent=1, ensure_ascii=False)


def check_record(path, record, keys, what, flag, force):
    """Write the record, or require that an existing one has the same keys; with the force flag, add anyway and note
    it in forced.json (the record keeps its first values)."""
    if not os.path.exists(path):
        with open(path, 'w') as f:
            json.dump(record, f, indent=1, sort_keys=True)
        return
    with open(path) as f:
        old = json.load(f)
    details = record_differences(old, record, keys)
    if not details:
        return
    if not force:
        sys.exit(f'{os.path.dirname(path)} was inferred {what}; adding to it would mix them ({flag} to do it anyway):\n'
                 + '\n'.join('  ' + d for d in details[:20]))
    logger.warning(f'{os.path.dirname(path)}: adding {what} ({flag}): ' + '; '.join(details[:5]))
    note_forced(os.path.dirname(path), what, flag, details)


# ----------------------------------------------------------------------------------------------------------------------
# Planning


STORAGE_BYTES = {'FloatStorage': 4, 'BFloat16Storage': 2, 'HalfStorage': 2, 'DoubleStorage': 8}


def model_parameters(folder):
    """The number of parameters of the torch models (zip archives) in an engine folder, from the sizes of their
    tensors and their storage type, without loading them."""
    n = 0
    for f in sorted(os.listdir(folder)):
        path = os.path.join(folder, f)
        if not os.path.isfile(path) or not zipfile.is_zipfile(path):
            continue
        with zipfile.ZipFile(path) as z:
            pickles = [i for i in z.namelist() if i.endswith('/data.pkl') and i.count('/') == 1]
            if not pickles:
                continue
            types = set(re.findall(rb'(\w+Storage)', z.read(pickles[0]))) - {b'LongStorage'}
            nbytes = sum(i.file_size for i in z.infolist() if '/data/' in i.filename)
        width = max((STORAGE_BYTES.get(t.decode(), 4) for t in types), default=4)
        n += nbytes // width
    return n


def unit_engine(registry, unit):
    """The engine whose files a unit records: the stage's engine, for OCR the run's engine, for a decoder the LM."""
    if unit.stage == 'OCR':
        return registry.ocr_engine(unit.name)
    return registry.engines[unit.stage][unit.name.split('@', 1)[0]]


def plan(registry, out, dataset):
    """All units, in run order, each with the pages the registry gives it (of the pages processed)."""
    processed = {p['name'] for p in dataset.pages}
    ids = [('LAYOUT_PARSER', n) for n in registry.engines['LAYOUT_PARSER']]
    ids += [('LINE_CROPPER', n) for n in registry.engines['LINE_CROPPER']]
    ids += [('OCR', r) for r in registry.ocr_runs()]
    ids += [('DECODER', f'{e.name}@{run}') for e, run in registry.decoder_runs()]
    return [Unit(MODULES[stage], name, out, dataset, registry.pages(f'{stage}/{name}') & processed)
            for stage, name in ids]


def needs(unit, registry):
    """The unit ids a unit waits for."""
    if unit.stage == 'OCR':
        base = registry.base(unit.name)
        return [f'OCR/{base}'] if base != unit.name else [f"LINE_CROPPER/{unit.name.split('@', 1)[1]}"]
    if unit.stage == 'DECODER':
        return [f"OCR/{unit.name.split('@', 1)[1]}"]
    return []


# ----------------------------------------------------------------------------------------------------------------------
# Report


def processed_total(column, stats):
    """A column of pages.tsv summed over the pages for the report; pixels in Mpx, with the pages that have them."""
    values = [int(r[column]) for r in stats if r.get(column)]
    if column in ('image_px', 'pass1_px', 'pass2_px'):  # areas (width_px of OCR is a width)
        return f"{sum(values) / 1e6:.1f} Mpx {column[:-3].replace('_', ' ')} ({len(values)} pages)"
    return f"{sum(values)} {column.replace('_', ' ')}"


def write_report(out, commit):
    """<benchmark records>/report.md: the units of the benchmark."""
    rows = []
    for stage in STAGES:
        folder = os.path.join(out, stage)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if name.endswith('.partial'):
                continue
            info = read_unit(os.path.join(folder, name))
            if info is not None:
                pages = sorted(recorded_pages(os.path.join(folder, name), MODULES[stage].held))
                stats = list(read_page_stats(os.path.join(folder, name)).values())
                seconds = sum(float(r['seconds']) for r in stats if r.get('seconds')) if stats else ''
                gpu = max((int(r['gpu_peak_mb']) for r in stats if r.get('gpu_peak_mb')), default='')
                counted = [c for c in MODULES[stage].COLUMNS if c not in ('page', 'seconds', 'gpu_peak_mb')]
                processed = ', '.join(processed_total(c, stats) for c in counted if any(r.get(c) for r in stats))
                if info.get('adopted_from'):
                    name += f" (adopted from {info['adopted_from'][:7]})"
                rows.append((stage, name, len(pages) if isinstance(pages, list) else pages, seconds, gpu, processed))
    with open(os.path.join(out, 'environment.json')) as f:
        env = json.load(f)
    lines = [f'# Inference {commit}: {os.path.basename(os.path.normpath(out))}', '',
             'Processing per unit from its pages.tsv (lines a decoder decoded; empty: not recorded, e.g. derived or '
             'adopted from older records).', '',
             f"Python {env['python']}, torch {env['packages'].get('torch')} (CUDA {env['torch_cuda']}), "
             f"numpy {env['packages'].get('numpy')}, opencv {env['packages'].get('opencv-python')}, "
             + (f"GPU {env['gpu']}" if env['gpu'] else 'no GPU (a run on the CPU)')
             + (f", CPU {env['cpu']}." if env.get('cpu') else '.'),
             '', '| stage | unit | pages | seconds | peak GPU MB | processed |', '|---|---|---|---|---|---|']
    lines += [f"| {k} | {n} | {p} | {f'{s:.0f}' if s != '' else ''} | {g} | {pr} |" for k, n, p, s, g, pr in rows]
    if any('(adopted from' in r[1] for r in rows):
        lines += ['', 'Adopted units were computed by the commit they name and copied here, not run by this commit '
                      '(adopted.json: the source and the files the code changed in between).']
    with open(os.path.join(out, 'report.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


# ----------------------------------------------------------------------------------------------------------------------
# Adopting units of another commit


def refuse_packed(root, what):
    """A run adds pages to the records' folders: refuse records packed for keeping (records.py --pack)."""
    packed = [u for u in records.unit_folders(root) if records.packed(u)] if os.path.isdir(root) else []
    if packed:
        sys.exit(f'{what} {root} is packed ({len(packed)} units, e.g. {packed[0]}); unpack it first: '
                 f'python benchmark/records.py --unpack {root}')


def adopt_source(value, results):
    """The records to adopt from: a free run's folder (holding <benchmark>/ folders), or a commit with records in
    --evaluation-dir. Returns (folder, commit or None); the commit of a free run is the one its run.json names, per
    benchmark (adopt_units)."""
    if os.path.isdir(value):
        return value, None
    try:
        commit = git('rev-parse', '--verify', value + '^{commit}')
    except subprocess.CalledProcessError:
        sys.exit(f'--adopt-from {value}: neither a folder of records nor a commit')
    source = os.path.join(results or '', commit)
    if not os.path.isdir(source):
        sys.exit(f'--adopt-from {value}: no records of {commit} in {results}')
    return source, commit


def adopt_units(source, source_commit, work, prefixes, force):
    """Copy the complete units matching <prefixes> from <source>/<benchmark>/ into the records being made, where they
    are not there yet. The source must have been inferred in this benchmark's environment and on the same pages.
    Copies, not links: a later top-up of an adopted unit must not change the source."""
    for dataset, registry, out, _, all_units in work:
        src = os.path.join(source, dataset.name)
        if not os.path.isdir(src):
            logger.info(f'{dataset.name}: no records in {source}; nothing adopted')
            continue
        with open(os.path.join(src, 'environment.json')) as f:
            source_env = json.load(f)
        with open(os.path.join(out, 'environment.json')) as f:
            env = json.load(f)
        details = record_differences(source_env, env, ENV_KEYS)
        if details and not force:
            sys.exit(f'--adopt-from {src}: inferred on another machine or in another environment; its units would not '
                     f'be what this one produces (--force-environment to adopt them anyway):\n'
                     + '\n'.join('  ' + d for d in details[:20]))
        if details:
            note_forced(out, f'units adopted from {src}, made on another machine or in another environment',
                        '--force-environment', details)
        record = dict(pages=len(dataset.all_pages), files=dataset.fingerprint())
        with open(os.path.join(src, 'benchmark.json')) as f:
            source_record = json.load(f)
        if any(source_record.get(k) != v for k, v in record.items()):
            sys.exit(f'--adopt-from {src}: {dataset.name} was inferred from other pages')
        commit = source_commit
        if commit is None and os.path.exists(os.path.join(src, 'run.json')):
            with open(os.path.join(src, 'run.json')) as f:
                commit = json.load(f)[-1].get('commit')
        adopted = []
        for unit in all_units.values():
            if not any(unit.id.startswith(prefix) for prefix in prefixes) or unit.info() is not None:
                continue
            folder = os.path.join(src, unit.stage, unit.name)
            if read_unit(folder) is None:
                logger.info(f'{dataset.name}: {unit.id} is not in {source}; it will be computed')
                continue
            tmp = unit.final + '.adopting'
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(folder, tmp)
            info = read_unit(tmp)
            info['adopted_from'] = commit or src
            write_unit(tmp, info)
            os.rename(tmp, unit.final)
            adopted.append(unit.id)
            logger.info(f'{dataset.name}: adopted {unit.id}')
        if not adopted:
            continue
        entry = dict(adopted_utc=utc_now(), source=src, source_commit=commit, units=adopted)
        if commit:
            try:
                entry['changed_files'] = git('diff', '--name-only', commit, 'HEAD').splitlines()
            except subprocess.CalledProcessError:
                pass
        path = os.path.join(out, 'adopted.json')
        entries = []
        if os.path.exists(path):
            with open(path) as f:
                entries = json.load(f)
        with open(path, 'w') as f:
            json.dump(entries + [entry], f, indent=1, ensure_ascii=False)


# ----------------------------------------------------------------------------------------------------------------------
# Running


def mem_available_gb():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 2 ** 20
    return float('inf')


def run_unit(unit, registry, dataset, out):
    """Run a layout, OCR or decoder unit in this process. The croppers run together (cropper.run_crops)."""
    unit.mod.run(unit, registry, dataset, out)


def order(todo, registry):
    """The units that run in processes of their own: layout and OCR first, decoders last (their results come after
    every OCR result); within that, most expensive first, a unit counting with the units that wait for it."""
    own = {}
    for u in todo:
        n = len(u.missing_pages())
        if u.stage == 'LAYOUT_PARSER':
            own[u.id] = 0.5 * n
        elif u.stage == 'OCR':
            transformer = registry.ocr_engine(u.name).config()['OCR'].get('METHOD') == 'pytorch_ocr-transformer'
            own[u.id] = 0.01 * n if registry.base(u.name) != u.name else (1.6 if transformer else 0.6) * n
        elif u.stage == 'DECODER':
            own[u.id] = 5.0 * n
    waiting = {}
    for u in todo:
        for dep in needs(u, registry):
            waiting.setdefault(dep, []).append(u.id)

    def cost(uid):
        return own.get(uid, 0) + max((cost(w) for w in waiting.get(uid, [])), default=0)
    return sorted((u for u in todo if u.stage != 'LINE_CROPPER'), key=lambda u: (u.stage == 'DECODER', -cost(u.id)))


def stop_crops(crop_thread, stop):
    """After a failure of this thread: let the line crops finish their chunk and stop. Left running, the crop thread
    keeps the process alive at exit, and the pool's new workers, started once __main__ is torn down, cannot load
    cropper._crop_page: the run would hang instead of failing."""
    stop.set()
    if crop_thread:
        crop_thread.join()


def run_inline(todo, registry, dataset, out, crop_workers):
    """Every unit in this process, one at a time; the crops alongside the layouts on a GPU, before them on the CPU (a
    CPU run, --device cpu), where they would share the cores with the layouts and distort their times."""
    crops = [u for u in todo if u.stage == 'LINE_CROPPER']
    crop_thread, stop = None, threading.Event()
    if crops and common.DEVICE == 'cpu':
        cropper.run_crops(crops, registry, dataset, crop_workers, stop)
        crops = []
    if crops:
        crop_thread = threading.Thread(target=cropper.run_crops, args=(crops, registry, dataset, crop_workers, stop))
        crop_thread.start()
    try:
        for unit in (u for u in todo if u.stage == 'LAYOUT_PARSER'):
            run_unit(unit, registry, dataset, out)
    except BaseException:
        stop_crops(crop_thread, stop)
        raise
    if crop_thread:
        crop_thread.join()
    ocr_units = [u for u in todo if u.stage == 'OCR']
    for unit in sorted(ocr_units, key=lambda u: registry.base(u.name) != u.name):
        run_unit(unit, registry, dataset, out)
    for unit in (u for u in todo if u.stage == 'DECODER'):
        run_unit(unit, registry, dataset, out)


def run_parallel(todo, registry, dataset, out, args, folder_name, units):
    """Run each layout, OCR and decoder unit in its own process once its dependencies are ready.

    CPU workers share one job budget. GPU jobs are counted per device, with a separate decoder budget.
    """
    crops = [u for u in todo if u.stage == 'LINE_CROPPER']
    lock, failed, finished = threading.Lock(), [], set()
    processes = set()
    on_cpu = cpu_run(args)
    gpus, decoder_gpus = ([''], ['']) if on_cpu else args.unit_gpus
    running = {g: 0 for g in gpus}  # layout and OCR units on each device
    running_big = {g: 0 for g in gpus}
    running_decoders = {g: 0 for g in decoder_gpus}

    def big(unit):
        """An OCR unit whose model has more than BIG_MODEL_PARAMETERS parameters: the heaviest GPU load. A derived
        run computes nothing."""
        if on_cpu or unit.stage != 'OCR' or registry.base(unit.name) != unit.name:
            return False
        return model_parameters(registry.ocr_engine(unit.name).folder) > BIG_MODEL_PARAMETERS

    stop = threading.Event()

    def crop_job():
        try:
            cropper.run_crops(crops, registry, dataset, args.crop_workers, stop)
        except Exception:
            logger.exception('line crops failed')
            with lock:
                failed.extend(u.id for u in crops)
        with lock:
            finished.update(u.id for u in crops)

    crop_thread = None
    if crops:
        if on_cpu:
            crop_job()
        else:
            crop_thread = threading.Thread(target=crop_job)
            crop_thread.start()
    pending = order(todo, registry)
    todo_ids = {u.id for u in todo}
    os.makedirs(os.path.join(out, 'logs'), exist_ok=True)
    base = [sys.executable, os.path.abspath(__file__), '--exact', '--benchmarks-dir', args.benchmarks_dir, '--models-dir', args.models_dir,
            '--registry', registry.path, '--crop-workers', '0', '--decoder-jobs', '1',
            '--device', 'cpu' if on_cpu else 'cuda'] + \
           (['--out', args.out] if args.out else ['--evaluation-dir', args.evaluation_dir]) + \
           (['--pages', str(args.pages)] if args.pages else []) + \
           (['--force-environment'] if args.force_environment else []) + \
           (['--force-commit'] if args.force_commit else []) + \
           (['--force-model'] if args.force_model else []) + ['--chunk-pages', str(args.chunk_pages)] + \
           (['--sparse-output', str(text_outputs.SPARSE)] if text_outputs.SPARSE else []) + \
           (['--full-output'] if text_outputs.FULL and text_outputs.SPARSE else []) + \
           ([f"--{k.replace('_', '-')}" for k in sorted(text_outputs.KINDS)] if text_outputs.KINDS != set(text_outputs.OUTPUT_KINDS)
            else []) + \
           (['--keep-torchscript-fuser'] if args.keep_torchscript_fuser else [])
    if on_cpu and args.cpu_threads is not None:
        base += ['--cpu-threads', str(args.cpu_threads)]

    def done(uid):
        """The unit holds the pages the registry gives it."""
        return units[uid].done()

    def device_for(unit):
        """Return the worker's CUDA_VISIBLE_DEVICES value, or False when no slot is free."""
        if unit.stage == 'DECODER':
            if sum(running_decoders.values()) >= args.decoder_jobs:
                return False
            return min(decoder_gpus, key=lambda g: running_decoders[g])
        free = [g for g in gpus if running[g] < args.jobs and not (big(unit) and running_big[g] >= args.big_jobs)]
        return min(free, key=lambda g: running[g]) if free else False

    def next_unit():
        """The first pending unit that can start and its device, 'wait', or None when nothing is left."""
        for i, unit in enumerate(pending):
            gpu = device_for(unit)
            if gpu is False:
                continue
            deps = needs(unit, registry)
            if all(done(d) for d in deps):
                return pending.pop(i), gpu
            lost = [d for d in deps if not done(d) and (d in failed or d not in todo_ids or d in finished)]
            if lost:
                pending.pop(i)
                failed.append(unit.id)
                finished.add(unit.id)
                logger.error(f'{dataset.name}: {unit.id} not run: {", ".join(lost)} failed')
                return 'wait'
        return 'wait' if pending else None

    def worker():
        while not stop.is_set():
            with lock:
                if stop.is_set():
                    return
                unit = next_unit()
                if unit is None:
                    return
                if unit != 'wait':
                    unit, gpu = unit
                    while mem_available_gb() < args.min_free_gb:
                        if stop.wait(30):
                            return
                    name = unit.id.replace('/', '__')
                    device = 'CPU' if on_cpu else f'GPU {gpu}'
                    logger.info(f'start {dataset.name}: {unit.id} on {device}')
                    # one log per unit, every attempt appended (a resumed unit keeps the log of the attempt that
                    # crashed or was stopped), each between a header and a footer line
                    cmd = base + ['--units', unit.id]
                    log = open(os.path.join(out, 'logs', name + '.log'), 'a')
                    log.write(f'===== {utc_now()} start: holds {len(unit.recorded() & unit.wanted)} of its '
                              f'{len(unit.wanted)} pages; {device}; {shlex.join(cmd)}\n')
                    log.flush()
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
                    try:
                        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                                env=env, preexec_fn=lambda: os.nice(10))
                    except (OSError, subprocess.SubprocessError) as error:
                        log.write(f'===== {utc_now()} could not start: {error}\n')
                        log.close()
                        failed.append(unit.id)
                        finished.add(unit.id)
                        logger.error(f'{dataset.name}: {unit.id} could not start: {error}')
                        continue
                    processes.add(proc)
                    if unit.stage == 'DECODER':
                        running_decoders[gpu] += 1
                    else:
                        running[gpu] += 1
                        running_big[gpu] += big(unit)
                    stop.wait(args.stagger)  # let it load its models before the memory check of the next one
            if unit == 'wait':
                stop.wait(10)
                continue
            code = proc.wait()
            log.write(f'===== {utc_now()} end: exit code {code}\n')
            log.close()
            with lock:
                processes.remove(proc)
                if unit.stage == 'DECODER':
                    running_decoders[gpu] -= 1
                else:
                    running[gpu] -= 1
                    running_big[gpu] -= big(unit)
                finished.add(unit.id)
                if code != 0:
                    failed.append(unit.id)
                    logger.error(f'{dataset.name}: {unit.id} failed, see {dataset.name}/logs/{name}.log')
                write_report(out, folder_name)

    jobs = args.jobs if on_cpu else args.jobs * len(gpus) + args.decoder_jobs
    threads = [threading.Thread(target=worker) for _ in range(jobs)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    except BaseException:
        stop.set()
        with lock:
            active = list(processes)
        for proc in active:
            proc.terminate()
        stop_crops(crop_thread, stop)
        for proc in active:
            proc.wait()
        for t in threads:
            if t.ident is not None:
                t.join()
        raise
    if crop_thread:
        crop_thread.join()
    return [f'{dataset.name}: {u}' for u in failed]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--registry', nargs='+', metavar='REGISTRY',
                   help='the registries to run (.yaml files; each names its benchmark, BENCHMARK)')
    p.add_argument('--benchmarks-dir', default=os.environ.get('PERO_OCR_BENCHMARKS'), help='the benchmarks: one folder each')
    p.add_argument('--models-dir', default=os.environ.get('PERO_OCR_MODELS'))
    p.add_argument('--evaluation-dir', default=os.environ.get('PERO_OCR_EVALUATION'), help='the records of official runs')
    p.add_argument('--out', help='a free run into this folder: not bound to the commit (experiments)')
    p.add_argument('--units', nargs='*', default=[''], help='unit id prefixes to run, e.g. OCR/ DECODER/czech')
    p.add_argument('--exact', action='store_true', help='--units are exact unit ids; run them in this process (how the unit processes are started)')
    p.add_argument('--pages', type=int, help='only the first N pages of each benchmark (a trial; only with --out)')
    p.add_argument('--jobs', type=int, default=1,
                   help='parallel layout and OCR units per GPU, or total parallel units on the CPU, decoders included')
    p.add_argument('--decoder-jobs', type=int, default=10,
                   help='decoder units running at the same time across GPUs, or within --jobs on a parallel CPU run')
    p.add_argument('--device', type=device_list, metavar='cuda|cuda:N[,cuda:M...]|cpu',
                   help='the GPUs to spread the layout and OCR units over, e.g. cuda:0,cuda:2, numbered among the GPUs '
                        'this process sees (CUDA_VISIBLE_DEVICES), as in parse_folder.py; each unit process sees only '
                        'its GPU. Default cuda: every unit on the first GPU this process sees. cpu: a free run (--out) '
                        'on the CPU, with no GPU visible; --jobs 1 runs every unit in this process for isolated '
                        'timings; official records are made on GPUs only')
    p.add_argument('--cpu-threads', type=int, metavar='N',
                   help='with --device cpu: limit torch, numpy and opencv to N threads per job (default: library '
                        'defaults); torch\'s thread count is recorded with the CPU in environment.json')
    p.add_argument('--claim-gpus', type=int, metavar='N',
                   help='instead of --device: claim N GPUs nobody runs anything on (safe-gpu: pip install '
                        '"pero-ocr[safe-gpu]") and run on them, held until the run ends; fails when fewer are free. '
                        '--device runs on the given GPUs, used by others or not')
    p.add_argument('--decoder-device', type=gpu_list, metavar='cuda|cuda:N[,cuda:M...]',
                   help='the GPUs to spread the decoder units over, like --device (default: the GPUs of --device or '
                        '--claim-gpus)')
    p.add_argument('--crop-workers', type=int, default=3)
    p.add_argument('--page-xml', action='store_true', help='output the PAGE XML (OCR and decoder units)')
    p.add_argument('--logits', action='store_true', help='output the logits (OCR units)')
    p.add_argument('--alto', action='store_true',
                   help='output the ALTO (OCR and decoder units); without any of --page-xml, --logits, --alto all '
                        'three are output, with some only those')
    p.add_argument('--full-output', action='store_true',
                   help='output every line, in <kind>/ (the default; with --sparse-output: both)')
    p.add_argument('--sparse-output', type=int, metavar='N',
                   help='output one line in N, in <kind>.1in<N>/ (for large benchmarks); alone: only these')
    p.add_argument('--chunk-pages', type=int, default=common.CHUNK_PAGES,
                   help='a unit adds its computed pages to its folder every this many pages')
    p.add_argument('--big-jobs', type=int, default=1,
                   help=f'at most this many big OCR units (models over {BIG_MODEL_PARAMETERS / 1e6:.0f} M parameters) at '
                        f'a time on each GPU, of --jobs: several at once overload the GPU')
    p.add_argument('--keep-torchscript-fuser', action='store_true',
                   help="leave TorchScript's fuser on (pero-ocr's default): only to add to records made with it on")
    p.add_argument('--min-free-gb', type=float, default=5.0, help='start a unit process only with this much free RAM')
    p.add_argument('--stagger', type=float, default=45.0, help='seconds between starting two unit processes')
    p.add_argument('--list', action='store_true', help='show the units and whether they are done, run nothing')
    p.add_argument('--prune-page-xml', action='store_true', help='prune the PAGE XML')
    p.add_argument('--prune-logits', action='store_true', help='prune the logits')
    p.add_argument('--prune-alto', action='store_true', help='prune the ALTO')
    p.add_argument('--prune-full-output', action='store_true', help='prune the full outputs (<kind>/)')
    p.add_argument('--prune-sparse-output', action='store_true',
                   help='prune the sparse outputs (<kind>.1in<N>/, every N). Any --prune-* flag deletes outputs of the '
                        'OCR and decoder units and runs nothing: the kinds given (all without any), the full outputs '
                        'unless only --prune-sparse-output is given; an OCR run\'s full PAGE XML and logits only once '
                        'its decoders and derived runs are done')
    p.add_argument('--force-environment', action='store_true',
                   help='add to records made on another machine or in another environment (python, packages, CUDA, '
                        'GPU, driver) or from other pages; noted in forced.json')
    p.add_argument('--force-commit', action='store_true',
                   help='add to a free run\'s records with other code than its first run (commit or uncommitted '
                        'changes); noted in forced.json. Official records are always per commit')
    p.add_argument('--force-model', '--force-engine', dest='force_model', action='store_true',
                   help='add pages to a unit although its model (files or config) changed since it was recorded; '
                        'unit.json records the change ("engine_changes"). For development: such a unit mixes models')
    p.add_argument('--adopt-from', metavar='COMMIT_OR_FOLDER',
                   help='take the --adopt units over from the records of this commit (in --evaluation-dir) or folder instead '
                        'of computing them; only when the code change does not touch their stages')
    p.add_argument('--adopt', nargs='*', default=[], metavar='PREFIX',
                   help='unit id prefixes to adopt (with --adopt-from), e.g. LINE_CROPPER/ OCR/ DECODER/')
    args = p.parse_args()
    if bool(args.adopt_from) != bool(args.adopt):
        sys.exit('--adopt-from and --adopt go together')
    if args.adopt and args.exact:
        sys.exit('--adopt: not with --exact')
    if args.chunk_pages < 1:
        sys.exit('--chunk-pages must be at least 1')
    if args.sparse_output is not None and args.sparse_output < 2:
        sys.exit('--sparse-output must be at least 2 (without it, every line)')
    # the run-wide settings, in the modules that use them
    common.CHUNK_PAGES = args.chunk_pages
    common.KEEP_TORCHSCRIPT_FUSER = args.keep_torchscript_fuser
    common.FORCE_ENGINE = args.force_model
    text_outputs.SPARSE = args.sparse_output
    text_outputs.FULL = args.full_output or not text_outputs.SPARSE
    text_outputs.KINDS = {k for k, on in (('page_xml', args.page_xml), ('logits', args.logits), (text_outputs.ALTO, args.alto))
                     if on} or set(text_outputs.OUTPUT_KINDS)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(message)s')
    if not args.registry:
        sys.exit('--registry is required: the registries to run')
    required = [('benchmarks_dir', 'PERO_OCR_BENCHMARKS'), ('models_dir', 'PERO_OCR_MODELS')]
    for name, variable in required + ([] if args.out else [('evaluation_dir', 'PERO_OCR_EVALUATION')]):
        if not getattr(args, name):
            sys.exit(f"--{name.replace('_', '-')} (or {variable}) is required")
    if args.pages and not args.out:
        sys.exit('--pages makes incomplete records: only in a free run (--out)')
    if args.keep_torchscript_fuser and not args.out:
        sys.exit('--keep-torchscript-fuser: only in a free run (--out); official runs are made with the fuser off')

    if cpu_run(args):
        if not args.out:
            sys.exit('--device cpu: only in a free run (--out); official records are made on GPUs')
        if args.claim_gpus is not None or args.decoder_device:
            sys.exit('--device cpu cannot use --claim-gpus or --decoder-device')
        if args.jobs < 1:
            sys.exit('--jobs must be at least 1 on the CPU')
        if args.jobs > 1 and args.decoder_jobs < 1:
            sys.exit('--decoder-jobs must be at least 1 in a parallel CPU run')
        os.environ['CUDA_VISIBLE_DEVICES'] = ''  # no GPU in this run: environment.json records none
        common.DEVICE = 'cpu'
        if args.cpu_threads is not None:
            if args.cpu_threads < 1:
                sys.exit('--cpu-threads must be at least 1')
            limit_cpu_threads(args.cpu_threads)
    elif args.cpu_threads is not None:
        sys.exit('--cpu-threads: only with --device cpu')
    if args.claim_gpus is not None:
        if args.claim_gpus < 1:
            sys.exit('--claim-gpus must be at least 1')
        if args.device is not None:
            sys.exit('--claim-gpus or --device, not both')
    if args.exact:
        # A unit process runs on a single device.
        if (args.device and len(args.device) > 1) or args.claim_gpus is not None or args.decoder_device:
            sys.exit('--exact runs on one device: one --device, no --claim-gpus or --decoder-device')
        common.DEVICE = str((args.device or [DEFAULT_DEVICE])[0])
        gpus = []
    elif args.list or cpu_run(args):
        gpus = []
    else:
        args.unit_gpus = unit_gpus(args)
        gpus = list(dict.fromkeys(args.unit_gpus[0] + args.unit_gpus[1]))
    if gpus:
        # this process sees the first GPU the units run on: the GPU recorded in environment.json, and the one a run
        # without unit processes (run_inline) uses, as its cuda
        os.environ['CUDA_VISIBLE_DEVICES'] = gpus[0]
    if args.out:
        folder_name = os.path.basename(os.path.normpath(args.out))
        root = args.out
    else:
        folder_name = official_commit()
        root = os.path.join(args.evaluation_dir, folder_name)
    work = []
    for path in args.registry:
        name = registry_benchmark(path)
        if any(d.name == name for d, *_ in work):
            sys.exit(f'--registry: two registries for the benchmark {name}; one run takes one registry per benchmark')
        if not os.path.isdir(os.path.join(args.benchmarks_dir, name)):
            sys.exit(f'{path}: no benchmark {name} in {args.benchmarks_dir}')
        dataset = Dataset(os.path.join(args.benchmarks_dir, name))
        if args.pages:
            dataset.pages = dataset.pages[:args.pages]
        registry = Registry(os.path.abspath(path), args.models_dir, dataset)
        out = os.path.join(root, name)
        all_units = {u.id: u for u in plan(registry, out, dataset)}
        if args.exact:
            units = [u for u in all_units.values() if u.id in set(args.units)]
        else:
            units = [u for u in all_units.values() if any(u.id.startswith(prefix) for prefix in args.units)]
        work.append((dataset, registry, out, units, all_units))

    for _, _, out, _, _ in work:
        refuse_packed(out, 'the records')
    RUN.update(hostname=socket.gethostname(), commit=folder_name if not args.out else current_commit())
    if not args.list and not args.exact:  # unit processes run under the lock of the run that started them
        for _, _, out, _, _ in work:
            lock_records(out)
    prune_kinds = {kind for kind, on in (('page_xml', args.prune_page_xml), ('logits', args.prune_logits),
                                         (text_outputs.ALTO, args.prune_alto)) if on}
    if prune_kinds or args.prune_full_output or args.prune_sparse_output:
        for dataset, registry, out, _, all_units in work:
            text_outputs.prune_outputs(registry, out, all_units, prune_kinds or set(text_outputs.OUTPUT_KINDS),
                          args.prune_full_output or not args.prune_sparse_output, args.prune_sparse_output)
        return
    if args.list:
        for dataset, registry, out, units, all_units in work:
            print(f'{dataset.name} ({len(dataset.pages)} pages):')
            for u in units:
                notes = []
                info = u.info()
                if info is not None and info.get('files') != unit_engine(registry, u).files():
                    notes.append('ENGINE CHANGED since recorded: delete the unit to run it again, or its pages and '
                                 'run them with --force-model')
                if registry.unit_pages[u.id][1] is not None:
                    notes.append(f'pages of {registry.unit_pages[u.id][1]}')
                if u.stage == 'OCR' and registry.base(u.name) != u.name:
                    notes.append(f'derived from OCR/{registry.base(u.name)}')
                have, missing = len(u.recorded() & u.wanted), len(u.missing_pages())
                state = 'done   ' if not missing else 'missing' if not have else 'partial'
                count = f'{have}/{len(u.wanted)} pages'
                print(f'  {state} {u.id}  ({count}{"".join("; " + n for n in notes)})')
            for stage in STAGES:
                folder = os.path.join(out, stage)
                for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
                    uid = f'{stage}/{name}'
                    if (os.path.isdir(os.path.join(folder, name)) and not name.endswith('.partial')
                            and uid not in all_units and any(uid.startswith(prefix) for prefix in args.units)):
                        print(f'  orphan  {uid}  (not in the registry)')
        return
    if args.adopt:
        source, source_commit = adopt_source(args.adopt_from, args.evaluation_dir)
        refuse_packed(source, '--adopt-from')
        for dataset, registry, out, _, _ in work:
            os.makedirs(out, exist_ok=True)
            check_record(os.path.join(out, 'environment.json'), environment(), ENV_KEYS,
                         'on another machine or in another environment', '--force-environment', args.force_environment)
            check_record(os.path.join(out, 'benchmark.json'), dict(pages=len(dataset.all_pages),
                                                                   files=dataset.fingerprint()),
                         ('pages', 'files'), 'from other pages', '--force-environment', args.force_environment)
        adopt_units(source, source_commit, work, args.adopt, args.force_environment)
        for _, _, out, _, _ in work:
            write_report(out, folder_name)
    if not any(not u.done() for _, _, _, units, _ in work for u in units):
        print('nothing to do')
        return
    for _, registry, _, units, _ in work:  # before anything is computed
        for u in units:
            if not u.done():
                if u.stage == 'DECODER' or (u.stage == 'OCR' and registry.base(u.name) == u.name):
                    text_outputs.check_outputs(u.final, u.id, text_outputs.unit_kinds(u))
    failed = []
    for dataset, registry, out, units, all_units in work:
        todo = [u for u in units if not u.done()]
        if not todo:
            continue
        os.makedirs(out, exist_ok=True)
        if not (args.exact and cpu_run(args)):  # CPU children inherit the environment checked by their parent.
            check_record(os.path.join(out, 'environment.json'), environment(), ENV_KEYS,
                         'on another machine or in another environment', '--force-environment', args.force_environment)
        if not args.exact:  # a unit process: the run that started it checked the benchmark and wrote run.json
            if args.out:
                record_free_run(out, args.force_commit)
            check_record(os.path.join(out, 'benchmark.json'), dict(pages=len(dataset.all_pages),
                                                                   files=dataset.fingerprint()),
                         ('pages', 'files'), 'from other pages', '--force-environment', args.force_environment)
        logger.info(f'{out}: {len(todo)} units to run')
        if args.exact or (args.jobs <= 1 and len(gpus) <= 1):
            run_inline(todo, registry, dataset, out, args.crop_workers)
        else:
            failed += run_parallel(todo, registry, dataset, out, args, folder_name, all_units)
        if not args.exact:
            write_report(out, folder_name)
    if failed:
        sys.exit(f'failed: {"; ".join(failed)}')
    logger.info('all units done')


if __name__ == '__main__':
    try:
        main()
    finally:
        release_locks()  # also after sys.exit (a failed unit, a refused run): the locks were this run's
