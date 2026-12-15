#!/usr/bin/env python3
"""Checks whether pero-ocr can run an OCR model: the model's json, the model files, what the network returns, and the
engine on test crops; given line images with their texts, also how well the model reads them. What a model must
provide is in docs/custom-models.md.

    check-ocr-model path/to/ocr_engine.json [--method transformer] [--lines lines.txt [--line-images DIR]]

Prints one line per check (PASS, WARN, FAIL) and exits with 1 if any check fails."""
import argparse
import json
import os
import re
import sys
import zipfile
from collections import Counter

import cv2
import Levenshtein
import numpy as np
import torch

from pero_ocr.utils.device import claim_gpus, devices_option, parse_devices, resolve_device
from pero_ocr.utils.paths import CPU_SUFFIX, cpu_model_path
from pero_ocr.ocr_engine.pytorch_ocr_engine import PytorchEngineLineOCR
from pero_ocr.ocr_engine.transformer_ocr_engine import TransformerEngineLineOCR
from pero_ocr.utils.paths import compose_path

REQUIRED_KEYS = ('checkpoint', 'characters', 'line_px_height', 'line_vertical_scale', 'net_name')
OPTIONAL_KEYS = ('exported', 'embed_id', 'embed_num', 'max_line_width', 'output_substitution_table',
                 'max_decoded_seq_length', 'token_separator', 'prefix_tokens', 'confidence_quantile')
CTC_BLANK = '​'  # pero-ocr's name of the CTC blank: a character of the model must not be it (#141)
CTC_SUBSAMPLING = 4  # input pixels per output position, assumed for every CTC network (#110)
TRANSFORMER_MIN_WIDTH = 1088  # the transformer engine pads narrower batches to this width (fixed in the code, #141)
TEST_WIDTHS = (24, 200, 700, 1500)  # widths of the generated test crops, in pixels
WORST_LINES = 5
# a device written into TorchScript code: torch.device("cuda:1") or torch.device("cuda", 0) (from device=..., .to(...)),
# torch.cuda(x) or torch.cpu(x) (from x.cuda(), x.cpu())
FIXED_DEVICE = re.compile(rb'torch\.device\("([a-z]+(?::\d+)?)"(?:, (\d+))?\)|torch\.(cuda|cpu)\(')


class Report:
    def __init__(self):
        self.failed = False

    def line(self, status, message):
        if status == 'FAIL':
            self.failed = True
        print(f'{status:4}  {message}', flush=True)

    def ok(self, message):
        self.line('PASS', message)

    def warn(self, message):
        self.line('WARN', message)

    def fail(self, message):
        self.line('FAIL', message)

    def info(self, message):
        self.line('', message)


def check_json(json_path, method, report):
    """The json's keys and values; returns the json, or None if the model cannot be loaded from it."""
    try:
        with open(json_path, encoding='utf8') as f:
            config = json.load(f)
    except (OSError, ValueError) as e:
        report.fail(f'json: cannot read {json_path}: {e}')
        return None

    usable = True
    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        report.fail(f'json: missing {", ".join(missing)}')
        usable = False
    unknown = [key for key in config if key not in REQUIRED_KEYS + OPTIONAL_KEYS]
    if unknown:
        report.warn(f'json: keys pero-ocr does not read: {", ".join(unknown)}')

    characters = config.get('characters')
    if characters is not None:
        if not isinstance(characters, list) or not characters or \
                not all(isinstance(c, str) and c for c in characters):
            report.fail('json: characters must be a non-empty list of non-empty strings')
            usable = False
        else:
            duplicates = sorted({c for c in characters if characters.count(c) > 1})
            if duplicates:
                report.warn(f'json: characters listed more than once: {duplicates!r}')
            if CTC_BLANK in characters:
                report.fail(f'json: characters contain U+200B, which pero-ocr uses for the CTC blank (the decoder '
                            f'rejects such a model)')
            report.ok(f'json: {len(characters)} characters')

    height = config.get('line_px_height')
    if height is not None and not (isinstance(height, int) and height > 0):
        report.fail(f'json: line_px_height must be a positive integer, not {height!r}')
        usable = False

    if 'embed_id' in config:
        embed_id = config['embed_id']
        if method != 'ctc':
            report.warn('json: embed_id is read only by the CTC engine')
        elif embed_id != 'mean' and not (isinstance(embed_id, int) and embed_id >= 0):
            report.fail(f'json: embed_id must be an index or "mean", not {embed_id!r}')
            usable = False

    if method == 'transformer':
        if not config.get('exported'):
            report.warn('json: not "exported": true, so the checkpoint is a state dict of pero-ocr\'s own transformer '
                        'built from net_name; the network checks are skipped')
        if 'max_line_width' in config and not (isinstance(config['max_line_width'], int)
                                               and config['max_line_width'] > 0):
            report.fail(f'json: max_line_width must be a positive integer, not {config["max_line_width"]!r}')
            usable = False
    if isinstance(config.get('exported'), str):
        report.warn(f'json: exported is the string {config["exported"]!r}; any non-empty string counts as true, '
                    f'"false" too: write true or false')
    return config if usable else None


def model_file(json_path, config, device):
    """The file pero-ocr loads on ``device`` (pero_ocr.utils.paths.model_path): the checkpoint (the GPU version) on a GPU,
    the checkpoint + '.cpu' (the CPU version) on the CPU."""
    checkpoint = compose_path(config['checkpoint'], os.path.dirname(json_path))  # relative to the json, as the engines
    return cpu_model_path(checkpoint) if device.type == 'cpu' else checkpoint


def check_versions(json_path, config, report):
    """The versions the model has (a GPU version, the checkpoint; a CPU version, its name + '.cpu'): either is enough,
    the model then runs only on that device. False when it cannot be run at all."""
    if config['checkpoint'].endswith(CPU_SUFFIX):
        report.fail(f'json: checkpoint {config["checkpoint"]!r} ends with {CPU_SUFFIX!r}; it names the GPU version, the '
                    f'CPU version is that name with {CPU_SUFFIX!r} appended')
        return False
    gpu, cpu = model_file(json_path, config, torch.device('cuda')), model_file(json_path, config, torch.device('cpu'))
    if not os.path.isfile(gpu) and not os.path.isfile(cpu):
        report.fail(f'files: neither {os.path.basename(gpu)} (GPU version) nor {os.path.basename(cpu)} (CPU version) '
                    f'is there')
        return False
    for name, path, where in (('GPU', gpu, 'the CPU'), ('CPU', cpu, 'a GPU')):
        if not os.path.isfile(path):
            report.warn(f'files: no {name} version ({os.path.basename(path)}): the model runs only on {where}')
    return True


def fixed_devices(path):
    """The devices written into the code of a TorchScript file, counted; empty for a file without them or that is not
    a TorchScript zip (e.g. a state dict). Reads the zip only."""
    try:
        with zipfile.ZipFile(path) as z:
            found = Counter()
            for name in z.namelist():
                if '/code/' in name and name.endswith('.py'):
                    for device, index, call in FIXED_DEVICE.findall(z.read(name)):
                        found[(device + (b':' + index if index else b'') or call).decode()] += 1
            return found
    except (zipfile.BadZipFile, OSError):
        return Counter()


def check_fixed_device(json_path, config, report):
    """A model whose code fixes a device (device="cuda:0", .to("cuda"), .cuda(), .cpu(), or tracing, which writes the
    device of the traced run into the code wherever it created a tensor) fails on every other device: the GPU file
    with cuda:0 on any GPU but the first visible one, with cpu on every GPU; a .cpu file fixing cpu is fine, pero-ocr
    runs it only on the CPU."""
    for device in (torch.device('cuda'), torch.device('cpu')):
        path = model_file(json_path, config, device)
        if not os.path.isfile(path):
            continue
        fixed = fixed_devices(path)
        wrong = {d: n for d, n in fixed.items() if device.type == 'cuda' or d != 'cpu'}
        if wrong:
            names = ', '.join(f'{d} ({n}x)' for d, n in sorted(wrong.items()))
            where = 'on every GPU' if 'cpu' in wrong else 'on the CPU and on any GPU but the first visible one'
            if device.type == 'cpu':
                where = 'on the CPU'
            report.fail(f'files: {os.path.basename(path)} fixes the device in its code: {names}; the tensors it '
                        f'creates stay there, so it fails {where}. Export it so that it creates tensors on the '
                        f'device of its input (device=x.device, torch.zeros_like(x), no .cuda() or .to("cuda")); '
                        f'tracing fixes the device of every tensor the traced run created (e.g. the initial states of '
                        f'an nn.LSTM), scripting does not')
        else:
            report.ok(f'files: {os.path.basename(path)} follows the device it runs on (no device fixed in its code)')


def load_engine(json_path, method, device, report):
    engine_class = TransformerEngineLineOCR if method == 'transformer' else PytorchEngineLineOCR
    try:
        return engine_class(json_path, device)
    except Exception as e:
        report.fail(f'{device}: the engine cannot load the model: {type(e).__name__}: {e}')
        return None


def check_ctc_network(engine, config, device, report):
    n_outputs = len(config['characters']) + 1
    height = config['line_px_height']
    for width in (128 + 64, 640 + 64):  # as the engine pads: a multiple of 32, plus 32 px on each side
        x = torch.rand(2, 3, height, width, device=device)
        try:
            with torch.no_grad():
                if engine.embed_id is not None:
                    logits = engine.model(x, torch.full((2,), engine.embed_id, dtype=torch.long, device=device))
                else:
                    logits = engine.model(x)
        except Exception as e:
            report.fail(f'{device}: model(x) fails on [2, 3, {height}, {width}]: {type(e).__name__}: {e}')
            return
        expected = (2, n_outputs, width // CTC_SUBSAMPLING)
        if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != expected:
            shape = tuple(logits.shape) if isinstance(logits, torch.Tensor) else type(logits).__name__
            report.fail(f'{device}: model(x) on [2, 3, {height}, {width}] returns {shape}, pero-ocr needs {expected}: '
                        f'[lines, characters + 1 (the blank, last), width / {CTC_SUBSAMPLING}]')
            return
        if not torch.isfinite(logits).all():
            report.fail(f'{device}: model(x) returns values that are not finite')
            return
    report.ok(f'{device}: model(x) returns [lines, {n_outputs}, width / {CTC_SUBSAMPLING}]')


def check_transformer_network(engine, config, device, report):
    if not engine.exported:
        return
    n_outputs = len(config['characters']) + 2
    height = config['line_px_height']
    state = engine.net.state_dict()
    if not state:
        report.fail(f'{device}: the model has no parameters or buffers; the engine takes the input dtype from the '
                    f'first of them')
        return
    dtype = next(iter(state.values())).dtype
    x = torch.rand(2, 3, height, TRANSFORMER_MIN_WIDTH, device=device).to(dtype)
    prefix = engine.initial_transcriptions(2)
    try:
        with torch.no_grad():
            encoded = engine.net.adapt(engine.net.encode(x))
            logits = engine.net.decode_step(encoded, prefix)
    except Exception as e:
        report.fail(f'{device}: encode, adapt or decode_step fails on [2, 3, {height}, {TRANSFORMER_MIN_WIDTH}] '
                    f'({dtype}): {type(e).__name__}: {e}')
        return
    if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (2, n_outputs):
        shape = tuple(logits.shape) if isinstance(logits, torch.Tensor) else type(logits).__name__
        report.fail(f'{device}: decode_step returns {shape}, pero-ocr needs (2, {n_outputs}): [lines, characters + 2 '
                    f'(the sentence boundary, an ignored symbol)]')
        return
    if not torch.isfinite(logits.float()).all():
        report.fail(f'{device}: decode_step returns values that are not finite')
        return
    report.ok(f'{device}: encode, adapt and decode_step return [lines, {n_outputs}] ({dtype})')
    if not (isinstance(encoded, torch.Tensor) and encoded.dim() == 3 and encoded.shape[1] == 2):
        report.warn(f'{device}: adapt() does not return [positions, lines, features]; BEAM_SIZE > 1 repeats it '
                    f'along the second axis and will not work')


def test_crops(height):
    """Light, noisy crops like an empty strip of paper, of several widths."""
    rng = np.random.default_rng(0)
    return [rng.integers(200, 256, size=(height, width, 3), dtype=np.uint8) for width in TEST_WIDTHS]


def check_engine(engine, crops, device, report):
    """The engine runs on crops of several widths, in a batch and one by one."""
    try:
        engine.process_lines(crops)
        for crop in crops:
            engine.process_lines([crop])
    except Exception as e:
        report.fail(f'{device}: the engine fails on test crops: {type(e).__name__}: {e}')
        return False
    report.ok(f'{device}: the engine runs on crops {", ".join(map(str, TEST_WIDTHS))} px wide')
    return True


def read_lines(lines_path, images_dir, height, report):
    """The line images and texts listed in lines_path (`<image> <text>` per line, as parse-folder writes them)."""
    images, texts, names = [], [], []
    with open(lines_path, encoding='utf8') as f:
        for number, row in enumerate(f, start=1):
            row = row.rstrip('\n')
            if not row.strip():
                continue
            name, _, text = row.partition(' ')
            img = cv2.imread(os.path.join(images_dir, name), cv2.IMREAD_COLOR)
            if img is None:
                report.fail(f'lines: cannot read the image {name} (line {number} of {lines_path})')
                continue
            if img.shape[0] != height:
                report.fail(f'lines: {name} is {img.shape[0]} px high, the model reads {height} px')
                continue
            images.append(img)
            texts.append(text)
            names.append(name)
    return images, texts, names


def check_lines(engine, images, truths, names, device, max_cer, report):
    """The CER on the lines, and whether each line reads the same alone as in the batches pero-ocr makes; returns the
    texts."""
    try:
        texts, _, _ = engine.process_lines(images)
        alone = [engine.process_lines([image])[0][0] for image in images]
    except Exception as e:
        report.fail(f'{device}: the engine fails on the lines: {type(e).__name__}: {e}')
        return None
    differ = sum(a != b for a, b in zip(texts, alone))
    if differ:
        report.warn(f'{device}: {differ} of {len(images)} lines read differently alone than in a batch: the text '
                    f'depends on the padding to the longest line of the batch, so on the other lines of the page')
    else:
        report.ok(f'{device}: every line reads the same alone and in a batch')
    if engine.output_substitution is not None:
        texts = [engine.output_substitution(text) or text for text in texts]
    errors = [Levenshtein.distance(text, truth) for text, truth in zip(texts, truths)]
    n_chars = sum(len(truth) for truth in truths)
    cer = sum(errors) / max(n_chars, 1)
    message = f'{device}: CER {100 * cer:.2f} % on {len(images)} lines ({n_chars} characters)'
    if max_cer is not None and 100 * cer > max_cer:
        report.fail(f'{message}, above --max-cer {max_cer} %')
    else:
        report.ok(message)
    worst = sorted(range(len(texts)), key=lambda i: -errors[i] / max(len(truths[i]), 1))[:WORST_LINES]
    for i in worst:
        if errors[i]:
            report.info(f'  {names[i]}: {errors[i]} errors\n        read  {texts[i]!r}\n        text  {truths[i]!r}')
    return texts


def devices(specs, claim_gpu, report):
    """The torch devices to check the model on: ``specs`` (DeviceSpecs, pero_ocr/utils/device.py; a device that is not
    there fails the check), or by default the CPU and, when one is visible, the first GPU; with ``claim_gpu`` the CPU
    and a GPU that no process uses, claimed with safe-gpu (before anything starts CUDA)."""
    if claim_gpu:
        try:
            specs = parse_devices('cpu') + claim_gpus(1)
        except (RuntimeError, ValueError) as e:
            report.fail(f'claiming a GPU: {e}')
            specs = parse_devices('cpu')
    if specs is None:
        if not torch.cuda.is_available():
            report.warn('cuda: not checked, no GPU is available')
            return [torch.device('cpu')]
        specs = parse_devices('cpu,cuda')
    chosen = []
    for spec in specs:
        try:
            device = resolve_device(spec)
        except RuntimeError as e:
            report.fail(str(e))
            continue
        if device not in chosen:
            chosen.append(device)
    return chosen


def check(json_path, method='ctc', lines_path=None, images_dir=None, device=None, max_cer=None, claim_gpu=False):
    """Runs every check; returns True if none failed. ``device``: the devices to check on, a list of DeviceSpecs or
    their string (e.g. 'cpu,cuda:1'); None checks the CPU and, when one is visible, the first GPU. ``claim_gpu``:
    instead of ``device``, the CPU and a GPU that no process uses (safe-gpu)."""
    if claim_gpu and device is not None:
        raise ValueError('claim_gpu or device, not both')
    if isinstance(device, str):
        device = parse_devices(device)
    report = Report()
    config = check_json(json_path, method, report)
    if config is None:
        return False

    lines = None
    if lines_path is not None:
        lines = read_lines(lines_path, images_dir or os.path.dirname(os.path.abspath(lines_path)),
                           config['line_px_height'], report)
        if not lines[0]:
            report.fail(f'lines: no line images in {lines_path}')
            lines = None

    if not check_versions(json_path, config, report):
        print('FAILED', flush=True)
        return False
    check_fixed_device(json_path, config, report)
    explicit = device is not None or claim_gpu  # devices asked for: a missing version fails the check
    crops = test_crops(config['line_px_height'])
    results, checked = {}, False
    for dev in devices(device, claim_gpu, report):
        path = model_file(json_path, config, dev)
        if not os.path.isfile(path):
            if explicit:
                report.fail(f'{dev}: the model has no {"CPU" if dev.type == "cpu" else "GPU"} version '
                            f'({os.path.basename(path)}), so it cannot run there')
            continue
        checked = True
        engine = load_engine(json_path, method, dev, report)
        if engine is None:
            continue
        report.ok(f'{dev}: loaded {os.path.basename(path)}')
        if method == 'transformer':
            check_transformer_network(engine, config, dev, report)
        else:
            check_ctc_network(engine, config, dev, report)
        if check_engine(engine, crops, dev, report) and lines is not None:
            results[str(dev)] = check_lines(engine, *lines, dev, max_cer, report)

    if not checked:
        report.fail('nothing checked: the model has no version for the devices here (a GPU-only model needs a GPU)')

    read = [(name, texts) for name, texts in results.items() if texts is not None]
    for name, texts in read[1:]:  # every device against the first one that read the lines
        first, first_texts = read[0]
        differ = sum(a != b for a, b in zip(first_texts, texts))
        if differ:
            report.warn(f'{first} and {name} read {differ} of {len(texts)} lines differently')
        else:
            report.ok(f'{first} and {name} read every line the same')

    print('FAILED' if report.failed else 'OK: pero-ocr can run this model', flush=True)
    return not report.failed


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('json', help="the OCR model's json (OCR_JSON in the engine's config.ini)")
    parser.add_argument('--method', choices=('ctc', 'transformer'), default='ctc',
                        help="the engine that runs the model: ctc (default) or transformer (in config.ini: [OCR] "
                             "METHOD = pytorch_ocr-transformer)")
    parser.add_argument('--lines', help='line images to read: a file with "<image> <text>" per line, as parse-folder '
                                        'writes with --output-transcriptions-file-path; reports the CER')
    parser.add_argument('--line-images', help='the folder of the line images (default: the folder of --lines), as '
                                              'parse-folder writes with --output-line-path')
    parser.add_argument('--device', type=devices_option, metavar='DEVICE[,DEVICE...]',
                        help='the devices to check the model on, e.g. cpu, cuda or cpu,cuda:1 (as --device of '
                             'parse-folder: auto, cpu, cuda, cuda:N; pero_ocr/utils/device.py). Default: the CPU, and the '
                             'first GPU if one is visible')
    parser.add_argument('--claim-gpu', action='store_true',
                        help='check on the CPU and on a GPU that no process uses, claimed with safe-gpu (pip install '
                             '"pero-ocr[safe-gpu]"); not together with --device')
    parser.add_argument('--max-cer', type=float, help='fail if the CER on --lines is above this (in percent)')
    args = parser.parse_args(argv)
    if args.claim_gpu and args.device is not None:
        parser.error('--claim-gpu or --device, not both')
    return args


def main(argv=None):
    args = parse_arguments(argv)
    ok = check(args.json, args.method, args.lines, args.line_images, args.device, args.max_cer, args.claim_gpu)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
