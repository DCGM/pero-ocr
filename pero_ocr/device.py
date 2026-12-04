"""How pero-ocr chooses the torch device it runs on: one definition for the library (PageParser's default) and the
command-line scripts (parse_folder.py, select_embed_id.py), which take the same options from add_device_arguments().

The official choices (DeviceChoice, written as torch's device strings; a DeviceSpec adds the GPU number):

- ``auto`` (the default): the first visible GPU, otherwise the CPU.
- ``cpu``, ``cuda`` (the first visible GPU), ``cuda:N`` (GPU N): GPUs are numbered as torch sees them, so
  CUDA_VISIBLE_DEVICES applies. An explicit choice that cannot be met fails; only ``auto`` falls back to the CPU.

Claiming GPUs (claim_gpus) is an extra outside these choices: safe-gpu (``pip install pero-ocr[safe-gpu]``) claims
GPUs that no process uses, for machines shared with other jobs, and restricts CUDA_VISIBLE_DEVICES to them for the
rest of the process. It replaces choosing the devices, so it goes only without them.

Everything works on lists of devices (parse_devices, claim_gpus, choose_devices); how many a program uses is its own
option logic: the scripts run on one device (--device, --claim-gpu), the benchmark (benchmark/infer/infer.py) spreads
its units over several GPUs, each unit in a process that sees one of them (cuda_visible_value).
"""
import os
import argparse
import enum
import logging
from dataclasses import dataclass
from typing import List, Optional, Union

import torch

logger = logging.getLogger(__name__)


class DeviceChoice(str, enum.Enum):
    """What runs pero-ocr; the values are the strings of the --device option."""
    AUTO = 'auto'
    CPU = 'cpu'
    CUDA = 'cuda'


@dataclass(frozen=True)
class DeviceSpec:
    """A device choice and, for CUDA, the GPU number (None: the first visible GPU)."""
    choice: DeviceChoice = DeviceChoice.AUTO
    index: Optional[int] = None

    def __post_init__(self):
        if self.index is not None and (self.choice is not DeviceChoice.CUDA or self.index < 0):
            raise ValueError(f'a GPU number goes only with {DeviceChoice.CUDA.value}, and is not negative: {self}')

    @classmethod
    def parse(cls, text: str) -> 'DeviceSpec':
        """'auto', 'cpu', 'cuda' or 'cuda:N'."""
        name, colon, number = text.partition(':')
        try:
            choice = DeviceChoice(name)
        except ValueError:
            choice = None
        if choice is not None and not colon:
            return cls(choice)
        if choice is DeviceChoice.CUDA and number.isdigit():
            return cls(choice, int(number))
        raise ValueError(f'unknown device {text!r}: use auto, cpu, cuda or cuda:N')

    def __str__(self):
        return self.choice.value if self.index is None else f'{self.choice.value}:{self.index}'


def resolve_device(device: Union[DeviceSpec, DeviceChoice, str, None] = None) -> torch.device:
    """The torch device for ``device`` (a DeviceSpec, a DeviceChoice or its string; None is auto)."""
    spec = _spec(device)
    if spec.choice is DeviceChoice.AUTO:
        chosen = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    elif spec.choice is DeviceChoice.CPU:
        chosen = torch.device('cpu')
    else:
        if not torch.cuda.is_available():
            raise RuntimeError(f'device {str(spec)!r}: no GPU is available (torch {torch.__version__}, '
                               f'CUDA {torch.version.cuda})')
        if spec.index is not None and spec.index >= torch.cuda.device_count():
            raise RuntimeError(f'device {str(spec)!r}: only {torch.cuda.device_count()} GPU(s) visible')
        chosen = torch.device('cuda', spec.index)
    logger.info(f'device: {chosen}' + (f' ({torch.cuda.get_device_name(chosen)})' if chosen.type == 'cuda' else ''))
    return chosen


def _spec(device) -> DeviceSpec:
    if device is None:
        return DeviceSpec()
    if isinstance(device, DeviceSpec):
        return device
    if isinstance(device, DeviceChoice):
        return DeviceSpec(device)
    return DeviceSpec.parse(device)


def parse_devices(text: str) -> List[DeviceSpec]:
    """A comma-separated list of devices, e.g. 'cuda:0,cuda:2'; each as DeviceSpec.parse, none twice."""
    specs = [DeviceSpec.parse(part.strip()) for part in text.split(',')]
    if len(set(specs)) != len(specs):
        raise ValueError(f'a device given twice: {text!r}')
    return specs


def claim_gpus(n: int = 1) -> List[DeviceSpec]:
    """Claim n GPUs that no process uses with safe-gpu, under its machine-wide lock; safe-gpu holds them while this
    process lives and restricts CUDA_VISIBLE_DEVICES to them, so this process sees them as cuda:0 to cuda:n-1, which
    are returned."""
    try:
        from safe_gpu import safe_gpu
    except ImportError:
        raise RuntimeError('claiming a free GPU needs safe-gpu: pip install "pero-ocr[safe-gpu]"') from None
    safe_gpu.claim_gpus(nb_gpus=n, logger=logger)
    logger.info(f'claimed GPU(s) {",".join(str(g) for g in safe_gpu.gpu_owner.devices_taken)} (safe-gpu)')
    return [DeviceSpec(DeviceChoice.CUDA, i) for i in range(n)]


def choose_devices(devices: Optional[List[DeviceSpec]] = None, claim: int = 0,
                   default: DeviceSpec = DeviceSpec()) -> List[DeviceSpec]:
    """The devices to run on: ``devices`` (None: not given, [default]), or with ``claim`` that many GPUs claimed with
    safe-gpu (claim_gpus), which choose the GPUs themselves, so not together with ``devices``. How many devices a
    program can use is its own option logic."""
    if claim:
        if devices is not None:
            raise ValueError('claiming GPUs chooses them itself: not together with a device '
                             f'({",".join(str(d) for d in devices)})')
        return claim_gpus(claim)
    return list(devices) if devices is not None else [default]


def cuda_visible_value(spec: DeviceSpec) -> str:
    """CUDA_VISIBLE_DEVICES for a child process that is to run on the GPU ``spec`` (cuda or cuda:N, numbered among
    the GPUs this process sees), so that the child sees only that GPU, as its cuda. It does not ask torch: counting the
    GPUs would start CUDA in this process with every GPU visible. Without CUDA_VISIBLE_DEVICES the number is taken as
    it is, and a child given a GPU that does not exist fails on its own (no GPU is available)."""
    if spec.choice is not DeviceChoice.CUDA:
        raise ValueError(f'not a GPU: {str(spec)!r}')
    index = spec.index or 0
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is None:
        return str(index)
    visible = [g.strip() for g in visible.split(',') if g.strip()]
    if index >= len(visible):
        raise RuntimeError(f'device {str(spec)!r}: only {len(visible)} GPU(s) visible (CUDA_VISIBLE_DEVICES)')
    return visible[index]


def devices_option(text: str) -> List[DeviceSpec]:
    """argparse type of a --device option: parse_devices, its errors as argparse's."""
    try:
        return parse_devices(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def add_device_arguments(parser):
    """The device options of the command-line scripts, which run on one device: --device and --claim-gpu (one GPU)."""
    parser.add_argument('--device', type=devices_option, metavar='{auto,cpu,cuda,cuda:N}',
                        help='auto (default: the first visible GPU, otherwise the CPU), cpu, cuda (the first visible '
                             'GPU) or cuda:N (GPU N); GPUs as CUDA_VISIBLE_DEVICES shows them')
    parser.add_argument('--claim-gpu', action='store_true',
                        help='claim a GPU that no process uses (safe-gpu: pip install "pero-ocr[safe-gpu]") and run '
                             'on it; not together with --device')
    return parser


def device_from_arguments(args) -> torch.device:
    """The device of the parsed options of add_device_arguments(): choose_devices() limited to one device."""
    devices = choose_devices(args.device, claim=1 if args.claim_gpu else 0)
    if len(devices) != 1:
        raise ValueError(f'one device only, not {",".join(str(d) for d in devices)}')
    return resolve_device(devices[0])
