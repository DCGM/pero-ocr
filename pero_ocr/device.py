"""How pero-ocr chooses the torch device it runs on: one definition for the library (PageParser's default) and the
command-line scripts (parse_folder.py, select_embed_id.py), which take the same options from add_device_arguments().

The official choices (DeviceChoice, written as torch's device strings; a DeviceSpec adds the GPU number):

- ``auto`` (the default): the first visible GPU, otherwise the CPU.
- ``cpu``, ``cuda`` (the first visible GPU), ``cuda:N`` (GPU N): GPUs are numbered as torch sees them, so
  CUDA_VISIBLE_DEVICES applies. An explicit choice that cannot be met fails; only ``auto`` falls back to the CPU.

Claiming a GPU (``claim_gpu``, ``--claim-gpu``) is an extra outside these choices: safe-gpu
(``pip install pero-ocr[safe-gpu]``) claims a GPU that no process uses, for machines shared with other jobs, and
restricts CUDA_VISIBLE_DEVICES to it for the rest of the process; pero-ocr then runs on that GPU. It replaces the
choice, so it goes only with ``auto``.
"""
import argparse
import enum
import logging
from dataclasses import dataclass
from typing import Optional, Union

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


def resolve_device(device: Union[DeviceSpec, DeviceChoice, str, None] = None, claim_gpu: bool = False) \
        -> torch.device:
    """The torch device for ``device`` (a DeviceSpec, a DeviceChoice or its string; None is auto), claiming a free
    GPU first with ``claim_gpu``."""
    spec = _spec(device)
    if claim_gpu:
        if spec.choice is not DeviceChoice.AUTO:
            raise ValueError(f'claiming a free GPU chooses the GPU itself: not together with the device {str(spec)!r}')
        _claim_gpu()
        spec = DeviceSpec(DeviceChoice.CUDA)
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


def _claim_gpu():
    try:
        from safe_gpu import safe_gpu
    except ImportError:
        raise RuntimeError('claiming a free GPU needs safe-gpu: pip install "pero-ocr[safe-gpu]"') from None
    safe_gpu.claim_gpus(logger=logger)


def _device_option(text: str) -> DeviceSpec:
    try:
        return DeviceSpec.parse(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def add_device_arguments(parser):
    """The device options of the command-line scripts: --device (a DeviceSpec) and --claim-gpu (see
    resolve_device)."""
    parser.add_argument('--device', type=_device_option, default=DeviceSpec(), metavar='{auto,cpu,cuda,cuda:N}',
                        help='auto (default: the first visible GPU, otherwise the CPU), cpu, cuda (the first visible '
                             'GPU) or cuda:N (GPU N); GPUs as CUDA_VISIBLE_DEVICES shows them')
    parser.add_argument('--claim-gpu', action='store_true',
                        help='claim a GPU that no process uses (safe-gpu: pip install "pero-ocr[safe-gpu]") and run '
                             'on it; not together with --device')
    return parser


def device_from_arguments(args) -> torch.device:
    """resolve_device() for the parsed options of add_device_arguments()."""
    return resolve_device(args.device, args.claim_gpu)
