"""How pero-ocr chooses the torch devices it runs on: one definition for the library (PageParser's default), the
command-line scripts (parse_folder.py, select_embed_id.py) and the benchmark (benchmark/infer/infer.py).

The official choices (DeviceChoice, written as torch's device strings; a DeviceSpec adds the GPU number):

- ``auto`` (the default): the first visible GPU, otherwise the CPU.
- ``cpu``, ``cuda`` (the first visible GPU), ``cuda:N`` (GPU N): GPUs are numbered as torch sees them, so
  CUDA_VISIBLE_DEVICES applies. An explicit choice that cannot be met fails; only ``auto`` falls back to the CPU.

Claiming GPUs (claim_gpus) is an extra outside these choices: safe-gpu (``pip install pero-ocr[safe-gpu]``) claims
GPUs that no process uses, for machines shared with other jobs, and restricts CUDA_VISIBLE_DEVICES to them for the
rest of the process. It replaces choosing the devices: a program's options take either.

The file of a model for a device (model_path): the GPU version is the file a config or json names, the CPU version
that name with ``.cpu`` appended; a model has the versions its author delivered, and pero-ocr loads only the one for the
device it runs on, never the other (a model without the version fails clearly). An export that runs on both devices is
delivered under both names (a copy or a hard link). The one exception: YOLO models (LAYOUT_YOLO) are one file for both
devices, since an ultralytics .pt checkpoint holds no code and is always loaded on the CPU in float32 and then moved,
so it runs on either device.

Everything here works on lists of devices (parse_devices, devices_option, claim_gpus), for any number
of them; how many a program uses is decided by its own options: the scripts run on one device, the benchmark spreads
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

CPU_SUFFIX = '.cpu'  # the CPU version of a model: the name of its GPU version with this appended
_auto_on_cpu = False  # the last resolve_device() was auto and found no GPU (model_path warns then)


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
    global _auto_on_cpu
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
    _auto_on_cpu = spec.choice is DeviceChoice.AUTO and chosen.type == 'cpu'
    return chosen


def cpu_model_path(path: str) -> str:
    """The name of the CPU version of the model whose GPU version is ``path``."""
    return path + CPU_SUFFIX


def model_path(path: str, device: torch.device, model: str = 'model') -> str:
    """The file of the model named ``path`` (its GPU version) to load on ``device``: ``path`` on a GPU, its CPU
    version (``path.cpu``) on the CPU. Strict: never the other device's file. Fails clearly when ``path`` itself ends
    with ``.cpu`` (the CPU version is named only by appending it) or when the version for the device is missing.
    Warns when a model with a GPU version runs on the CPU because --device auto found no GPU. ``model`` names the
    model in the messages."""
    if path.endswith(CPU_SUFFIX):
        raise ValueError(f'{model}: {path} ends with {CPU_SUFFIX!r}; name the GPU version of the model, the CPU '
                         f'version is that name with {CPU_SUFFIX!r} appended')
    gpu, cpu = path, cpu_model_path(path)
    if torch.device(device).type == 'cpu':
        if not os.path.isfile(cpu):
            raise FileNotFoundError(
                f'{model} has no CPU version ({cpu}): run it on a GPU, or deliver a CPU version (an export that runs '
                f'on both devices: a copy or a hard link of {os.path.basename(gpu)} named {os.path.basename(cpu)})')
        if _auto_on_cpu and os.path.isfile(gpu):
            logger.warning(f'{model} runs on the CPU although it has a GPU version: --device auto found no GPU '
                           f'(a service should run with --device cuda, which fails instead)')
        return cpu
    if not os.path.isfile(gpu):
        hint = f'; it has a CPU version ({os.path.basename(cpu)}): run it on the CPU' if os.path.isfile(cpu) else ''
        raise FileNotFoundError(f'{model} has no GPU version ({gpu}){hint}')
    return gpu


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
