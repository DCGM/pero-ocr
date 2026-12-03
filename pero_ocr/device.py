"""How pero-ocr chooses the torch device it runs on: one definition for the library (PageParser's default) and the
command-line scripts (parse_folder.py, select_embed_id.py), which take the same options from add_device_arguments().

- ``auto`` (the default): the first visible GPU, otherwise the CPU.
- ``cpu``, ``cuda`` (the first visible GPU), ``cuda:N`` (GPU N): torch's device strings; GPUs are numbered as torch
  sees them, so CUDA_VISIBLE_DEVICES applies. An explicit choice that cannot be met fails; only ``auto`` falls back to
  the CPU.
- ``claim_gpu``: claim a GPU that no process uses with safe-gpu (``pip install pero-ocr[safe-gpu]``), for machines
  shared with other jobs; safe-gpu then restricts CUDA_VISIBLE_DEVICES to the claimed GPU for the rest of the process.
"""
import logging

import torch

logger = logging.getLogger(__name__)

AUTO = 'auto'


def resolve_device(device: str = AUTO, claim_gpu: bool = False) -> torch.device:
    """The torch device for ``device`` (auto, cpu, cuda, cuda:N), claiming a free GPU first with ``claim_gpu``."""
    device = device or AUTO
    if claim_gpu:
        if device != AUTO:
            raise ValueError(f'claiming a free GPU chooses the GPU itself: not together with the device {device!r}')
        _claim_gpu()
        device = 'cuda'
    if device == AUTO:
        chosen = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    elif device == 'cpu':
        chosen = torch.device('cpu')
    elif device == 'cuda' or device.startswith('cuda:'):
        try:
            chosen = torch.device(device)
        except RuntimeError:
            raise ValueError(f'unknown device {device!r}: use auto, cpu, cuda or cuda:N') from None
        if not torch.cuda.is_available():
            raise RuntimeError(f'device {device!r}: no GPU is available (torch {torch.__version__}, '
                               f'CUDA {torch.version.cuda})')
        if chosen.index is not None and chosen.index >= torch.cuda.device_count():
            raise RuntimeError(f'device {device!r}: only {torch.cuda.device_count()} GPU(s) visible')
    else:
        raise ValueError(f'unknown device {device!r}: use auto, cpu, cuda or cuda:N')
    logger.info(f'device: {chosen}' + (f' ({torch.cuda.get_device_name(chosen)})' if chosen.type == 'cuda' else ''))
    return chosen


def _claim_gpu():
    try:
        from safe_gpu import safe_gpu
    except ImportError:
        raise RuntimeError('claiming a free GPU needs safe-gpu: pip install "pero-ocr[safe-gpu]"') from None
    safe_gpu.claim_gpus(logger=logger)


def add_device_arguments(parser):
    """The device options of the command-line scripts: --device and --claim-gpu (see resolve_device)."""
    parser.add_argument('--device', default=AUTO,
                        help='auto (default: the first visible GPU, otherwise the CPU), cpu, cuda (the first visible '
                             'GPU) or cuda:N (GPU N); GPUs as CUDA_VISIBLE_DEVICES shows them')
    parser.add_argument('--claim-gpu', action='store_true',
                        help='claim a GPU that no process uses (safe-gpu: pip install "pero-ocr[safe-gpu]") and run '
                             'on it; not together with --device')
    return parser


def device_from_arguments(args) -> torch.device:
    """resolve_device() for the parsed options of add_device_arguments()."""
    return resolve_device(args.device, args.claim_gpu)
