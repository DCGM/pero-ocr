"""Where pero-ocr finds the files its configs name: a configured path resolved against the config (compose_path), then
the version of a model for the device it runs on (model_path): one rule for every model.

A model's GPU version is the file its config or json names (MODEL_PATH, LM, the OCR json's checkpoint), its CPU version
that name with ``.cpu`` appended. A model has the versions its author delivered (GPU only, CPU only or both); pero-ocr
loads only the one for the device it runs on and never tries the other, so a model without that version fails
clearly. An export that runs on both devices is delivered under both names (a copy or a hard link).

The one exception: YOLO models (LAYOUT_YOLO) are one file for both devices, since an ultralytics .pt checkpoint holds no
code and is always loaded on the CPU in float32 and then moved, so it runs on either device.
"""
import logging
import os
from os.path import isabs, join, normpath

from pero_ocr.utils.device import auto_fell_back_to_cpu

logger = logging.getLogger(__name__)

CPU_SUFFIX = '.cpu'  # the CPU version of a model: the name of its GPU version with this appended


def compose_path(file_path, reference_path):
    """``file_path`` resolved against ``reference_path`` (the folder of the config, or of the OCR json for its
    checkpoint) unless it is absolute; normalised (``a/./b`` -> ``a/b``), without following symlinks, so a model's
    CPU version (model_path) is looked for next to the name the config gives. The one place where pero-ocr
    resolves the paths of its configs."""
    if reference_path and not isabs(file_path):
        file_path = join(reference_path, file_path)
    return normpath(file_path)


def cpu_model_path(path: str) -> str:
    """The name of the CPU version of the model whose GPU version is ``path``."""
    return path + CPU_SUFFIX


def model_path(path: str, device, model: str = 'model') -> str:
    """The file of the model named ``path`` (its GPU version) to load on ``device``: ``path`` on a GPU, its CPU
    version (``path.cpu``) on the CPU. Strict: never the other device's file. Fails clearly when ``path`` itself ends
    with ``.cpu`` (the CPU version is named only by appending it) or when the version for the device is missing.
    Warns when a model with a GPU version runs on the CPU because --device auto found no GPU. ``model`` names the
    model in the messages."""
    if path.endswith(CPU_SUFFIX):
        raise ValueError(f'{model}: {path} ends with {CPU_SUFFIX!r}; name the GPU version of the model, the CPU '
                         f'version is that name with {CPU_SUFFIX!r} appended')
    gpu, cpu = path, cpu_model_path(path)
    if getattr(device, 'type', device) == 'cpu':  # a torch.device, or its string
        if not os.path.isfile(cpu):
            raise FileNotFoundError(
                f'{model} has no CPU version ({cpu}): run it on a GPU, or deliver a CPU version (an export that runs '
                f'on both devices: a copy or a hard link of {os.path.basename(gpu)} named {os.path.basename(cpu)})')
        if auto_fell_back_to_cpu() and os.path.isfile(gpu):
            logger.warning(f'{model} runs on the CPU although it has a GPU version: --device auto found no GPU '
                           f'(a service should run with --device cuda, which fails instead)')
        return cpu
    if not os.path.isfile(gpu):
        hint = f'; it has a CPU version ({os.path.basename(cpu)}): run it on the CPU' if os.path.isfile(cpu) else ''
        raise FileNotFoundError(f'{model} has no GPU version ({gpu}){hint}')
    return gpu
