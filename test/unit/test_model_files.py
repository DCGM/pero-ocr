"""pero_ocr.model_files: which file of a model is loaded on a device (model_path): each device its own version, never
the other's, a clear error for a missing one, the '.cpu' guard, and the warning when --device auto ends on the CPU."""
import pytest
import torch

from pero_ocr import device as dev
from pero_ocr.model_files import model_path


@pytest.fixture
def gpus(monkeypatch):
    """Pretend torch sees ``n`` GPUs."""
    def set_gpus(n):
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: n > 0)
        monkeypatch.setattr(torch.cuda, 'device_count', lambda: n)
        monkeypatch.setattr(torch.cuda, 'get_device_name', lambda d=None: 'fake GPU')
    return set_gpus


@pytest.fixture
def versions(tmp_path):
    """A model folder; ``versions('gpu', 'cpu')`` writes those versions of model.pt and returns its GPU path."""
    def write(*which):
        for kind in which:
            (tmp_path / ('model.pt' if kind == 'gpu' else 'model.pt.cpu')).write_bytes(b'x')
        return str(tmp_path / 'model.pt')
    return write


def test_each_device_loads_its_own_version(versions):
    path = versions('gpu', 'cpu')
    assert model_path(path, torch.device('cuda:1')) == path
    assert model_path(path, torch.device('cpu')) == path + '.cpu'


def test_the_cpu_never_runs_the_gpu_version(versions):
    path = versions('gpu')
    with pytest.raises(FileNotFoundError, match=r'my model has no CPU version .*model\.pt\.cpu.*copy or a hard link'):
        model_path(path, torch.device('cpu'), model='my model')


def test_a_gpu_never_runs_the_cpu_version(versions):
    path = versions('cpu')
    with pytest.raises(FileNotFoundError, match=r'has no GPU version .*it has a CPU version'):
        model_path(path, torch.device('cuda'))


def test_a_path_naming_the_cpu_version_is_refused(versions):
    path = versions('gpu', 'cpu')
    for device in (torch.device('cpu'), torch.device('cuda')):
        with pytest.raises(ValueError, match="ends with '.cpu'"):
            model_path(path + '.cpu', device)


def test_auto_on_the_cpu_warns_for_a_model_with_a_gpu_version(versions, gpus, caplog):
    path = versions('gpu', 'cpu')
    gpus(0)
    with caplog.at_level('WARNING', logger='pero_ocr.model_files'):
        model_path(path, dev.resolve_device('auto'))
    assert 'runs on the CPU although it has a GPU version' in caplog.text and '--device cuda' in caplog.text


@pytest.mark.parametrize('which, device', [(('cpu',), 'auto'), (('gpu', 'cpu'), 'cpu')])
def test_no_warning_without_a_gpu_version_or_for_an_explicit_cpu(versions, gpus, caplog, which, device):
    path = versions(*which)
    gpus(0)
    with caplog.at_level('WARNING', logger='pero_ocr.model_files'):
        model_path(path, dev.resolve_device(device))
    assert 'GPU version' not in caplog.text
