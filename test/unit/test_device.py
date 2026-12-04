"""pero_ocr.device: how the torch devices are chosen, for any number of them (parse_devices, claim_gpus,
resolve_device, cuda_visible_value). The GPU cases run on any machine: torch's view of the GPUs is replaced. The
scripts' options, which allow one device, are tested in test/cli/test_device_options.py."""
import sys
import types

import pytest
import torch

from pero_ocr import device as dev


@pytest.fixture
def gpus(monkeypatch):
    """Pretend torch sees ``n`` GPUs."""
    def set_gpus(n):
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: n > 0)
        monkeypatch.setattr(torch.cuda, 'device_count', lambda: n)
        monkeypatch.setattr(torch.cuda, 'get_device_name', lambda d=None: 'fake GPU')
    return set_gpus


def test_auto_takes_the_gpu_when_there_is_one(gpus):
    gpus(2)
    assert dev.resolve_device() == torch.device('cuda')


def test_auto_falls_back_to_the_cpu(gpus):
    gpus(0)
    assert dev.resolve_device('auto') == torch.device('cpu')


@pytest.mark.parametrize('spec', ['cpu', 'cuda', 'cuda:1'])
def test_explicit_devices_are_torch_devices(gpus, spec):
    gpus(2)
    assert dev.resolve_device(spec) == torch.device(spec)


@pytest.mark.parametrize('spec', ['cuda', 'cuda:0'])
def test_an_explicit_gpu_without_a_gpu_fails(gpus, spec):
    gpus(0)
    with pytest.raises(RuntimeError, match='no GPU'):
        dev.resolve_device(spec)


def test_a_gpu_number_beyond_the_visible_ones_fails(gpus):
    gpus(2)
    with pytest.raises(RuntimeError, match='only 2 GPU'):
        dev.resolve_device('cuda:2')


def test_enum_members_and_specs_are_accepted_like_their_strings(gpus):
    gpus(2)
    assert dev.resolve_device(dev.DeviceChoice.CPU) == torch.device('cpu')
    assert dev.resolve_device(dev.DeviceChoice.AUTO) == torch.device('cuda')
    assert dev.resolve_device(dev.DeviceSpec(dev.DeviceChoice.CUDA, 1)) == torch.device('cuda:1')


@pytest.mark.parametrize('text, spec', [('auto', dev.DeviceSpec()),
                                        ('cpu', dev.DeviceSpec(dev.DeviceChoice.CPU)),
                                        ('cuda', dev.DeviceSpec(dev.DeviceChoice.CUDA)),
                                        ('cuda:3', dev.DeviceSpec(dev.DeviceChoice.CUDA, 3))])
def test_device_strings_parse_and_print_back(text, spec):
    assert dev.DeviceSpec.parse(text) == spec
    assert str(spec) == text


def test_a_gpu_number_goes_only_with_cuda():
    with pytest.raises(ValueError, match='GPU number'):
        dev.DeviceSpec(dev.DeviceChoice.CPU, 0)


@pytest.mark.parametrize('spec', ['gpu', 'cuda:x', 'cuda:', 'cuda:-1', 'cuda1', 'cpu:0', 'auto:0', 'mps-or-what'])
def test_unknown_devices_fail(spec):
    with pytest.raises(ValueError, match='unknown device'):
        dev.resolve_device(spec)


@pytest.fixture
def fake_safe_gpu(monkeypatch):
    claims = []
    module = types.ModuleType('safe_gpu.safe_gpu')

    def claim_gpus(nb_gpus=1, logger=None):
        claims.append(True)
        module.gpu_owner = types.SimpleNamespace(devices_taken=list(range(3, 3 + nb_gpus)))
    module.claim_gpus = claim_gpus
    package = types.ModuleType('safe_gpu')
    package.safe_gpu = module
    monkeypatch.setitem(sys.modules, 'safe_gpu', package)
    monkeypatch.setitem(sys.modules, 'safe_gpu.safe_gpu', module)
    return claims


def test_claim_gpus_returns_the_claimed_gpus_as_this_process_sees_them(fake_safe_gpu):
    assert dev.claim_gpus(2) == [dev.DeviceSpec(dev.DeviceChoice.CUDA, 0), dev.DeviceSpec(dev.DeviceChoice.CUDA, 1)]
    assert fake_safe_gpu == [True]


def test_claim_gpus_without_safe_gpu_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, 'safe_gpu', None)  # import fails as if it were not installed
    with pytest.raises(RuntimeError, match=r'pero-ocr\[safe-gpu\]'):
        dev.claim_gpus(1)


def test_device_lists_parse():
    assert dev.parse_devices('cuda:0, cuda:2') == [dev.DeviceSpec(dev.DeviceChoice.CUDA, 0),
                                                   dev.DeviceSpec(dev.DeviceChoice.CUDA, 2)]
    with pytest.raises(ValueError, match='twice'):
        dev.parse_devices('cuda:1,cuda:1')
    with pytest.raises(ValueError, match='unknown device'):
        dev.parse_devices('cuda:0,gpu')


def test_a_child_sees_the_gpu_counted_among_the_visible_ones(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: pytest.fail('CUDA started in the parent'))
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    assert dev.cuda_visible_value(dev.DeviceSpec.parse('cuda:2')) == '2'
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '5,7')
    assert dev.cuda_visible_value(dev.DeviceSpec.parse('cuda')) == '5'
    assert dev.cuda_visible_value(dev.DeviceSpec.parse('cuda:1')) == '7'
    with pytest.raises(RuntimeError, match='only 2 GPU'):
        dev.cuda_visible_value(dev.DeviceSpec.parse('cuda:2'))
    with pytest.raises(ValueError, match='not a GPU'):
        dev.cuda_visible_value(dev.DeviceSpec.parse('cpu'))


# --- the file of a model for a device (model_path) ----------------------------------------------------------------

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
    assert dev.model_path(path, torch.device('cuda:1')) == path
    assert dev.model_path(path, torch.device('cpu')) == path + '.cpu'


def test_the_cpu_never_runs_the_gpu_version(versions):
    path = versions('gpu')
    with pytest.raises(FileNotFoundError, match=r'my model has no CPU version .*model\.pt\.cpu.*copy or a hard link'):
        dev.model_path(path, torch.device('cpu'), model='my model')


def test_a_gpu_never_runs_the_cpu_version(versions):
    path = versions('cpu')
    with pytest.raises(FileNotFoundError, match=r'has no GPU version .*it has a CPU version'):
        dev.model_path(path, torch.device('cuda'))


def test_a_path_naming_the_cpu_version_is_refused(versions):
    path = versions('gpu', 'cpu')
    for device in (torch.device('cpu'), torch.device('cuda')):
        with pytest.raises(ValueError, match="ends with '.cpu'"):
            dev.model_path(path + '.cpu', device)


def test_auto_on_the_cpu_warns_for_a_model_with_a_gpu_version(versions, gpus, caplog):
    path = versions('gpu', 'cpu')
    gpus(0)
    with caplog.at_level('WARNING', logger='pero_ocr.device'):
        dev.model_path(path, dev.resolve_device('auto'))
    assert 'runs on the CPU although it has a GPU version' in caplog.text and '--device cuda' in caplog.text


@pytest.mark.parametrize('which, device', [(('cpu',), 'auto'), (('gpu', 'cpu'), 'cpu')])
def test_no_warning_without_a_gpu_version_or_for_an_explicit_cpu(versions, gpus, caplog, which, device):
    path = versions(*which)
    gpus(0)
    with caplog.at_level('WARNING', logger='pero_ocr.device'):
        dev.model_path(path, dev.resolve_device(device))
    assert 'GPU version' not in caplog.text
