"""pero_ocr.device: how the torch device is chosen (resolve_device) and the scripts' options for it
(add_device_arguments). The GPU cases run on any machine: torch's view of the GPUs is replaced."""
import argparse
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


def test_choose_devices_gives_the_devices_or_the_default():
    two = dev.parse_devices('cuda:0,cuda:1')
    assert dev.choose_devices(two) == two
    assert dev.choose_devices() == [dev.DeviceSpec()]
    assert dev.choose_devices(default=dev.DeviceSpec(dev.DeviceChoice.CUDA)) == [dev.DeviceSpec(dev.DeviceChoice.CUDA)]


def test_choose_devices_claims_n_gpus(fake_safe_gpu):
    assert dev.choose_devices(claim=3) == dev.parse_devices('cuda:0,cuda:1,cuda:2') and fake_safe_gpu == [True]


@pytest.mark.parametrize('spec', ['auto', 'cpu', 'cuda', 'cuda:0'])
def test_claiming_with_a_device_is_refused(fake_safe_gpu, spec):
    with pytest.raises(ValueError, match='not together'):
        dev.choose_devices(dev.parse_devices(spec), claim=1)
    assert fake_safe_gpu == []


def parse(*argv):
    return dev.add_device_arguments(argparse.ArgumentParser()).parse_args(list(argv))


def test_the_options_default_to_auto_without_a_claim(gpus):
    gpus(0)
    args = parse()
    assert (args.device, args.claim_gpu) == (None, False)
    assert dev.device_from_arguments(args) == torch.device('cpu')


def test_the_options_reach_resolve_device(gpus, fake_safe_gpu):
    gpus(2)
    assert dev.device_from_arguments(parse('--device', 'cuda:1')) == torch.device('cuda:1')
    assert dev.device_from_arguments(parse('--claim-gpu')) == torch.device('cuda:0') and fake_safe_gpu == [True]


def test_the_scripts_run_on_one_device(gpus):
    gpus(2)
    with pytest.raises(ValueError, match='one device only'):
        dev.device_from_arguments(parse('--device', 'cuda:0,cuda:1'))


def test_the_scripts_refuse_claiming_with_a_device(gpus, fake_safe_gpu):
    gpus(1)
    with pytest.raises(ValueError, match='not together'):
        dev.device_from_arguments(parse('--device', 'cpu', '--claim-gpu'))


def test_an_unknown_device_option_fails_while_parsing(capsys):
    with pytest.raises(SystemExit):
        parse('--device', 'gpu')
    assert "unknown device 'gpu'" in capsys.readouterr().err


@pytest.mark.parametrize('argv', [['--gpu-id', '0'], ['--set-gpu']])
def test_the_old_options_are_gone(argv):
    with pytest.raises(SystemExit):
        parse(*argv)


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
