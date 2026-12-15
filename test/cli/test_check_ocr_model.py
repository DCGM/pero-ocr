"""user_scripts/check_ocr_model.py (check-ocr-model) with the tiny OCR models on the CPU: a model pero-ocr can run
passes, each way a delivered model can break pero-ocr fails, and given line images it reports the CER."""
import json
import os
import subprocess
import sys

import cv2
import pytest
import torch

from test import tiny_models
from test.conftest import REPO_DIR
from test.synthetic import text_line
from user_scripts.check_ocr_model import check, fixed_devices

SCRIPT = os.path.join(REPO_DIR, 'user_scripts', 'check_ocr_model.py')
LINES = {'l1.png': 'bad cab', 'l2.png': 'dab', 'l3.png': 'cd'}


def run(json_path, capsys, **kwargs):
    ok = check(json_path, device='cpu', **kwargs)
    return ok, capsys.readouterr().out


def edit_json(json_path, **changes):
    with open(json_path, encoding='utf8') as f:
        config = json.load(f)
    for key, value in changes.items():
        if value is None:
            del config[key]
        else:
            config[key] = value
    with open(json_path, 'w', encoding='utf8') as f:
        json.dump(config, f, ensure_ascii=False)


@pytest.fixture
def lines(tmp_path):
    folder = tmp_path / 'lines'
    folder.mkdir()
    for name, text in LINES.items():
        cv2.imwrite(str(folder / name), text_line(text))
    listing = tmp_path / 'lines.txt'
    listing.write_text(''.join(f'{name} {text}\n' for name, text in LINES.items()), encoding='utf8')
    return str(listing), str(folder)


def test_a_ctc_model_passes(tmp_path, capsys):
    ok, out = run(tiny_models.write_ctc(str(tmp_path / 'ctc')), capsys)
    assert ok, out
    assert 'FAIL' not in out and 'WARN' not in out
    assert 'model(x) returns [lines, 7, width / 4]' in out
    assert out.rstrip().endswith('OK: pero-ocr can run this model')


def test_a_transformer_passes(tmp_path, capsys):
    ok, out = run(tiny_models.write_transformer(str(tmp_path / 'tr')), capsys, method='transformer')
    assert ok, out
    assert 'FAIL' not in out and 'WARN' not in out
    assert 'encode, adapt and decode_step return [lines, 8]' in out


def test_a_transformer_of_tokens_passes(tmp_path, capsys):
    """The json keys of a model of tokens (music in LMX) are known, and decode_step gets its prefix tokens first."""
    json_path = tiny_models.write_transformer(str(tmp_path / 'tr'), extra={
        'token_separator': ' ', 'prefix_tokens': ['d'], 'max_decoded_seq_length': 300, 'confidence_quantile': 0.01})
    ok, out = run(json_path, capsys, method='transformer')
    assert ok, out
    assert 'FAIL' not in out and 'WARN' not in out


def test_cer_on_line_images(tmp_path, capsys, lines):
    listing, folder = lines
    ok, out = run(tiny_models.write_ctc(str(tmp_path / 'ctc')), capsys, lines_path=listing, images_dir=folder)
    assert ok, out
    assert 'every line reads the same alone and in a batch' in out
    assert 'CER 0.00 % on 3 lines (12 characters)' in out


def test_cer_above_the_limit_fails(tmp_path, capsys, lines):
    listing, folder = lines
    with open(listing, 'a', encoding='utf8') as f:
        f.write('l3.png ab\n')  # the image shows "cd": 2 errors
    ok, out = run(tiny_models.write_ctc(str(tmp_path / 'ctc')), capsys, lines_path=listing, images_dir=folder,
                  max_cer=5.0)
    assert not ok
    assert 'CER 14.29 % on 4 lines (14 characters), above --max-cer 5.0 %' in out
    assert "read  'cd'" in out and "text  'ab'" in out


def test_line_images_of_another_height_fail(tmp_path, capsys, lines):
    listing, folder = lines
    cv2.imwrite(os.path.join(folder, 'l1.png'), text_line('bad cab', height=32))
    ok, out = run(tiny_models.write_ctc(str(tmp_path / 'ctc')), capsys, lines_path=listing, images_dir=folder)
    assert not ok
    assert 'l1.png is 32 px high, the model reads 40 px' in out


def test_a_device_asked_for_without_its_version_fails(tmp_path, capsys):
    json_path = tiny_models.write_ctc(str(tmp_path / 'ctc'))
    os.remove(os.path.join(tmp_path, 'ctc', 'model.pt.cpu'))
    ok, out = run(json_path, capsys)  # device='cpu'
    assert not ok
    assert 'WARN  files: no CPU version (model.pt.cpu): the model runs only on a GPU' in out
    assert 'FAIL  cpu: the model has no CPU version (model.pt.cpu), so it cannot run there' in out


def test_a_gpu_only_model_without_a_gpu_checks_nothing(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr('torch.cuda.is_available', lambda: False)
    json_path = tiny_models.write_ctc(str(tmp_path / 'ctc'))
    os.remove(os.path.join(tmp_path, 'ctc', 'model.pt.cpu'))
    ok = check(json_path)  # the default devices: the CPU here
    out = capsys.readouterr().out
    assert not ok
    assert 'WARN  files: no CPU version' in out and 'FAIL  nothing checked' in out


def test_a_cpu_only_model_passes_with_a_warning(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr('torch.cuda.is_available', lambda: False)
    json_path = tiny_models.write_ctc(str(tmp_path / 'ctc'))
    os.remove(os.path.join(tmp_path, 'ctc', 'model.pt'))
    ok = check(json_path)
    out = capsys.readouterr().out
    assert ok, out
    assert 'WARN  files: no GPU version (model.pt): the model runs only on the CPU' in out
    assert 'cpu: loaded model.pt.cpu' in out


def test_a_model_without_any_version_fails(tmp_path, capsys):
    json_path = tiny_models.write_ctc(str(tmp_path / 'ctc'))
    for name in ('model.pt', 'model.pt.cpu'):
        os.remove(os.path.join(tmp_path, 'ctc', name))
    ok, out = run(json_path, capsys)
    assert not ok and 'FAIL  files: neither model.pt (GPU version) nor model.pt.cpu (CPU version)' in out


def test_a_checkpoint_naming_the_cpu_version_fails(tmp_path, capsys):
    json_path = tiny_models.write_ctc(str(tmp_path / 'ctc'))
    edit_json(json_path, checkpoint='./model.pt.cpu')
    ok, out = run(json_path, capsys)
    assert not ok and "FAIL  json: checkpoint './model.pt.cpu' ends with '.cpu'" in out


class TracedLSTM(torch.nn.Module):
    """A CTC network with an nn.LSTM: traced, it writes the device of the trace into the code of its initial states."""

    def __init__(self, n_outputs):
        super().__init__()
        self.lstm = torch.nn.LSTM(3, 4, bidirectional=True)
        self.out = torch.nn.Linear(8, n_outputs)

    def forward(self, x):
        frames = torch.nn.functional.avg_pool1d(x.mean(2), 4, 4).permute(2, 0, 1)
        return self.out(self.lstm(frames)[0]).permute(1, 2, 0)


class DeviceString(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.zeros(1, device='cuda:1')


class ToString(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.to('cuda')


class CudaCall(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.cuda()


class CpuCall(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.cpu()


class DeviceIndex(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.ones(1, device=torch.device('cuda', 0))


class FollowsTheInput(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.zeros(1, device=x.device) + torch.zeros_like(x)


@pytest.mark.parametrize('module, fixed', [(DeviceString, {'cuda:1': 1}), (ToString, {'cuda': 1}),
                                           (CudaCall, {'cuda': 1}), (CpuCall, {'cpu': 1}),
                                           (DeviceIndex, {'cuda:0': 1}), (FollowsTheInput, {})])
def test_every_form_of_a_fixed_device_is_found(tmp_path, module, fixed):
    """Scripted, each way of fixing a device ends up in the code; following the input does not."""
    path = str(tmp_path / 'model.pt')
    torch.jit.script(module().eval()).save(path)
    assert dict(fixed_devices(path)) == fixed


def test_tracing_fixes_the_device_of_the_tensors_it_creates(tmp_path):
    class Creates(torch.nn.Module):
        def forward(self, x):
            return x + torch.zeros(x.shape[0], 1, 1, 1)
    path = str(tmp_path / 'model.pt')
    torch.jit.trace(Creates().eval(), torch.rand(2, 3, 4, 5)).save(path)
    assert dict(fixed_devices(path)) == {'cpu': 1}


def test_a_model_whose_code_fixes_the_device_fails(tmp_path, capsys):
    json_path = tiny_models.write_ctc(str(tmp_path / 'ctc'))
    traced = torch.jit.trace(TracedLSTM(len(tiny_models.CHARACTERS) + 1).eval(), torch.rand(2, 3, 40, 64))
    for name in ('model.pt', 'model.pt.cpu'):
        traced.save(str(tmp_path / 'ctc' / name))
    ok, out = run(json_path, capsys)
    assert not ok
    assert 'FAIL  files: model.pt fixes the device in its code: cpu (' in out
    assert 'it fails on every GPU' in out
    assert 'PASS  files: model.pt.cpu follows the device it runs on' in out  # pero-ocr runs it on the CPU only
    assert 'cpu: loaded model.pt.cpu' in out  # still checked further: it does run on the CPU


def test_more_characters_than_the_model_outputs_fails(tmp_path, capsys):
    json_path = tiny_models.write_ctc(str(tmp_path / 'ctc'))
    edit_json(json_path, characters=tiny_models.CHARACTERS + ['e'])
    ok, out = run(json_path, capsys)
    assert not ok
    assert 'pero-ocr needs (2, 8, 48)' in out


def test_other_subsampling_than_4_fails(tmp_path, capsys):
    ok, out = run(tiny_models.write_ctc(str(tmp_path / 'ctc'), subsampling=8), capsys)
    assert not ok
    assert 'returns (2, 7, 24), pero-ocr needs (2, 7, 48)' in out


def test_transformer_with_too_few_outputs_fails(tmp_path, capsys):
    json_path = tiny_models.write_transformer(str(tmp_path / 'tr'))
    edit_json(json_path, characters=tiny_models.CHARACTERS + ['e'])
    ok, out = run(json_path, capsys, method='transformer')
    assert not ok
    assert 'decode_step returns (2, 8), pero-ocr needs (2, 9)' in out


def test_the_ctc_blank_among_the_characters_fails(tmp_path, capsys):
    json_path = tiny_models.write_ctc(str(tmp_path / 'ctc'))
    edit_json(json_path, characters=tiny_models.CHARACTERS[:-1] + ['​'])
    ok, out = run(json_path, capsys)
    assert not ok
    assert 'characters contain U+200B' in out


def test_missing_key_fails_before_loading(tmp_path, capsys):
    json_path = tiny_models.write_ctc(str(tmp_path / 'ctc'))
    edit_json(json_path, line_px_height=None)
    ok, out = run(json_path, capsys)
    assert not ok
    assert 'json: missing line_px_height' in out
    assert 'loaded' not in out


def test_unknown_key_warns(tmp_path, capsys):
    json_path = tiny_models.write_ctc(str(tmp_path / 'ctc'))
    edit_json(json_path, line_px_heigth=40)
    ok, out = run(json_path, capsys)
    assert ok
    assert 'WARN  json: keys pero-ocr does not read: line_px_heigth' in out


def test_exported_as_a_string_warns(tmp_path, capsys):
    json_path = tiny_models.write_transformer(str(tmp_path / 'tr'))
    edit_json(json_path, exported='true')
    ok, out = run(json_path, capsys, method='transformer')
    assert ok
    assert "WARN  json: exported is the string 'true'" in out


def test_a_device_that_is_not_there_fails(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr('torch.cuda.is_available', lambda: False)
    ok = check(tiny_models.write_ctc(str(tmp_path / 'ctc')), device='cpu,cuda')
    out = capsys.readouterr().out
    assert not ok
    assert "FAIL  device 'cuda': no GPU is available" in out
    assert 'cpu: loaded model.pt.cpu' in out  # the devices that are there are still checked


def test_by_default_without_a_gpu_only_the_cpu_is_checked(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr('torch.cuda.is_available', lambda: False)
    ok = check(tiny_models.write_ctc(str(tmp_path / 'ctc')))
    out = capsys.readouterr().out
    assert ok, out
    assert 'WARN  cuda: not checked, no GPU is available' in out


def test_claim_gpu_without_safe_gpu_fails_and_still_checks_the_cpu(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, 'safe_gpu', None)  # import fails as if it were not installed
    ok = check(tiny_models.write_ctc(str(tmp_path / 'ctc')), claim_gpu=True)
    out = capsys.readouterr().out
    assert not ok
    assert 'FAIL  claiming a GPU:' in out and 'pero-ocr[safe-gpu]' in out
    assert 'cpu: loaded model.pt.cpu' in out


def test_claim_gpu_with_a_device_is_refused_on_the_command_line(tmp_path):
    result = subprocess.run([sys.executable, SCRIPT, tiny_models.write_ctc(str(tmp_path / 'ctc')), '--device', 'cpu',
                             '--claim-gpu'], capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=REPO_DIR))
    assert result.returncode == 2 and '--claim-gpu or --device, not both' in result.stderr


def test_an_unknown_device_is_refused_on_the_command_line(tmp_path):
    result = subprocess.run([sys.executable, SCRIPT, tiny_models.write_ctc(str(tmp_path / 'ctc')), '--device', 'gpu'],
                            capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=REPO_DIR))
    assert result.returncode == 2 and "unknown device 'gpu'" in result.stderr


def test_command_line_exit_codes(tmp_path):
    good = tiny_models.write_ctc(str(tmp_path / 'good'))
    bad = tiny_models.write_ctc(str(tmp_path / 'bad'), subsampling=8)
    env = dict(os.environ, PYTHONPATH=REPO_DIR)
    for json_path, code in ((good, 0), (bad, 1)):
        result = subprocess.run([sys.executable, SCRIPT, json_path, '--device', 'cpu'], capture_output=True,
                                text=True, env=env)
        assert result.returncode == code, result.stdout + result.stderr
