"""The device options of the command-line scripts (pero_ocr/utils/device.py, #98): parse_folder.py and select_embed_id.py
offer --device and --claim-gpu, reject the old --gpu-id and --set-gpu, and start without safe-gpu installed (it is
the optional extra pero-ocr[safe-gpu])."""
import os
import subprocess
import sys

import pytest

from test.conftest import REPO_DIR

SCRIPTS = {name: os.path.join(REPO_DIR, 'user_scripts', name) for name in ('parse_folder.py', 'select_embed_id.py')}

# runs a script as __main__ with safe_gpu made unimportable, as if it were not installed
WITHOUT_SAFE_GPU = ("import runpy, sys; sys.modules['safe_gpu'] = None; sys.argv = sys.argv[1:]; "
                    "runpy.run_path(sys.argv[0], run_name='__main__')")


def run_without_safe_gpu(script, *args):
    return subprocess.run([sys.executable, '-c', WITHOUT_SAFE_GPU, SCRIPTS[script], *args], capture_output=True,
                          text=True, timeout=300, env={**os.environ, 'PYTHONPATH': REPO_DIR})


@pytest.mark.parametrize('script', SCRIPTS)
def test_offers_the_device_options_without_safe_gpu(script):
    result = run_without_safe_gpu(script, '--help')
    assert result.returncode == 0, result.stderr
    assert '--device' in result.stdout and '--claim-gpu' in result.stdout


@pytest.mark.parametrize('script, old', [('parse_folder.py', ['--gpu-id', '0']), ('select_embed_id.py', ['--set-gpu'])])
def test_rejects_the_old_options(script, old):
    result = run_without_safe_gpu(script, '-c', 'config.ini', *old)
    assert result.returncode == 2 and 'unrecognized arguments' in result.stderr


def test_claim_gpu_without_safe_gpu_names_the_extra(tmp_path):
    config = tmp_path / 'config.ini'
    config.write_text('[PARSE_FOLDER]\n')
    result = run_without_safe_gpu('parse_folder.py', '-c', str(config), '--claim-gpu')
    assert result.returncode != 0 and 'pero-ocr[safe-gpu]' in result.stderr


@pytest.mark.parametrize('script', SCRIPTS)
@pytest.mark.parametrize('args, message', [(['--device', 'cuda:0,cuda:1'], 'runs on one device'),
                                           (['--device', 'cpu', '--claim-gpu'], '--claim-gpu or --device, not both'),
                                           (['--device', 'gpu'], "unknown device 'gpu'")])
def test_refuses_what_runs_on_more_or_other_than_one_device(script, args, message):
    result = run_without_safe_gpu(script, '-c', 'config.ini', *args)
    assert result.returncode == 2 and message in result.stderr
