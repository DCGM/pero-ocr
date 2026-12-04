"""The device options of the benchmark's infer.py: GPUs, or the CPU alone in a free run (--device cpu), which runs
every unit one at a time in its process and takes no other device or parallelism option."""
import os
import subprocess
import sys

import pytest

from test.conftest import REPO_DIR

INFER = os.path.join(REPO_DIR, 'benchmark', 'infer', 'infer.py')


def infer(tmp_path, *args):
    env = {**os.environ, 'PYTHONPATH': REPO_DIR, 'PERO_OCR_BENCHMARKS': str(tmp_path), 'PERO_OCR_MODELS': str(tmp_path),
           'PERO_OCR_EVALUATION': str(tmp_path)}
    return subprocess.run([sys.executable, INFER, '--registry', str(tmp_path / 'registry.yaml'), *args],
                          capture_output=True, text=True, timeout=300, env=env)


@pytest.mark.parametrize('args, message', [
    (['--device', 'cpu'], 'only in a free run'),
    (['--device', 'cpu', '--jobs', '2'], 'only in a free run'),
    (['--out', 'run', '--device', 'cpu', '--jobs', '2'], 'one at a time on the CPU'),
    (['--out', 'run', '--device', 'cpu', '--decoder-device', 'cuda'], 'one at a time on the CPU'),
    (['--out', 'run', '--device', 'cpu', '--claim-gpus', '1'], 'one at a time on the CPU'),
    (['--device', 'cpu,cuda'], 'or cpu alone'),
    (['--device', 'auto'], 'or cpu alone'),
    (['--decoder-device', 'cpu'], 'the decoder units run on GPUs'),
])
def test_refuses_a_cpu_run_that_is_not_a_free_single_job_run(tmp_path, args, message):
    result = infer(tmp_path, *args)
    assert result.returncode != 0
    assert message in result.stderr, result.stderr


def test_help_offers_the_cpu():
    result = subprocess.run([sys.executable, INFER, '--help'], capture_output=True, text=True, timeout=300,
                            env={**os.environ, 'PYTHONPATH': REPO_DIR})
    assert result.returncode == 0, result.stderr
    assert 'cuda|cuda:N[,cuda:M...]|cpu' in result.stdout
