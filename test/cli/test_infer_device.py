"""Device options and CPU worker scheduling in the benchmark's infer.py."""
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from pero_ocr.core.layout import PageLayout, RegionLayout, TextLine
from pero_ocr.layout_engines.layout_helpers import baseline_to_textline
from test.conftest import REPO_DIR
from test.synthetic import text_line
from test.tiny_models import write_ctc

INFER = os.path.join(REPO_DIR, 'benchmark', 'infer', 'infer.py')


def infer(tmp_path, *args):
    env = {**os.environ, 'PYTHONPATH': REPO_DIR, 'PERO_OCR_BENCHMARKS': str(tmp_path), 'PERO_OCR_MODELS': str(tmp_path),
           'PERO_OCR_EVALUATION': str(tmp_path)}
    return subprocess.run([sys.executable, INFER, '--registry', str(tmp_path / 'registry.yaml'), *args],
                          capture_output=True, text=True, timeout=300, env=env)


@pytest.mark.parametrize('args, message', [
    (['--device', 'cpu'], 'only in a free run'),
    (['--device', 'cpu', '--jobs', '2'], 'only in a free run'),
    (['--out', 'run', '--device', 'cpu', '--jobs', '0'], '--jobs must be at least 1'),
    (['--out', 'run', '--device', 'cpu', '--jobs', '2', '--decoder-jobs', '0'], '--decoder-jobs must be at least 1'),
    (['--out', 'run', '--device', 'cpu', '--decoder-device', 'cuda'], 'cannot use --claim-gpus or --decoder-device'),
    (['--out', 'run', '--device', 'cpu', '--claim-gpus', '1'], 'cannot use --claim-gpus or --decoder-device'),
    (['--device', 'cpu,cuda'], 'or cpu alone'),
    (['--device', 'auto'], 'or cpu alone'),
    (['--decoder-device', 'cpu'], 'the decoder units run on GPUs'),
    (['--out', 'run', '--cpu-threads', '6'], 'only with --device cpu'),
    (['--out', 'run', '--device', 'cpu', '--cpu-threads', '0'], 'at least 1'),
])
def test_refuses_incompatible_device_options(tmp_path, args, message):
    result = infer(tmp_path, *args)
    assert result.returncode != 0
    assert message in result.stderr, result.stderr


def test_help_offers_the_cpu():
    result = subprocess.run([sys.executable, INFER, '--help'], capture_output=True, text=True, timeout=300,
                            env={**os.environ, 'PYTHONPATH': REPO_DIR})
    assert result.returncode == 0, result.stderr
    assert 'cuda|cuda:N[,cuda:M...]|cpu' in result.stdout


def test_cpu_threads_limit_torch_numpy_and_opencv(tmp_path):
    """--cpu-threads restarts the script with the thread variables set (torch and numpy read them when they load), then
    sets torch's and opencv's threads, and says so before the run goes on (here it stops: there is no registry)."""
    env = {**os.environ, 'PYTHONPATH': REPO_DIR, 'PERO_OCR_BENCHMARKS': str(tmp_path), 'PERO_OCR_MODELS': str(tmp_path)}
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env.pop(variable, None)
    result = subprocess.run([sys.executable, INFER, '--registry', str(tmp_path / 'registry.yaml'), '--out',
                             str(tmp_path / 'run'), '--device', 'cpu', '--cpu-threads', '2'],
                            capture_output=True, text=True, timeout=300, env=env)
    assert ('--cpu-threads 2: torch on 2 threads, opencv on 2, OMP_NUM_THREADS=2, MKL_NUM_THREADS=2, '
            'OPENBLAS_NUM_THREADS=2') in result.stderr, result.stderr


@pytest.mark.slow
def test_parallel_cpu_inference_matches_single_job(tmp_path):
    """CPU children inherit thread limits, consume their dependencies and produce the same text as one job."""
    data = tmp_path / 'example'
    (data / 'images').mkdir(parents=True)
    (data / 'page_xml').mkdir()
    image = np.zeros((120, 200, 3), dtype=np.uint8)
    line_image = text_line('abc')
    width = line_image.shape[1]
    image[30:70, 20:20 + width] = line_image
    assert cv2.imwrite(str(data / 'images/page.png'), image)
    page = PageLayout(id='page', page_size=image.shape[:2])
    region = RegionLayout('region', np.array([[0, 0], [199, 0], [199, 119], [0, 119]]))
    baseline = np.array([[20, 60], [20 + width, 60]])
    heights = [30, 10]
    region.lines.append(TextLine(id='line', baseline=baseline, heights=heights,
                                 polygon=baseline_to_textline(baseline, heights)))
    page.regions.append(region)
    page.to_pagexml(str(data / 'page_xml/page.xml'))

    configs = {
        'LAYOUT_PARSER/whole': '[LAYOUT_PARSER_1]\nMETHOD = REGION_WHOLE_PAGE\n',
        'LINE_CROPPER/cropper': '[LINE_CROPPER]\nINTERP = 2\nLINE_SCALE = 1\nLINE_HEIGHT = 40\n',
        'OCR/ctc': '[OCR]\nMETHOD = pytorch_ocr\nOCR_JSON = ./ocr_engine.json\n',
        'DECODER/greedy': '[DECODER]\nTYPE = GREEDY\n',
    }
    for engine, config in configs.items():
        folder = tmp_path / engine
        folder.mkdir(parents=True)
        (folder / 'config.ini').write_text(config)
    write_ctc(str(tmp_path / 'OCR/ctc'))
    (tmp_path / 'registry.yaml').write_text(
        'BENCHMARK: example\nLAYOUT_PARSER: [whole]\nLINE_CROPPER: [cropper]\n'
        'OCR:\n  ctc:\n    LINE_CROPPER: cropper\nDECODER:\n  greedy:\n    OCR: ctc\n')

    args = ('--device', 'cpu', '--cpu-threads', '1', '--crop-workers', '1', '--stagger', '0', '--min-free-gb', '0')
    for mode, jobs in [('parallel', '2'), ('single', '1')]:
        result = infer(tmp_path, *args, '--jobs', jobs, '--decoder-jobs', '1', '--out', str(tmp_path / mode))
        assert result.returncode == 0, result.stderr

    parallel = tmp_path / 'parallel/example'
    single = tmp_path / 'single/example'
    for unit in ('OCR/ctc@cropper', 'DECODER/greedy@ctc@cropper'):
        output = (parallel / unit / 'lines/page.tsv').read_text()
        assert '\tabc\n' in output
        assert output == (single / unit / 'lines/page.tsv').read_text()
    assert (parallel / 'LAYOUT_PARSER/whole/page_xml/page.xml').is_file()
    assert json.loads((parallel / 'environment.json').read_text())['gpu'] is None
    logs = list((parallel / 'logs').glob('*.log'))
    assert len(logs) == 3
    for log in logs:
        content = log.read_text()
        assert '--device cpu' in content
        assert 'torch on 1 threads, opencv on 1' in content
