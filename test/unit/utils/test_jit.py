"""The import fallback for installations where Numba cannot be imported."""
import os
import subprocess
import sys
from pathlib import Path


def test_jit_fallback_without_numba(tmp_path):
    (tmp_path / 'numba.py').write_text('raise ImportError("Numba unavailable")\n')
    repo_root = Path(__file__).resolve().parents[3]
    script = """
from pero_ocr.document_ocr.page_parser import PageParser
from pero_ocr.utils.jit import jit

def add(a, b):
    return a + b

assert jit(add) is add
assert jit()(add)(2, 3) == 5
assert jit(nopython=True)(add)(2, b=3) == 5
"""
    result = subprocess.run(
        [sys.executable, '-c', script],
        cwd=repo_root,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (tmp_path, repo_root)))),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
