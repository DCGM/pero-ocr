"""user_scripts/export_music.py: the music of one PAGE XML into one folder (-o), in the formats -M and -m ask for,
named by the file name of the PAGE XML."""
import os
import subprocess
import sys

import pytest

from test.conftest import REPO_DIR
from test.io.reference_layout import build_pianoform_layout

EXPORT_MUSIC = os.path.join(REPO_DIR, 'user_scripts', 'export_music.py')


@pytest.mark.parametrize('flags, files', [
    (['-M', '-m'], ['score.1.pianoform.mid', 'score.1.pianoform.musicxml']),
    (['-M'], ['score.1.pianoform.musicxml']),
], ids=['both', 'musicxml'])
def test_the_formats_asked_for_into_one_folder(tmp_path, flags, files):
    xml_path = str(tmp_path / 'score.1.xml')
    build_pianoform_layout().to_pagexml(xml_path)
    result = subprocess.run([sys.executable, EXPORT_MUSIC, '-i', xml_path, '-o', str(tmp_path / 'out'), *flags],
                            capture_output=True, text=True, timeout=300, env={**os.environ, 'PYTHONPATH': REPO_DIR})
    assert result.returncode == 0, result.stderr
    assert sorted(os.listdir(tmp_path / 'out')) == files
