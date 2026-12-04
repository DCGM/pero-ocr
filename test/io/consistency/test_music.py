"""The music export of piano systems must keep producing the committed golden MusicXML in
test/io/consistency/data/music. MIDI is not compared: music21 writes it differently from release to release."""
import pytest

from test.io.consistency.golden_io import check_dir_matches_table, check_golden_io, names_in


@pytest.mark.parametrize('name', names_in('music'))
def test_unchanged(name):
    check_golden_io(name)


def test_data_dir_matches_the_table():
    check_dir_matches_table('music')
