"""The music export of piano systems (MusicPageExporter.export_page_layout in pero_ocr.music.music_exporter, with
lmx_systems_to_musicxml in pero_ocr.music.lmx_exporter): the pianoform regions of a page, read as LMX, become one
piano score, <page>.pianoform.musicxml and <page>.pianoform.mid. The exact MusicXML is checked against a golden file
in test/io/consistency."""
import logging
import os
import xml.etree.ElementTree as ET

from pero_ocr.music import music_exporter
from pero_ocr.music.music_exporter import MusicPageExporter
from test.io.reference_layout import build_pianoform_layout


def export(layout, directory, midi=True, musicxml=True):
    musicxml_folder = str(directory) if musicxml else None
    midi_folder = str(directory) if midi else None
    MusicPageExporter(musicxml_folder=musicxml_folder, midi_folder=midi_folder).export_page_layout(layout, 'page')
    return sorted(os.listdir(directory))


def measures(directory):
    return ET.parse(os.path.join(directory, 'page.pianoform.musicxml')).getroot().findall('part/measure')


def first_pitch(measure):
    pitch = measure.find('note/pitch')
    return pitch.findtext('step') + pitch.findtext('octave')


def test_the_systems_of_a_page_become_one_score(tmp_path):
    assert export(build_pianoform_layout(), tmp_path) == ['page.pianoform.mid', 'page.pianoform.musicxml']
    assert os.path.getsize(tmp_path / 'page.pianoform.mid') > 0
    # the measures of the systems one after another, in the order of the regions, numbered through
    assert [(m.get('number'), first_pitch(m)) for m in measures(tmp_path)] == [('1', 'C5'), ('2', 'G4')]


def test_only_the_formats_asked_for_are_written(tmp_path):
    assert export(build_pianoform_layout(), tmp_path / 'xml', midi=False) == ['page.pianoform.musicxml']
    assert export(build_pianoform_layout(), tmp_path / 'midi', musicxml=False) == ['page.pianoform.mid']


def test_each_format_in_its_own_folder_from_one_conversion(tmp_path, monkeypatch):
    """MusicXML and MIDI in folders of their own, from one conversion of the LMX, named by the whole page ID, dots
    included."""
    conversions = []
    convert = music_exporter.lmx_systems_to_musicxml

    def counted_convert(systems):
        conversions.append(systems)
        return convert(systems)
    monkeypatch.setattr(music_exporter, 'lmx_systems_to_musicxml', counted_convert)

    exporter = MusicPageExporter(musicxml_folder=str(tmp_path / 'musicxml'), midi_folder=str(tmp_path / 'midi'))
    exporter.export_page_layout(build_pianoform_layout(), file_id='page.1')
    assert os.listdir(tmp_path / 'musicxml') == ['page.1.pianoform.musicxml']
    assert os.listdir(tmp_path / 'midi') == ['page.1.pianoform.mid']
    assert len(conversions) == 1


def test_the_page_keeps_its_regions(tmp_path):
    """parse-folder writes the line crops and the transcriptions from the page after its music."""
    layout = build_pianoform_layout()
    region_ids = [region.id for region in layout.regions]
    export(layout, tmp_path)
    assert [region.id for region in layout.regions] == region_ids


def test_a_system_that_cannot_be_converted_is_skipped_with_a_warning(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        export(build_pianoform_layout(), tmp_path, midi=False)
    assert 'Skipping system 2' in caplog.text
    assert len(measures(tmp_path)) == 2


def test_staves_without_a_transcription_are_left_out_quietly(tmp_path, caplog):
    """The staff export finds nothing to export, the page still has music: no "No music lines found" message."""
    with caplog.at_level(logging.INFO, logger=music_exporter.logger.name):
        export(build_pianoform_layout(), tmp_path)
    assert 'No music lines found' not in caplog.text


def test_no_score_when_no_system_can_be_converted(tmp_path, caplog):
    layout = build_pianoform_layout()
    layout.regions = [region for region in layout.regions if region.id in ('r002', 'r004')]
    with caplog.at_level(logging.INFO, logger=music_exporter.logger.name):
        assert export(layout, tmp_path) == []
    assert 'No music lines found in page.' in caplog.text


def test_a_score_music21_cannot_read_still_gets_its_musicxml(tmp_path, monkeypatch, caplog):
    def fail(*args, **kwargs):
        raise ValueError('cannot read the score')
    monkeypatch.setattr(music_exporter.music.converter, 'parseData', fail)
    with caplog.at_level(logging.WARNING):
        assert export(build_pianoform_layout(), tmp_path) == ['page.pianoform.musicxml']
    assert 'Pianoform MIDI not written' in caplog.text
