"""Export of piano systems transcribed in LMX (Linearized MusicXML) to MusicXML."""

import io
import logging
import xml.etree.ElementTree as ET
from typing import List, Optional

from pero_ocr.music.lmx.linearization.Delinearizer import Delinearizer

logger = logging.getLogger(__name__)


def lmx_systems_to_musicxml(systems: List[str]) -> Optional[str]:
    """Return a MusicXML piano score with the measures of all systems one after another, or None when no system
    could be converted.

    Each system is converted on its own, so a system that cannot be converted is skipped instead of breaking the
    whole score.
    """
    measures = []
    for index, lmx in enumerate(systems, start=1):
        measures += system_measures(lmx, index)
    if not measures:
        return None

    part = ET.Element('part', id='P1')
    for number, measure in enumerate(measures, start=1):
        measure.set('number', str(number))
        part.append(measure)

    score = piano_score(part)
    return ET.tostring(score, encoding='UTF-8', xml_declaration=True).decode('utf-8')


def system_measures(lmx: str, index: int) -> List[ET.Element]:
    """The MusicXML measures of one system, or none when its LMX cannot be converted."""
    errors = io.StringIO()
    try:
        system = Delinearizer(errout=errors).process_text(lmx)
    except Exception as e:
        logger.warning(f'Skipping system {index}, its LMX cannot be converted to MusicXML: {e}')
        return []

    error_text = errors.getvalue()
    if error_text:
        first_error = error_text.splitlines()[0]
        logger.warning(f'System {index} has invalid LMX: {first_error}')
    return list(system)


def piano_score(part: ET.Element) -> ET.Element:
    """A partwise score whose only part, a piano, is the given one."""
    score = ET.Element('score-partwise', version='3.1')
    part_list = ET.SubElement(score, 'part-list')
    score_part = ET.SubElement(part_list, 'score-part', id='P1')
    ET.SubElement(score_part, 'part-name').text = 'Piano'
    instrument = ET.SubElement(score_part, 'score-instrument', id='P1-I1')
    ET.SubElement(instrument, 'instrument-name').text = 'Piano'
    midi_instrument = ET.SubElement(score_part, 'midi-instrument', id='P1-I1')
    ET.SubElement(midi_instrument, 'midi-channel').text = '1'
    ET.SubElement(midi_instrument, 'midi-program').text = '1'
    score.append(part)
    return score
