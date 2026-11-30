"""Merging of two staves joined by a brace into one region of a piano (pianoform) system."""

from collections import namedtuple
from typing import List

from pero_ocr.core.layout import PageLayout
from pero_ocr.layout_engines.layout_helpers import region_from_box

PIANOFORM_CATEGORY = 'pianoform'
STAFF_CATEGORY = 'Notový zápis'

Brace = namedtuple('Brace', ['x_min', 'y_min', 'x_max', 'y_max', 'confidence'])

# A staff belongs to a brace when its vertical center lies within the brace box extended up and down by this fraction
# of the brace height, because a detected brace box is often shorter than the two staves it joins.
BRACE_EXTENSION = 0.3

SYSTEM_PADDING_PX = 20


def merge_pianoform_systems(page_layout: PageLayout, braces: List[Brace], page_size,
                            staff_category: str) -> PageLayout:
    """Replace each pair of staff regions joined by a brace with one pianoform region.

    Args:
        braces: processed in the given order, a staff already paired is not paired again.
        page_size: (height, width) of the page image.
    """
    staves = [region for region in page_layout.regions if region.category == staff_category]
    paired_ids = set()

    for brace in braces:
        pair = find_staves_for_brace(brace.y_min, brace.y_max, staves)
        if pair is None:
            continue
        top_stave, bottom_stave = pair
        if top_stave.id in paired_ids or bottom_stave.id in paired_ids:
            continue
        paired_ids.update([top_stave.id, bottom_stave.id])

        box = system_box(top_stave, bottom_stave, brace.x_min, page_size)
        system = region_from_box(
            top_stave.id,
            box,
            PIANOFORM_CATEGORY,
            detection_confidence=brace.confidence,
            with_line=True
        )
        index = page_layout.regions.index(top_stave)
        page_layout.regions[index] = system
        page_layout.regions.remove(bottom_stave)

    return page_layout


def find_staves_for_brace(brace_top, brace_bottom, staves):
    """Return the top and bottom staff of a brace, or None unless exactly two staves belong to it.

    More than two staves (e.g. organ systems) are skipped too.
    """
    margin = BRACE_EXTENSION * (brace_bottom - brace_top)
    candidates = [stave for stave in staves
                  if brace_top - margin <= vertical_center(stave) <= brace_bottom + margin]
    if len(candidates) != 2:
        return None
    return sorted(candidates, key=vertical_center)


def system_box(top_stave, bottom_stave, brace_left, page_size):
    """Box around both staves and the brace on their left. Vertically it follows the staves only."""
    page_height, page_width = page_size[:2]
    top_x_min, top_y_min, top_x_max, _ = top_stave.get_polygon_bounding_box()
    bottom_x_min, _, bottom_x_max, bottom_y_max = bottom_stave.get_polygon_bounding_box()

    x_min = max(0, min(brace_left, top_x_min, bottom_x_min) - SYSTEM_PADDING_PX)
    y_min = max(0, top_y_min - SYSTEM_PADDING_PX)
    x_max = min(page_width, max(top_x_max, bottom_x_max) + SYSTEM_PADDING_PX)
    y_max = min(page_height, bottom_y_max + SYSTEM_PADDING_PX)
    return x_min, y_min, x_max, y_max


def vertical_center(region):
    _, y_min, _, y_max = region.get_polygon_bounding_box()
    return (y_min + y_max) / 2
