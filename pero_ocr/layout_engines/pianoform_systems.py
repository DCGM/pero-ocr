"""Merging of two staves joined by a brace into one region of a piano (pianoform) system."""

from typing import List, NamedTuple, Optional, Tuple

from pero_ocr.core.layout import PageLayout, RegionLayout
from pero_ocr.layout_engines.layout_helpers import region_from_box

PIANOFORM_CATEGORY = 'pianoform'
STAFF_CATEGORY = 'Notový zápis'

# A staff belongs to a brace when its vertical center lies within the brace box extended up and down by this fraction
# of the brace height, because the center of a staff often lies a little outside the detected brace box. A larger
# extension starts to take in the neighbouring staves.
BRACE_EXTENSION = 0.3

SYSTEM_PADDING_PX = 20


class Brace(NamedTuple):
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    confidence: float


def merge_pianoform_systems(page_layout: PageLayout, braces: List[Brace], page_size,
                            staff_category: str) -> PageLayout:
    """Replace each pair of staff regions joined by a brace with one pianoform region.

    A staff claimed by two braces goes to the more confident one. Each system takes the place of its top staff, so
    the order of the regions is kept.

    Args:
        page_size: (height, width) of the page image.
    """
    staves = []
    for region in page_layout.regions:
        if region.category == staff_category:
            staves.append(region)

    braces_by_confidence = sorted(braces, key=lambda brace: brace.confidence, reverse=True)
    paired_ids = set()

    for brace in braces_by_confidence:
        pair = find_staves_of_brace(brace, staves)
        if pair is None:
            continue
        top_staff, bottom_staff = pair
        if top_staff.id in paired_ids or bottom_staff.id in paired_ids:
            continue
        paired_ids.add(top_staff.id)
        paired_ids.add(bottom_staff.id)

        box = system_box(top_staff, bottom_staff, brace, page_size)
        system = region_from_box(
            top_staff.id,
            box,
            PIANOFORM_CATEGORY,
            detection_confidence=brace.confidence,
            with_line=True
        )
        top_staff_index = page_layout.regions.index(top_staff)
        page_layout.regions[top_staff_index] = system
        page_layout.regions.remove(bottom_staff)

    return page_layout


def find_staves_of_brace(brace: Brace, staves: List[RegionLayout]) -> Optional[Tuple[RegionLayout, RegionLayout]]:
    """The top and bottom staff joined by the brace, or None unless exactly two staves belong to it."""
    brace_height = brace.y_max - brace.y_min
    reach_top = brace.y_min - BRACE_EXTENSION * brace_height
    reach_bottom = brace.y_max + BRACE_EXTENSION * brace_height

    staves_of_brace = []
    for staff in staves:
        center = vertical_center(staff)
        if reach_top <= center <= reach_bottom:
            staves_of_brace.append(staff)

    if len(staves_of_brace) != 2:
        return None
    top_staff, bottom_staff = sorted(staves_of_brace, key=vertical_center)
    return top_staff, bottom_staff


def system_box(top_staff: RegionLayout, bottom_staff: RegionLayout, brace: Brace, page_size):
    """Box around both staves and the brace on their left, padded and kept on the page. Vertically it follows the
    staves only."""
    page_height, page_width = page_size[:2]
    top_x_min, top_y_min, top_x_max, _ = top_staff.get_polygon_bounding_box()
    bottom_x_min, _, bottom_x_max, bottom_y_max = bottom_staff.get_polygon_bounding_box()

    left = min(brace.x_min, top_x_min, bottom_x_min)
    right = max(top_x_max, bottom_x_max)

    x_min = max(0, left - SYSTEM_PADDING_PX)
    y_min = max(0, top_y_min - SYSTEM_PADDING_PX)
    x_max = min(page_width, right + SYSTEM_PADDING_PX)
    y_max = min(page_height, bottom_y_max + SYSTEM_PADDING_PX)
    return x_min, y_min, x_max, y_max


def vertical_center(region: RegionLayout) -> float:
    _, y_min, _, y_max = region.get_polygon_bounding_box()
    return (y_min + y_max) / 2
