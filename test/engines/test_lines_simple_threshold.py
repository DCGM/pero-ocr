"""LINES_SIMPLE_THRESHOLD (TextlineExtractorSimple with EngineLineDetectorSimple in
pero_ocr.layout_engines.simple_baseline_engine) as a black box: a model-free line detector inside the existing
regions. It thresholds each region (dark ink on light paper), takes the horizontal projection profile and puts a
straight horizontal baseline across the whole region at the bottom edge of every band of ink, with heights from the
ink around it. Kept as it is (#101): these tests describe what it does, not what it should do.

The pages have one bottom edge per line (test.synthetic.paper_page), so the tests do not depend on how the engine
breaks ties between equally strong edges close together, which numpy 2 changes (#101)."""
import numpy as np
import pytest

from pero_ocr.document_ocr.page_parser import TextlineExtractorSimple
from test.configs import section
from test.layouts import box_region, page, straight_line
from test.synthetic import paper_page

OPTIONS = dict(ADAPTIVE_THRESHOLD=91, BLOCK_SIZE=21, MINIMUM_LENGTH=6, IGNORED_BORDER_PIXELS=10)
BANDS = paper_page((300, 400), bands=[(60, 100, 340, 120), (60, 150, 340, 170), (60, 200, 340, 220)])


def lines_of(img, *regions, **options):
    layout = page(*regions, page_size=img.shape[:2])
    return TextlineExtractorSimple(section(**{**OPTIONS, **options})).process_page(img, layout).regions


def test_a_baseline_at_the_bottom_of_every_band_across_the_whole_region():
    region, = lines_of(BANDS, box_region('a', 40, 80, 360, 260))
    assert [line.baseline[0, 1] for line in region.lines] == [219, 169, 119]  # the last row of ink
    for line in region.lines:
        np.testing.assert_array_equal(line.baseline[:, 0], [40, 360])  # the region's edges, not the ink's
        assert line.category == 'text'


def test_lines_are_numbered_from_the_bottom():
    """The first line is the lowest (#96, weird behaviour): the engine walks the edges bottom up."""
    region, = lines_of(BANDS, box_region('a', 40, 80, 360, 260))
    assert [line.id for line in region.lines] == ['a-l001', 'a-l002', 'a-l003']
    assert region.lines[0].baseline[0, 1] > region.lines[-1].baseline[0, 1]


def test_heights_from_the_ink_around_the_baseline():
    """Ascender: up to the first row above the baseline without the band's ink, in steps of 3 px from the baseline;
    descender: the same downwards. A band 20 px high gives 21 and 3."""
    region, = lines_of(BANDS, box_region('a', 40, 80, 360, 260))
    assert [line.heights for line in region.lines] == [[21, 3]] * 3
    for line in region.lines:
        top, bottom = line.polygon[:, 1].min(), line.polygon[:, 1].max()
        assert (top, bottom) == pytest.approx((line.baseline[0, 1] - 21, line.baseline[0, 1] + 3), abs=1)


def test_text_lines_in_several_regions():
    img = paper_page(blocks=[(60, 60, 300, 5), (440, 80, 300, 8)])
    left, right = lines_of(img, box_region('a', 40, 40, 380, 260), box_region('b', 420, 60, 760, 380))
    assert [line.baseline[0, 1] for line in left.lines] == [223, 187, 151, 115, 79]
    assert [line.baseline[0, 1] for line in right.lines] == [351 - 36 * i for i in range(8)]


def test_keeps_the_lines_already_in_the_region():
    old = straight_line('old', 50, 300, 90)
    region, = lines_of(BANDS, box_region('a', 40, 80, 360, 260, [old]))
    assert region.lines[0] is old and len(region.lines) == 4


def test_empty_region_and_region_outside_the_page():
    empty, outside = lines_of(BANDS, box_region('a', 40, 230, 360, 290), box_region('b', 500, 10, 600, 80))
    assert empty.lines == [] and outside.lines == []


def test_minimum_length_is_a_minimum_region_width():
    """Every line spans the whole region, so MINIMUM_LENGTH drops all lines of a region narrower than it and none of
    a wider one (#96, weird behaviour)."""
    assert lines_of(BANDS, box_region('a', 40, 80, 360, 260), MINIMUM_LENGTH=320)[0].lines
    assert lines_of(BANDS, box_region('a', 40, 80, 360, 260), MINIMUM_LENGTH=321)[0].lines == []


def test_the_threshold_decides_what_is_ink():
    """ADAPTIVE_THRESHOLD is subtracted from the mean of the BLOCK_SIZE neighbourhood: ink must be that much darker
    than its surroundings. The bands are 205 grey levels darker than the paper."""
    assert len(lines_of(BANDS, box_region('a', 40, 80, 360, 260), ADAPTIVE_THRESHOLD=91)[0].lines) == 3
    assert lines_of(BANDS, box_region('a', 40, 80, 360, 260), ADAPTIVE_THRESHOLD=210)[0].lines == []


def test_ignored_border_pixels_hide_ink_near_the_left_and_right_region_edges():
    """The region mask is eroded horizontally by IGNORED_BORDER_PIXELS: ink only that close to the left or right edge
    is no line."""
    img = paper_page((300, 400), bands=[(40, 100, 45, 120)])
    assert lines_of(img, box_region('a', 40, 80, 360, 260), IGNORED_BORDER_PIXELS=10)[0].lines == []
    assert len(lines_of(img, box_region('a', 40, 80, 360, 260), IGNORED_BORDER_PIXELS=0)[0].lines) == 1


@pytest.mark.xfail(strict=True, reason='#96: a band ending within 10 px of the region top is lost (or gets heights '
                                       '[0, 0] when there is ink at the bottom of the region): the engine looks for '
                                       'its ink 10 rows above the baseline, a negative index that wraps around to the '
                                       'bottom of the region')
def test_a_line_close_to_the_region_top_is_found():
    region, = lines_of(BANDS, box_region('a', 40, 114, 360, 260))  # the top band ends 6 px below the region top
    assert [line.baseline[0, 1] for line in region.lines] == [219, 169, 119]

