"""LINE_FILTER (LineFilter in pero_ocr.document_ocr.page_parser, with LineFilterEngine and TorchOrientationNet for the
directions) as a black box: a cleanup step after line detection that removes lines which are probably wrong, by three
independent filters, and then every region left without lines. Kept as it is (#102): these tests describe what it does,
not what it should do.

- FILTER_DIRECTIONS: an OrientationNet predicts the text direction at every pixel (on the page downscaled 4x); a line
  more than 45 degrees off horizontal is kept only if the median predicted direction inside its polygon is within 45
  degrees of its baseline's direction. Horizontal lines are always kept. The tests use the stand-in of
  test/tiny_models.py: white paper reads as horizontal, a green area as text running upwards, a blue one as downwards.
- FILTER_INCOMPLETE_PAGES: lines of the neighbouring page of a book scan, which touch the left or right page edge
  (within 20 px) and lie entirely in the outer eighth of the page width, are removed.
- FILTER_PAGES_WITH_SHORT_LINES: when the longest line (by the horizontal distance of its baseline's ends, of the
  lines in CATEGORIES) is shorter than LENGTH_THRESHOLD, all regions are removed."""
import os
import shutil

import numpy as np
import pytest

from pero_ocr.document_ocr.page_parser import LineFilter
from test.configs import section
from test.layouts import box_region, page, straight_line, textline
from test.tiny_models import ORIENTATION_DOWN, ORIENTATION_UP

OFF = dict(FILTER_DIRECTIONS='no', FILTER_INCOMPLETE_PAGES='no', FILTER_PAGES_WITH_SHORT_LINES='no')
HEIGHT, WIDTH = 600, 1000


def run(layout, image=None, cpu=None, config_path='', **options):
    image = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8) if image is None else image
    return LineFilter(section(**{**OFF, **options}), cpu, config_path).process_page(image, layout)


def ids(layout):
    return [line.id for region in layout.regions for line in region.lines]


def one_region(*lines):
    return page(box_region('r', 0, 0, WIDTH, HEIGHT, lines), page_size=(HEIGHT, WIDTH))


def upwards(line_id, x, y_bottom, y_top, heights=(20.0, 5.0)):
    """A vertical line read bottom to top (text turned 90 degrees counter-clockwise)."""
    return textline(line_id, [[x, y_bottom], [x, y_top]], heights)


def downwards(line_id, x, y_top, y_bottom, heights=(20.0, 5.0)):
    return textline(line_id, [[x, y_top], [x, y_bottom]], heights)


# --- FILTER_DIRECTIONS --------------------------------------------------------------------------------------------

@pytest.fixture
def directions(orientation_net_path, cpu):
    def run_directions(layout, image):
        return run(layout, image, cpu, FILTER_DIRECTIONS='yes', MODEL_PATH=orientation_net_path, USE_CPU='yes')
    return run_directions


def painted(*areas):
    """The page for the stand-in: white (horizontal text), with (colour, (left, top, right, bottom)) areas."""
    image = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)
    for colour, (left, top, right, bottom) in areas:
        image[top:bottom, left:right] = colour
    return image


def test_a_vertical_line_is_kept_where_the_net_predicts_its_direction(directions):
    image = painted((ORIENTATION_UP, (100, 100, 300, 500)), (ORIENTATION_DOWN, (600, 100, 800, 500)))
    layout = one_region(upwards('up_in_up', 200, 450, 150), downwards('down_in_up', 220, 150, 450),
                        downwards('down_in_down', 700, 150, 450), upwards('up_in_down', 720, 450, 150),
                        upwards('up_on_paper', 900, 450, 150))
    assert ids(directions(layout, image)) == ['up_in_up', 'down_in_down']


def test_lines_running_left_to_right_are_always_kept(directions):
    """Up to 45 degrees off left-to-right, whatever the net predicts; the line at 60 degrees is judged."""
    image = painted((ORIENTATION_UP, (0, 0, WIDTH, HEIGHT)))
    tilted_30 = [[100, 500], [100 + 300 * np.cos(np.pi / 6), 500 - 300 * np.sin(np.pi / 6)]]
    steep_60 = [[500, 500], [500 + 200 * np.cos(np.pi / 3), 500 + 200 * np.sin(np.pi / 3)]]
    layout = one_region(straight_line('flat', 100, 600, 300), textline('tilted_30', tilted_30),
                        textline('steep_60', steep_60))
    assert ids(directions(layout, image)) == ['flat', 'tilted_30']


def test_an_upside_down_line_is_judged(directions):
    """A baseline running right to left is 180 degrees off: judged like a vertical line, so on paper (left to right
    predicted) it is removed."""
    assert ids(directions(one_region(textline('upside_down', [[600, 200], [100, 200]])), painted())) == []


def test_a_line_at_a_right_angle_to_the_prediction_is_removed(directions):
    """On paper (horizontal predicted) a vertical line is 90 degrees off: removed, in either direction."""
    layout = one_region(upwards('up', 200, 450, 150), downwards('down', 400, 150, 450))
    assert ids(directions(layout, painted())) == []


def test_model_path_relative_to_the_config_path(orientation_net_path, cpu):
    image = painted((ORIENTATION_UP, (100, 100, 300, 500)))
    layout = run(one_region(upwards('up', 200, 450, 150)), image, cpu,
                 config_path=os.path.dirname(orientation_net_path), FILTER_DIRECTIONS='yes', MODEL_PATH='model.pt',
                 USE_CPU='yes')
    assert ids(layout) == ['up']


def test_on_cpu_it_loads_the_cpu_file(tmp_path, orientation_net_path, cpu):
    """On CPU the engine loads MODEL_PATH + '.cpu' (pero_ocr.model_files.model_path), like LAYOUT_CNN: MODEL_PATH alone,
    the GPU version, is never run on the CPU."""
    shutil.copyfile(orientation_net_path, tmp_path / 'model.pt')
    with pytest.raises(FileNotFoundError, match='has no CPU version'):
        LineFilter(section(**{**OFF, 'FILTER_DIRECTIONS': 'yes', 'MODEL_PATH': 'model.pt', 'USE_CPU': 'yes'}), cpu,
                   str(tmp_path))


# --- FILTER_INCOMPLETE_PAGES -------------------------------------------------------------------------------------

def incomplete(*lines):
    return ids(run(one_region(*lines), FILTER_INCOMPLETE_PAGES='yes'))


def test_slivers_of_the_neighbouring_pages_are_removed():
    """A line touching the left or right edge (within 20 px) and entirely in the outer eighth (125 px of 1000)."""
    assert incomplete(straight_line('left', 5, 100, 300), straight_line('right', 900, 995, 300)) == []


def test_lines_away_from_the_edges_or_reaching_into_the_page_are_kept():
    assert incomplete(straight_line('middle', 100, 900, 300), straight_line('from_the_left', 10, 700, 300),
                      straight_line('short_near_the_left', 25, 100, 300)) == ['middle', 'from_the_left',
                                                                               'short_near_the_left']


@pytest.mark.xfail(strict=True, reason='#96: check_line_position tests the right edge against the left eighth of the '
                                       'page ("no point in x < width / 8") instead of the right one, so every line '
                                       'reaching within 20 px of the right edge is removed, however long')
def test_a_long_line_reaching_the_right_edge_is_kept():
    assert incomplete(straight_line('to_the_right', 300, 990, 300)) == ['to_the_right']


# --- FILTER_PAGES_WITH_SHORT_LINES -------------------------------------------------------------------------------

def short_lines(*lines, **options):
    return run(one_region(*lines), FILTER_PAGES_WITH_SHORT_LINES='yes', **options)


def test_a_page_whose_longest_line_is_shorter_than_the_threshold_loses_all_regions():
    lines = straight_line('a', 100, 199, 100), straight_line('b', 100, 150, 200)
    assert short_lines(*lines, LENGTH_THRESHOLD=100).regions == []
    assert ids(short_lines(*lines, LENGTH_THRESHOLD=99)) == ['a', 'b']


def test_the_length_is_horizontal():
    """The horizontal distance of the baseline's ends: a vertical line counts as 0, a line at 60 degrees as half."""
    vertical = upwards('vertical', 500, 550, 50)
    steep = textline('steep', [[100, 500], [100 + 400 * np.cos(np.pi / 3), 500 - 400 * np.sin(np.pi / 3)]])
    assert short_lines(vertical, LENGTH_THRESHOLD=1).regions == []
    assert ids(short_lines(steep, LENGTH_THRESHOLD=200)) == ['steep']
    assert short_lines(steep, LENGTH_THRESHOLD=201).regions == []


def test_only_the_lines_of_the_categories_count():
    """With CATEGORIES, only lines of those categories and lines without a category count."""
    long_heading = straight_line('heading', 100, 900, 100, category='heading')
    short_text = straight_line('text', 100, 150, 200, category='text')
    assert ids(short_lines(long_heading, short_text, LENGTH_THRESHOLD=500)) == ['heading', 'text']
    assert short_lines(long_heading, short_text, LENGTH_THRESHOLD=500, CATEGORIES=['text']).regions == []
    no_category = straight_line('none', 100, 900, 300)
    assert ids(short_lines(long_heading, short_text, no_category, LENGTH_THRESHOLD=500, CATEGORIES=['text'])) == [
        'heading', 'text', 'none']


# --- together ----------------------------------------------------------------------------------------------------

def test_regions_without_lines_are_removed_also_with_every_filter_off():
    layout = page(box_region('empty', 0, 0, 100, 100), box_region('full', 200, 0, 900, 500,
                                                                   [straight_line('l', 250, 850, 300)]),
                  page_size=(HEIGHT, WIDTH))
    assert [region.id for region in run(layout).regions] == ['full']


def test_a_region_emptied_by_a_filter_is_removed():
    layout = page(box_region('sliver', 0, 0, 100, 500, [straight_line('left', 5, 100, 300)]),
                  box_region('body', 200, 0, 900, 500, [straight_line('l', 250, 850, 300)]),
                  page_size=(HEIGHT, WIDTH))
    assert [region.id for region in run(layout, FILTER_INCOMPLETE_PAGES='yes').regions] == ['body']


def test_options_of_unused_filters_can_be_left_out(cpu):
    """A missing flag reads as off, and LENGTH_THRESHOLD and MODEL_PATH are needed only by their filters."""
    layout = one_region(straight_line('l', 100, 900, 300))
    assert ids(LineFilter(section(), cpu, '').process_page(np.zeros((HEIGHT, WIDTH, 3), np.uint8), layout)) == ['l']
