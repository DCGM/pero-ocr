"""REGION_SIMPLE_THRESHOLD (SimpleThresholdRegion in pero_ocr.layout_engines.simple_region_engine) as a black box: a
model-free region detector. It thresholds the page (dark ink on light paper), merges letters and lines into blobs and
returns one region around each blob, replacing all regions of the page, without lines. Kept as it is (#101): these
tests describe what it does, not what it should do."""
import numpy as np

from pero_ocr.core.layout import PageLayout
from pero_ocr.layout_engines.simple_region_engine import SimpleThresholdRegion
from test.configs import section
from test.layouts import box_region, page, straight_line
from test.synthetic import paper_page

TWO_COLUMNS = dict(blocks=[(60, 60, 300, 5), (440, 80, 300, 8)])  # text 60-360 x 60-224, 440-740 x 80-352


def regions_of(img, layout=None, config=None):
    layout = layout or PageLayout(id='p', page_size=img.shape[:2])
    return SimpleThresholdRegion(config or section()).process_page(img, layout).regions


def box(region):
    return (*region.polygon.min(axis=0), *region.polygon.max(axis=0))


def test_one_region_around_each_block_of_text():
    left, right = regions_of(paper_page(**TWO_COLUMNS))
    assert (left.id, right.id) == ('r-0', 'r-1')
    # around the text with a margin (border_dist 45 px, at 4x downscaling), not reaching the other column
    l, t, r, b = box(left)
    assert l < 60 and t < 60 and 360 < r < 440 and 224 < b < 300
    l, t, r, b = box(right)
    assert 360 < l < 440 and t < 80 and r > 740 and b > 352
    assert left.lines == [] and right.lines == [] and left.category is None


def test_polygons_are_x_y_points_inside_the_page():
    for region in regions_of(paper_page(**TWO_COLUMNS)):
        assert region.polygon.shape[1] == 2
        assert (region.polygon >= 0).all()
        assert (region.polygon[:, 0] <= 800).all() and (region.polygon[:, 1] <= 600).all()


def test_replaces_the_regions_of_the_page():
    old = box_region('old', 10, 10, 50, 50, [straight_line('old-l0', 15, 45, 40)])
    regions = regions_of(paper_page(**TWO_COLUMNS), page(old, page_size=(600, 800)))
    assert [region.id for region in regions] == ['r-0', 'r-1']


def test_blank_page_has_no_regions():
    assert regions_of(paper_page()) == []


def test_grayscale_page():
    assert len(regions_of(paper_page(**TWO_COLUMNS)[:, :, 0])) == 2


def test_takes_no_options():
    """Every parameter is hard-coded: the config section is ignored (#96, weird behaviour)."""
    img = paper_page(**TWO_COLUMNS)
    default = regions_of(img)
    other = regions_of(img, config=section(DOWNSCALE=1, BORDER_DIST=5))
    assert len(default) == len(other) and all(np.array_equal(a.polygon, b.polygon) for a, b in zip(default, other))
