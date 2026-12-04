"""The pianoform merger (PIANOFORM_MERGER: PianoformMerger in pero_ocr.document_ocr.page_parser, the merging in
pero_ocr.layout_engines.pianoform_systems): every pair of staff regions joined by a brace that a YOLO model detects
becomes one pianoform region with one line across it, which the OCR of piano systems reads.

ultralytics.YOLO is replaced by test/fake_yolo.FakeYOLO (see there for why); the tests set its detections to the
braces of each page."""
import configparser
import os

import numpy as np
import pytest
import torch

from pero_ocr.core.layout import PageLayout, RegionLayout
from pero_ocr.document_ocr.page_parser import PianoformMerger
from pero_ocr.layout_engines.pianoform_systems import PIANOFORM_CATEGORY, STAFF_CATEGORY, SYSTEM_PADDING_PX
from test import fake_yolo as fake_yolo_module

PAGE_SIZE = (1000, 800)  # height, width
IMAGE = np.zeros(PAGE_SIZE + (3,), dtype=np.uint8)
PAD = SYSTEM_PADDING_PX


@pytest.fixture
def braces(fake_yolo, monkeypatch):
    """Sets the braces the fake network detects, (x_min, y_min, x_max, y_max, confidence) each; none by default."""
    def set_braces(*boxes):
        monkeypatch.setattr(fake_yolo_module, 'NAMES', {0: 'brace'})
        monkeypatch.setattr(fake_yolo_module, 'DETECTIONS', [tuple(map(float, box)) + (0.0,) for box in boxes])
    set_braces()
    set_braces.network = fake_yolo
    return set_braces


def make_merger(extra='', model_path='braces.pt', config_path='', threshold=0.3, device=torch.device('cpu')):
    config = configparser.ConfigParser()
    config.read_string(f'[S]\nMODEL_PATH = {model_path}\nDETECTION_THRESHOLD = {threshold}\n'
                       f'USE_CPU = yes\n{extra}')
    return PianoformMerger(config['S'], device, config_path=config_path)


def box_region(region_id, top, bottom, left=100, right=700, category=STAFF_CATEGORY):
    polygon = np.array([[left, top], [right, top], [right, bottom], [left, bottom]], dtype=np.float64)
    return RegionLayout(region_id, polygon, category=category)


def merge(*regions, extra=''):
    layout = PageLayout(id='p', page_size=PAGE_SIZE)
    layout.regions = list(regions)
    return make_merger(extra).process_page(IMAGE, layout)


def summary(layout):
    return [(region.id, region.category) for region in layout.regions]


def two_systems_and_a_staff():
    """Two piano systems (staves r000 + r001, r002 + r003) and a staff of its own (r004)."""
    return [box_region('r000', 100, 180), box_region('r001', 200, 280), box_region('r002', 350, 430),
            box_region('r003', 450, 530), box_region('r004', 600, 680)]


# --- staves joined by a brace -------------------------------------------------------------------------------------

def test_staves_joined_by_a_brace_become_one_pianoform_region(braces):
    braces((80, 105, 95, 275, 0.9), (82, 360, 96, 520, 0.8))
    layout = merge(*two_systems_and_a_staff())
    assert summary(layout) == [('r000', PIANOFORM_CATEGORY), ('r002', PIANOFORM_CATEGORY), ('r004', STAFF_CATEGORY)]
    system = layout.regions[0]
    # around both staves and the brace on their left; vertically the staves only
    assert system.get_polygon_bounding_box() == (80 - PAD, 100 - PAD, 700 + PAD, 280 + PAD)
    assert system.detection_confidence == pytest.approx(0.9)


def test_the_system_gets_one_line_across_it(braces):
    braces((80, 105, 95, 275, 0.9))
    system, = merge(box_region('r000', 100, 180), box_region('r001', 200, 280)).regions
    line, = system.lines
    assert line.id == 'r000-l000' and line.category == PIANOFORM_CATEGORY
    np.testing.assert_array_equal(line.polygon, system.polygon)
    np.testing.assert_array_equal(line.baseline, [[60, 190], [720, 190]])  # through the middle of the system
    np.testing.assert_array_equal(line.heights, [110, 110])


def test_the_system_takes_the_place_of_its_top_staff(braces):
    """The order of the page is kept: a region sorter before the merger orders the staves, the systems follow it."""
    braces((80, 105, 95, 275, 0.9))
    layout = merge(box_region('r001', 200, 280), box_region('r005', 300, 400, category='text'),
                   box_region('r000', 100, 180))
    assert summary(layout) == [('r005', 'text'), ('r000', PIANOFORM_CATEGORY)]


def test_staves_belong_to_a_brace_by_their_centres(braces):
    """A detected brace box is often shorter than its staves, so a staff belongs to it when the staff's centre lies
    within the box extended by 30 % of its height up and down."""
    braces((80, 160, 95, 220, 0.9))  # 60 px high, so centres from 142 to 238 belong to it
    layout = merge(box_region('r000', 100, 180), box_region('r001', 200, 280))  # centres 140 and 240
    assert summary(layout) == [('r000', STAFF_CATEGORY), ('r001', STAFF_CATEGORY)]
    braces((80, 150, 95, 230, 0.9))  # 80 px high: from 126 to 254
    layout = merge(box_region('r000', 100, 180), box_region('r001', 200, 280))
    assert summary(layout) == [('r000', PIANOFORM_CATEGORY)]


@pytest.mark.parametrize('staves', [
    [box_region('r000', 100, 180)],
    [box_region('r000', 100, 160), box_region('r001', 170, 230), box_region('r002', 240, 300)],
], ids=['one staff', 'three staves'])
def test_a_brace_without_exactly_two_staves_is_skipped(braces, staves):
    """Only two-staff piano systems are read; the staves of anything else stay as they are."""
    braces((80, 100, 95, 300, 0.9))
    assert summary(merge(*staves)) == [(staff.id, STAFF_CATEGORY) for staff in staves]


def test_a_staff_is_joined_only_once(braces):
    """Braces are taken in the order the network gives them (the most confident first): a later brace whose staves
    were already joined is skipped."""
    braces((80, 105, 95, 275, 0.9), (80, 230, 95, 350, 0.5))  # the second one: staves r001 and r002
    layout = merge(box_region('r000', 100, 180), box_region('r001', 200, 280), box_region('r002', 300, 380))
    assert summary(layout) == [('r000', PIANOFORM_CATEGORY), ('r002', STAFF_CATEGORY)]


def test_without_braces_the_page_is_unchanged(braces):
    regions = two_systems_and_a_staff()
    assert summary(merge(*regions)) == [(region.id, STAFF_CATEGORY) for region in regions]


def test_only_staves_are_joined(braces):
    braces((80, 105, 95, 275, 0.9))
    layout = merge(box_region('r000', 100, 180, category='text'), box_region('r001', 200, 280, category='text'))
    assert summary(layout) == [('r000', 'text'), ('r001', 'text')]


def test_staff_category_from_the_config(braces):
    braces((80, 105, 95, 275, 0.9))
    layout = merge(box_region('r000', 100, 180, category='staff'), box_region('r001', 200, 280, category='staff'),
                   extra='STAFF_CATEGORY = staff\n')
    assert summary(layout) == [('r000', PIANOFORM_CATEGORY)]


def test_the_systems_stay_on_the_page(braces):
    braces((2, 15, 8, 175, 0.9), (2, 825, 8, 985, 0.9))
    layout = merge(box_region('r000', 10, 90, left=10, right=790), box_region('r001', 100, 180, left=10, right=795),
                   box_region('r002', 820, 900, left=10, right=790), box_region('r003', 910, 990, left=10, right=795))
    assert [region.get_polygon_bounding_box() for region in layout.regions] == [(0, 0, 800, 200), (0, 800, 800, 1000)]


# --- known limit --------------------------------------------------------------------------------------------------

@pytest.mark.xfail(reason='staves are paired with a brace by their vertical position only, so on a page with two '
                          'columns of systems every brace gets four staves and nothing is joined', strict=True)
def test_systems_in_two_columns(braces):
    braces((20, 105, 35, 275, 0.9), (420, 105, 435, 275, 0.9))
    layout = merge(box_region('r000', 100, 180, left=40, right=380), box_region('r001', 200, 280, left=40, right=380),
                   box_region('r002', 100, 180, left=440, right=780), box_region('r003', 200, 280, left=440, right=780))
    assert [region.category for region in layout.regions] == [PIANOFORM_CATEGORY, PIANOFORM_CATEGORY]


# --- config and the network call ----------------------------------------------------------------------------------

def test_model_path_is_relative_to_the_config_and_runs_on_cpu(braces, tmp_path):
    make_merger(model_path='braces/best.pt', config_path=str(tmp_path), device=torch.device('cuda'))
    net, = braces.network.instances
    assert net.model_path == os.path.join(str(tmp_path), 'braces', 'best.pt')
    assert net.device == torch.device('cpu')  # USE_CPU overrides the device given


@pytest.mark.parametrize('extra, imgsz', [
    ('', None),
    ('IMAGE_SIZE = 1504\n', 1504),
    ('IMAGE_SIZE = [1504, 1024]\n', (1504, 1024)),
])
def test_threshold_and_image_size_are_passed_to_the_network(braces, extra, imgsz):
    layout = PageLayout(id='p', page_size=PAGE_SIZE)
    make_merger(extra, threshold=0.223).process_page(IMAGE, layout)
    call, = braces.network.instances[0].calls
    assert call['conf'] == 0.223 and call.get('imgsz') == imgsz and call['image'] is IMAGE


def test_weak_braces_are_left_out(braces):
    braces((80, 105, 95, 275, 0.2))
    assert summary(merge(box_region('r000', 100, 180), box_region('r001', 200, 280))) == \
        [('r000', STAFF_CATEGORY), ('r001', STAFF_CATEGORY)]
