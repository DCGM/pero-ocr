"""Layout helpers for filtering lists, building line polygons, and clipping baselines to regions."""
import unittest

import numpy as np
import pytest

from pero_ocr.layout_engines import layout_helpers


class FilterLinesTests(unittest.TestCase):
    def test_filter_nothing(self):
        filtered = layout_helpers.filter_list([0, 1, 2], [])
        self.assertEqual(filtered, [0, 1, 2])

    def test_filter_all(self):
        filtered = layout_helpers.filter_list([0, 1, 2], [0, 1, 2])
        self.assertEqual(filtered, [])

    def test_filter_middle(self):
        filtered = layout_helpers.filter_list([0, 1, 2], [1])
        self.assertEqual(filtered, [0, 2])

    def test_repated_value(self):
        filtered = layout_helpers.filter_list([0, 1, 0], [0, 2])
        self.assertEqual(filtered, [1])

    def test_repeated_mask(self):
        filtered = layout_helpers.filter_list([0, 1, 2], [0, 0])
        self.assertEqual(filtered, [1, 2])

    def test_negative_mask(self):
        filtered = layout_helpers.filter_list([0, 1, 2], [-1])
        self.assertEqual(filtered, [0, 1])

    def test_fail_for_too_high(self):
        self.assertRaises(Exception, layout_helpers.filter_list, [0, 1, 0], [3])


def test_textline_around_a_horizontal_baseline():
    polygon = layout_helpers.baseline_to_textline(np.array([[10., 20.], [50., 20.]]), [5, 3])
    assert polygon.tolist() == [[10, 15], [50, 15], [50, 23], [10, 23]]


def test_textline_around_a_single_point_baseline():
    baseline = np.array([[10., 20.]])
    polygon = layout_helpers.baseline_to_textline(baseline, [5, 3])
    np.testing.assert_array_equal(polygon, [[9, 15], [11, 15], [11, 23], [9, 23]])
    np.testing.assert_array_equal(baseline, [[10, 20]])


@pytest.mark.parametrize('reverse', [False, True])
def test_clip_keeps_the_longest_continuous_stretch(reverse):
    # A notch cuts the baseline in two. The left stretch follows the boundary and
    # is returned as several small pieces. Together they are longer than the right stretch.
    region = np.array([[0, 0], [10, 0], [10, 5], [14, 5], [14, 0], [21, 0], [21, 10], [0, 10]])
    baseline = np.array([[-2, 0], [2, 0], [5, 0], [8, 0], [10, 0], [14, 0], [23, 0]], dtype=float)
    expected = [[0, 0], [2, 0], [5, 0], [8, 0], [10, 0]]
    if reverse:
        baseline = baseline[::-1]
        expected = expected[::-1]
    textline = layout_helpers.baseline_to_textline(baseline, [3, 3])
    clipped, _ = layout_helpers.mask_textline_by_region(baseline, textline, region)
    np.testing.assert_array_equal(clipped, expected)
