"""Frozen reading order and geometry for the naive region sorter."""
from test.engines.consistency.frozen_engines import check


def test_frozen_output_unchanged():
    check('naive_sorter')
