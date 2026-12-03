"""The line filter (LineFilter, LINE_FILTER, kept as it is: #102) must still keep exactly the frozen lines and regions
of the frozen pages under each of its filters, the direction filter with the frozen OrientationNet stand-in: it also
checks that a frozen OrientationNet still loads and predicts the same directions.

The frozen data and how it is compared: frozen_engines.py and README.md in this directory."""
from test.engines.consistency.frozen_engines import check


def test_frozen_output_unchanged():
    check('line_filter')
