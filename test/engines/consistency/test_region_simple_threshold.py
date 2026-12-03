"""The model-free region detector (SimpleThresholdRegion, REGION_SIMPLE_THRESHOLD, kept as it is: #101) goes through
opencv (denoising, adaptive threshold, morphology, distance transform, contours) and shapely (simplification): it must
still find exactly the frozen regions on the frozen pages.

The frozen data and how it is compared: frozen_engines.py and README.md in this directory."""
from test.engines.consistency.frozen_engines import check


def test_frozen_output_unchanged():
    check('region_simple_threshold')
