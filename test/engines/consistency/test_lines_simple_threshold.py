"""The model-free line detector (TextlineExtractorSimple, LINES_SIMPLE_THRESHOLD, kept as it is: #101) goes through
opencv (adaptive threshold), scipy (labels, peaks), scikit-image and shapely: it must still put exactly the frozen lines
into the frozen regions. Every frozen line has a single bottom edge, so the output does not depend on how the engine
breaks ties between equal edges, which numpy 2 changes (#101).

The frozen data and how it is compared: frozen_engines.py and README.md in this directory."""
from test.engines.consistency.frozen_engines import check


def test_frozen_output_unchanged():
    check('lines_simple_threshold')
