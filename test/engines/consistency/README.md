# Engine consistency checks: frozen model, input and output

Each check here runs one engine with a **frozen model** on a **frozen input** and requires the **frozen output** that an earlier version of pero-ocr produced, all committed. What the checks are for: `docs/testing.md`, "Consistency checks"; what must hold, when to regenerate the data and what to do when a check fails: `docs/CONTRIBUTING.md`, "Consistency checks". This file says what the checks hold and how to work with them.

The engines with a check, in the order of the engine table in `../README.md` (which also says why the others have none). The models are tiny stand-ins without trained weights (`docs/testing.md`, "Tiny models instead of real ones"); their output is a deterministic function of the input:

| stage | engine | check | model | model behaviour and frozen input | frozen output |
|---|---|---|---|---|---|
| `[LAYOUT_PARSER]` | `METHOD = LAYOUT_CNN` (`LayoutExtractor` with `LayoutEngine`) | `test_layout_cnn.py`, `data/layout_cnn/` | `model.pt.cpu` | white blocks are lines: a baseline at the bottom row, the block's height as ascender and 0.3 of it as descender; yellow marks are line ends, red bars region separators. The input is nine pages, each run under the layout config of the production engines and an experimental one: two columns, a title over a paragraph, a column split by a separator, a line cut by a line end, large text (the adaptive second pass), lines of varying heights, a page tilted by 3 degrees, a page with an image region that must be kept, and an empty page. A fresh engine per page; numpy and `random` are seeded before every page, because the engine breaks ties between lines at random (#100) | frozen page layouts: region ids, categories and outlines, line ids, baselines, heights and outlines |
| `[LAYOUT_PARSER]` | `METHOD = REGION_SORTER_TRANSFORMER` (`TransformerRegionSorter`) | `test_region_sorter_transformer.py`, `data/region_sorter_transformer/` | `model.pt.cpu` | a reading-order model with the calling contract of the real one (region boxes, query types, page image → scores for "region *i* comes right after region *j*"); regions whose box in the page image carries a reading-order mark (a grey fill) come first, brightest first, whatever their position; the others follow by left edge, then top edge. The input: two columns, twelve regions in a column (the path search merges above eight), a single region, and two columns whose marks impose an order the geometry contradicts | frozen reading order |
| `[LAYOUT_PARSER]` | `METHOD = REGION_SORTER_SMART` (`SmartRegionSorter`, no model) | `test_smart_sorter.py`, `data/smart_sorter/` | none | the input is six region layouts with lines, in a scrambled order: a title over two columns whose gaps do not line up, a small overlap that `FakeIntersectionParameter` ignores, the same title and columns tilted by 4 degrees (the sorter rotates the page to sort it and back), a newspaper-like page, a pinwheel that no straight cut divides (the fallback ordering) and a single region; default config, as in production | frozen reading order and the geometry it returns |
| `[LAYOUT_PARSER]` | `METHOD = REGION_SORTER_NAIVE` (`NaiveRegionSorter`, no model) | `test_naive_sorter.py`, `data/naive_sorter/` | none | two columns with staggered top edges and nearby left edges within each column, plus an empty page, under the default config | frozen reading order and geometry |
| `[LAYOUT_PARSER]` | `METHOD = LINE_POSTPROCESSING` (`LinePostprocessor`, no model) | `test_line_postprocessing.py`, `data/line_postprocessing/` | none | four region layouts with lines shorter than their regions (a column, a single line tilted by 6 degrees, slightly curved lines, two regions) under three configs: `STRETCH_LINES = max`, `STRETCH_LINES = 20`, `RESAMPLE_LINES = yes`. Tilted regions with several lines are left out: stretching them is a known bug | frozen baselines, heights and line polygons after stretching to the region border, by pixels, and resampling |
| `[LAYOUT_PARSER]` | `METHOD = LAYOUT_POSTPROCESSING` (`LayoutPostprocessor`, no model) | `test_layout_postprocessing.py`, `data/layout_postprocessing/` | none | four region layouts whose outlines do not fit their lines (a column, the same tilted by 8 degrees, two lines far apart, two regions), retraced with `RETRACE_REGIONS = yes`. Regions without lines are left out: they are a known bug | frozen region outlines retraced around their lines |
| `[LAYOUT_PARSER]` | `METHOD = REGION_SIMPLE_THRESHOLD` (`SimpleThresholdRegion`, no model) | `test_region_simple_threshold.py`, `data/region_simple_threshold/` | none | pages of dark text on light paper (the engine thresholds the page itself): two columns of text lines, a heading over two columns with text close to the page edge, printed words on paper with specks of dirt, and a blank page | frozen region ids and outlines |
| `[LAYOUT_PARSER]` | `METHOD = LINES_SIMPLE_THRESHOLD` (`TextlineExtractorSimple`, no model) | `test_lines_simple_threshold.py`, `data/lines_simple_threshold/` | none | the same kind of pages with empty regions: two columns, bands of different heights and gaps, a region that is not a rectangle, ink close to a region's edge; under the defaults and a second config without the ignored border. Every line has a single bottom edge, so the output does not depend on how the engine breaks ties, which numpy 2 changes (#101). Lines ending within 10 px of a region top are left out: they are a known bug | frozen line ids, baselines, heights and outlines |
| `[LAYOUT_PARSER]` | `METHOD = LINE_FILTER` (`LineFilter`) | `test_line_filter.py`, `data/line_filter/` | `model.pt.cpu` | an OrientationNet predicting the text direction from the colour of the page: white horizontal, green upwards, blue downwards. The input: lines running up and down in areas of either direction, left to right, tilted and upside down; slivers at the left and right page edges and long lines from the left edge; a page of short lines; under each filter alone and all three. Lines reaching the right page edge are left out: they are a known bug | frozen ids of the regions and lines kept |
| `[LINE_CROPPER]` | `EngineLineCropper` (no model) | `test_line_cropper.py`, `data/cropper/` | none | the input is a synthetic page with text-like strokes and lines cut from it with the settings pero-ocr uses: the production `LineCropper` (`LINE_HEIGHT 48`, `INTERP 2`, `LINE_SCALE 1.15`) on straight lines at several angles, a gentle arc, a short line and a line partly outside the page; the ALTO word alignment (height 32, `INTERP 2`, with its forward mapping); the baseline refiner (height 32, `INTERP 0`); and `blend_in()` | frozen crops, mappings and `blend_in()` result |
| `[OCR]` | CTC, any other `METHOD` (`PytorchEngineLineOCR`) | `test_ctc_engine.py`, `data/ctc/` | `model.pt.cpu`, `ocr_engine.json` | every block of ink in the line crop is one character: its green channel (relative to blue) picks the character, white is `characters[1]`; lowering its red channel makes the previous character as likely (equal at doubt 0.5). Peaky like a real CTC model: the character on the first frame of the block, blank elsewhere. With an embedding id `e` every character is shifted by `e` places. The input: an empty line, white blocks, `bad cab`, a line long enough for another batch, and a doubtful `c` that is still read and one that loses to `b` | frozen text, logits and logit coordinates |
| `[OCR]` | `METHOD = pytorch_ocr-transformer` (`TransformerEngineLineOCR`) | `test_transformer_engine.py`, `data/transformer/` | `model.pt.cpu`, `ocr_engine.json` (`exported: true`) | the same reading as the CTC model, one character per decoding step, then the end-of-sequence token, so a CTC + transformer pair reads the same text; the same input lines, with greedy decoding and beam search | frozen text, logits and logit coordinates, with greedy decoding and beam search |
| `[DECODER]` | `TYPE = FAST-LOG-RAW` (`CTCPrefixLogRawNumpyDecoder`) with the language model (`construct_lm()`, `LMWrapper`) | `test_lm.py`, `data/lm/` | `model.pt.cpu` | a brnolm torchscript LM (zip of `model.zip`, `decoder.zip`, `vocabulary.pickle`); its state is the last character seen, kept over line ends; after `a` it strongly prefers `b`, otherwise uniform | frozen next-character probabilities and decoded text, with LM weights 1.0 and 0.4 |

The checks share:

- `frozen_engines.py`: how each engine is run on its frozen input (`RUNNERS`), how the data is read and written, and how outputs are compared;
- `data/<engine>/`: the committed frozen data;
- `data/regenerate.py`: the script that writes `data/`; all code used only for regenerating is in it, including the frozen inputs (the models themselves are in `test/tiny_models.py`, because the engine tests build fresh copies of them in every session).


## What is in `data/`

Each `data/<engine>/` holds:

| file | what |
|---|---|
| `model.pt.cpu` | the frozen model: a small, fake network saved as torchscript by `test/tiny_models.py` (see the table above); the engines without a network (smart sorter, postprocessing, cropper) have none |
| `input.npz` | the frozen input arrays: line crops, pages, CTC frames |
| `input.json` | the parameters of the run: beam sizes, layout-engine settings, LM weights, the cropper's lines and settings |
| `output.npz` | what the engine returned for that input, when the data was frozen |
| `generated_with.json` | the commit and the versions of Python, torch, numpy, opencv, scipy and shapely that produced the data (data frozen before shapely was recorded lacks it) |

Every config names its model `model.pt`. The checks run on CPU, which loads the CPU version of a model, its name with `.cpu` appended (`pero_ocr/utils/paths.py`, `model_path`), so every frozen model is `model.pt.cpu` (`regenerate.py` deletes the `model.pt` that `test/tiny_models.py` writes next to it).

## How outputs are compared

Text, integers and crops (uint8) must match exactly; floats (logits, baselines, log-probabilities) up to a relative and absolute tolerance of 1e-5 (`FLOAT_TOLERANCE` in `frozen_engines.py`). The frozen outputs include known bugs: for example the LM output with weight 0.4 includes the bug that `BagOfHypotheses.best_hyp()` ignores the LM weight.

## Regenerating

    python test/engines/consistency/data/regenerate.py --outputs-only cropper   # the output changed on purpose
    python test/engines/consistency/data/regenerate.py lm                       # a new engine or stand-in, or a deliberate break of the model format
    python test/engines/consistency/data/regenerate.py                          # everything

The script records the commit and library versions in each directory's `generated_with.json`. It works from any directory and always uses the `pero_ocr` of the checkout it lives in. It runs only in the basis environment (`requirements/lock.txt`) and refuses otherwise unless given `--any-environment`. The frozen models and inputs were made in the basis of their time, the legacy lock (Python 3.10, torch 2.4.1), and are kept when the basis moves, so that the checks also show that models exported with an older torch still load. When the basis moved to Python 3.12 with the newest releases (#97), only the outputs that changed were regenerated (`--outputs-only`): `layout_cnn` and `layout_postprocessing` (shapely 2.1+ simplifies polygons differently) and `cropper` (opencv 5 moves crop pixels by a few grey levels); both changes were measured at noise level on the full benchmark (#99).

## Adding a check

1. A tiny model in `test/tiny_models.py`, if the engine has a network.
2. A runner in `frozen_engines.RUNNERS`, running the engine as production configures it (seeded, with a comment, if it uses randomness).
3. The frozen input in `data/regenerate.py` (`INPUTS`, `MODELS`), with cases that reach every step production runs.
4. `test_<engine>.py` with `check('<engine>')`.
5. Its row in the table above and in `test/engines/README.md`.
6. `python test/engines/consistency/data/regenerate.py <engine>`, in the basis environment.
