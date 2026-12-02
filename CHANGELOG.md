# Changelog

## 0.8.0 (unreleased)

The last release for Python 3.8 to 3.10: `develop` as it was after the test suite and the documentation, released
before the bug fixes and branch merges of issue #96. The next release moves to Python 3.12 (#97).

### Installing

- **pero-ocr on its own**: `pip install -r requirements/lock.txt && pip install --no-deps .`. The lock pins one set of
  versions for Python 3.8, 3.9 and 3.10; it is tested in production on Python 3.10, variants of it on 3.8 and 3.9.
- **pero-ocr as a dependency of another project**: `pip install pero-ocr`, which takes the ranges in `pyproject.toml`
  (the lock loosened, capped only for known problems). Such installs pass the CPU test suite on Python 3.8 to 3.13,
  but are not tested in production.
- `imgaug` and `pyamg` are no longer dependencies. What the bounds mean: `docs/dependencies.md`.

### New

- **Region and line categories.** Regions and lines have a category (`text`, or a class such as a picture or a title),
  stored in PAGE XML, drawn in renders (`--output-render-category`), and used by every stage through `CATEGORIES`.
  Several layout sections can run one after the other, each on its own categories.
- **Layout**: a YOLO region detector (`LAYOUT_YOLO`, needs `ultralytics`), a transformer reading-order model
  (`REGION_SORTER_TRANSFORMER`), `CATEGORIES` for the region sorters, `DETECTION_THRESHOLD` for baseline refinement.
- **Several line croppers and OCR engines in one configuration** (`[LINE_CROPPER_<n>]`, `[OCR_<n>]`), for example one
  per category; `UPDATE_TRANSCRIPTION_BY_CONFIDENCE` keeps the more confident reading.
- **OCR**: TorchScript-exported transformers (`exported` in the model's json), with beam search (`BEAM_SIZE`,
  `BEAM_MERGING`) and models stored in bfloat16; transformers return their logits; an output substitution table in
  the model's json (`SUBSTITUTE_OUTPUT`, `SUBSTITUTE_OUTPUT_ATOMIC`).
- **Confidences**: character, line, word and page confidences, all computed from the logits.
- **ALTO**: reading ALTO (`PageLayout.from_altoxml`), ALTO 4.4 with the baseline as points, line IDs, words
  hyphenated across lines joined in `SUBS_CONTENT`.
- **PAGE XML**: more robust reading (missing polygons, points with a trailing space, a broken reading order); the
  exporters also return lxml trees (`to_pagexml_tree`, `to_altoxml_tree`).
- **Renders** can number the regions in reading order (`--output-render-order`).
- **Music**: transcribed music pages exported to MusicXML and MIDI (`user_scripts/export_music.py`).
- **`user_scripts/merge_alto.py`**: merges the lines of ALTO files into existing paragraphs.
- **`[PAGE_PARSER] TORCHSCRIPT_FUSER = no`** turns TorchScript's fuser off, so that a model's output on the GPU does
  not depend on the pages processed before it.
- **Documentation** (`docs/`, `pero_ocr/README.md` with every configuration option), a CPU test suite (`pytest`, no
  GPU, models or data needed) and a benchmark for comparing commits, environments and models (`benchmark/`).

### Fixed

- `REGION_SORTER_TRANSFORMER`: regions beyond `MAX_BBOX_COUNT` keep their original order (they came in a random
  order).
- PAGE XML: negative coordinates are clamped to 0.
- Many smaller fixes in the ALTO export, the line postprocessing and the confidence computation.

The known bugs that remain are pinned by tests and listed in #96.

### Changes in the output

The same page, exported by 0.7.0 and by 0.8.0:

- **PAGE XML**
  - A line's `custom` attribute is JSON with the heights to one decimal: `{"heights": [12.4, 4.6]}` instead of
    `heights_v2:[12.0,4.0]`. 0.8.0 still reads the old form.
  - `custom` also holds the line's and the region's `category` and a detector's `detection_confidence`.
  - A page without a reading order no longer gets an empty `ReadingOrder` element.
- **ALTO**
  - Every `TextLine` has an `ID` (`line_<line id>`).
  - Word confidences (`WC`) are rounded to two decimals (`0.99`, `1.0` instead of `1`), and computed from the
    character confidences.
  - Word boxes can differ by a pixel.
  - Words hyphenated across lines carry `SUBS_CONTENT` and `SUBS_TYPE`. `parse_folder.py` adds them only with
    `--word-splitters -` (#96).
  - A line of a non-text category is one `String` with the whole line.

### Changes that may break code using pero-ocr

Configuration files of 0.7.0 run unchanged: every new key is optional or belongs to a new engine. `parse_folder.py`
lost no option. No module was removed, and `PageLayout` and `PageParser` only gained optional arguments. Code that
goes deeper may need changes:

| 0.7.0 | 0.8.0 | affects |
|---|---|---|
| `layout_parser_factory(config, device, config_path, order)` took the whole config and picked `[LAYOUT_PARSER_<order>]` | takes the section itself, like the other factories (`line_cropper_factory` also gained an optional `device`) | code building layout engines without `PageParser` |
| `TextLine(id, baseline, polygon, heights, transcription, logits, crop, characters, logit_coords, transcription_confidence, index)` | `character_confidences` inserted before `transcription_confidence`; `category` added at the end | calls passing more than nine arguments by position |
| `RegionLayout.to_page_xml`, `PageLayout.reading_order_to_page_xml` | renamed `to_pagexml`, `reading_order_to_pagexml` | code writing PAGE XML elements itself |
| `core.layout.get_coords_form_page_xml`, `core.layout.get_region_from_page_xml` | `get_coords_from_pagexml`; regions are read by `RegionLayout.from_pagexml` | the same |
| `PageParser.compute_line_confidence`, `PageParser.update_confidences`, `core.confidence_estimation.get_line_confidence` | removed; confidences come from `TextLine.calculate_confidences` | code computing line confidences itself |
| a PAGE XML consumer parsing `custom="heights_v2:[...]"` | `custom` is JSON (above) | tools reading pero-ocr's PAGE XML |
