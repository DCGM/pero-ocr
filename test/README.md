# Tests

How to run the tests and what each folder holds. Why the suite is built this way and where a new test goes are in
`docs/testing.md`; the rules every change follows (consistency checks, frozen data, known bugs) in
`docs/CONTRIBUTING.md`.

    pip install -r requirements/lock.txt && pip install --no-deps -e .   # the basis environment (Python 3.12)
    pytest                       # everything (CPU, no models or external data, ~60 s)
    pytest -m "not slow"         # without the parse_folder.py end-to-end runs (~15 s)
    pytest -m slow               # only those
    pytest test/stages           # one tier
    pytest test/io/consistency test/engines/consistency   # only the consistency checks

`pip install -e ".[test]"` installs with whatever versions `pyproject.toml` allows instead of the lock.

## Folders

| folder | what | needs |
|---|---|---|
| `cli/` | `user_scripts/parse_folder.py` end to end: files, flags, process behaviour; `user_scripts/check_ocr_model.py` on good and broken tiny models | CPU, ~20 s |
| `page_parser/` | `PageParser` built from config: which sections run and in which order, numbered sections, what `PageParser` itself does with the result, and full production-like pipelines | CPU |
| `stages/` | every kind of config section as a stage: which engine a section builds, and what the stage does around the engine that is the same for all its engines | CPU |
| `engines/` | every engine as a black box, with all its options, driven by tiny torchscript models; YOLO with a fake ultralytics. The engines and their tests: `engines/README.md` | CPU |
| `engines/consistency/` | every engine that can have a meaningful check still turns a frozen input into exactly the frozen output, with a frozen model where it has one (`engines/consistency/README.md`) | CPU |
| `io/` | PAGE XML / ALTO / logits: export, import (also from other tools), round trips, known bugs | CPU |
| `io/consistency/` | the exporters still write the committed golden IO files, and the committed PAGE XML still reads back (`io/consistency/README.md`) | CPU |
| `unit/` | internals in isolation: algorithms and data structures with no config section of their own (decoder internals, hypotheses, confusion networks, confidences, alignments, the page data model `PageLayout`, `RegionLayout`, `TextLine`), mirroring the `pero_ocr` package | CPU |

| config section | stage tests (`stages/`) | engines |
|---|---|---|
| `[LAYOUT_PARSER]` | `test_layout_stage.py` | one per `METHOD` (layout methods, region sorters, postprocessing) |
| `[LINE_CROPPER]` | `test_cropper_stage.py` | `EngineLineCropper` |
| `[OCR]` | `test_ocr_stage.py` | `PytorchEngineLineOCR`, `TransformerEngineLineOCR` |
| `[DECODER]` | `test_decoder_stage.py` | `GreedyDecoder`, `CTCPrefixLogRawNumpyDecoder`, the language model |

The shared helpers:

| file | what |
|---|---|
| `tiny_models.py` | the tiny torchscript stand-ins for the networks (ParseNet, CTC, transformer, reading-order transformer, brnolm LM), built fresh for each test session |
| `synthetic.py` | draws their inputs: `text_line()`, `draw_text()`, `layout_page()`, `mark_reading_order()`. Ink is bright on black; a block of ink is one character for the OCR models (its colour picks the character and how sure the model is), white blocks are text lines for ParseNet (yellow marks line ends, red bars separate regions), grey marks in the page image set the order for the reading-order model, and the language model prefers `b` after `a` |
| `fake_yolo.py` | replaces `ultralytics.YOLO` (fixture `fake_yolo`) with fixed detections; one test checks it against the real ultralytics with an untrained YOLOv8n, skipped when ultralytics is not installed |

## Adding an engine

1. Engine tests in `engines/test_<engine>.py`: the engine built directly, every option it has, as a black box.
2. If its config section kind is new, a stage file in `stages/`; otherwise add it to the stage's `METHOD` / `TYPE`
   dispatch tests.
3. A consistency check, as in `engines/consistency/README.md`, "Adding a check"; an engine without a meaningful one
   gets the reason in its row instead.
4. Its row in the engine table in `engines/README.md`, and a production-shaped pipeline in `page_parser/` if production
   will use it.
