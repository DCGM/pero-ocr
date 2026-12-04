# Testing

For whoever changes pero-ocr or its tests: how the test suite is built and why. The rules every change follows (a
green `pytest`, tests for new engines, consistency checks and their frozen data, known bugs, the `Tests` section of a
pull request, the GPU tier before a merge) are in `docs/CONTRIBUTING.md`. How to run the tests, what each folder holds and the regeneration commands are in
`test/README.md` and the READMEs next to the data (`test/engines/consistency/README.md`,
`test/io/consistency/README.md`).

## Two levels: the CPU suite and the GPU tier

- **The test suite** (`pytest`, `test/`) runs on CPU only and is for everybody: it needs no GPU, no models and no
  external data, and it has no GPU tests. It checks the code: every engine, stage and output format, and with its
  consistency checks any change of their outputs caused by the code or by a library.
- **The GPU tier** checks what the CPU suite cannot: the engines on the GPU with real models on real pages, which are
  not public. It uses the benchmark (`docs/benchmark.md`): records what the change produces and compares them with
  the records of the latest release. It runs before a pull request that can influence the records is merged (below).

The tests are meant to pass in the basis environment (`requirements/lock.txt`), in which frozen data and golden files
are also generated (below). Installs from the `pyproject.toml` ranges run the same suite; its consistency checks then
tell whether their versions change any output.

## The GPU tier

The GPU tier is the benchmark used as a test: `benchmark/infer/infer.py` records what the last commit of a pull request
produces with real models on real pages, and `benchmark/consistency/consistency.py` compares the records with those of
the latest release and fails on differences over its tolerances (`docs/benchmark.md`, "Comparing records"). Which
tier runs before which merge, and how the pull request reports it (the subsection `GPU tier` of its `Tests`
section): `docs/CONTRIBUTING.md`, "For maintainers".

## The tiers follow the call stack

`parse_folder.py` wraps `PageParser`, which runs the stages, which wrap the engines, which produce the `PageLayout`
that the IO code exports. Each tier tests its own logic and treats the tier below as a black box:

| tier | tests | builds what it tests |
|---|---|---|
| `test/cli/` | `user_scripts/parse_folder.py` as a subprocess: arguments, input listing, outputs, skipping, errors, exit codes, full runs | runs the script |
| `test/page_parser/` | what `PageParser` adds: which sections run and in which order, numbered sections, the contracts between stages (crop height, alphabets, CTC logits), what it does after the stages, pages in a row, production-shaped pipelines | `PageParser(config)` |
| `test/stages/` | one kind of config section (`[LAYOUT_PARSER]`, `[LINE_CROPPER]`, `[OCR]`, `[DECODER]`): which engine it builds (`METHOD`, `TYPE`, unknown values), the contract all its engines keep, the logic around the engine (categories, thresholds, failing lines, devices, relative paths, writing results to lines) | always through the factory (`layout_parser_factory`, `line_cropper_factory`, `ocr_factory`, `page_decoder_factory`) |
| `test/engines/` | one engine as a black box with **all** its options: a layout method, the line cropper, an OCR engine, a decoder, the language model | the engine directly (from its own config section where it reads one) |
| `test/engines/consistency/` | one engine against a frozen model, input and output | `frozen_engines.RUNNERS` |
| `test/io/` (+ `consistency/`) | PAGE XML, ALTO, logits: export, import, round trips; golden IO files | hand-built pages, `test/io/reference_layout.py` |
| `test/unit/` | internals with no config section of their own: the algorithms and data structures the engines are built from | the function or class |

Deciding where a test goes:

- It drives an engine through its public interface: `engines/`, even if it checks exact numbers. Internals of that
  engine: `unit/`.
- It is about what a config section means independently of the engine behind it, or about choosing the engine:
  `stages/`. Every kind of section has its stage file, even when the stage has one engine or no logic of its own yet,
  so that a stage that grows already has its tests in place.
- It is about how stages are wired or what one stage hands to the next: `page_parser/`.
- An engine option is tested in the engine's file, not in a higher tier. Higher tiers test their own logic and a few
  full runs.
- Files mirror each other: `engines/test_<engine>.py` and `engines/consistency/test_<engine>.py`.

## Tiny models instead of real ones

pero-ocr's engines are mostly plumbing around a network: reading the engine json, finding and loading the checkpoint,
padding and batching line crops, decoding, turning outputs into logits and confidences, building the `PageLayout`. That
plumbing is what breaks when code changes, and real models are a poor fit for testing it: they weigh hundreds of MB and
many are not public, they need a GPU to run in reasonable time, and their output is hard to predict, so a test can only
check that something came out.

pero-ocr loads every network as a torchscript file and calls it only through a fixed interface
(`docs/architecture.md`, "The networks"). So
the tests use tiny torchscript modules with the same interface (`test/tiny_models.py`: ParseNet, CTC, transformer,
reading-order transformer, brnolm LM). They go through exactly the same engine code as a real model, fit in a few KB,
run on CPU in milliseconds, and their output is a deterministic function of the input, which `test/synthetic.py` draws
(colours encode text, doubt, line ends, separators, reading order).

- **Ink is bright on black**, the inverse of real documents. The engines fill everything that is not image with zeros:
  shorter lines of a batch are padded to the longest one, the page to a size divisible by the layout downsampling, and
  the part of a line outside the page is black. Real models learned to ignore that padding, the stand-ins cannot; with
  dark ink the padding would read as text. With bright ink it is simply no ink, and the expected outputs stay exact.
- **Models loaded by a third-party library are replaced by fakes**, not by tiny models: a stand-in model file would only
  test the library. `test/fake_yolo.py` replaces `ultralytics.YOLO`; one test checks the fake against the real
  ultralytics when it is installed.
- Real models are still needed to check recognition quality: that is the benchmark's job (`docs/benchmark.md`).

## Consistency checks

The other tests check what the code does now, with expectations written in the test. That leaves two gaps:

- A model built from the current code cannot notice that the current code stopped accepting models built by an older
  one: a change to how the engine reads its json, a renamed method, or a torch release that cannot load older
  torchscript files would break deployed models while every test with fresh models passes.
- An expectation checks what its author thought of, often with a tolerance. A small change of the numbers an engine
  returns goes unnoticed, yet on real pages it changes the recognized text. A release of opencv, for example, changed
  `cv2.remap` slightly: the line crops differ by a few grey levels, which changes some characters on real pages, while
  the general cropper tests still pass.

The consistency checks close both gaps by comparing the current code with committed snapshots of what earlier code
produced:

- **`test/engines/consistency/`** runs every engine with a **frozen** model on a **frozen** input and requires exactly
  the **frozen** output. It catches models exported by older code that no longer load, and any change of an engine's
  output caused by the code or a library (torch, numpy, opencv, scipy, shapely).
- **`test/io/consistency/`** does the same for the output formats: the exporters must write exactly the committed golden
  PAGE XML, ALTO and logits files, and the committed PAGE XML must still read back. The output files are pero-ocr's
  interface; production services, downstream tools and scripts break on changes that look harmless in the code (an
  attribute, a key, a namespace, a rounding, an order). A golden file covers the whole document, so any change fails,
  including the ones nobody anticipated, and an intended change shows up in the diff for review.

How a check is written, when its frozen data is regenerated and what to do when one fails:
`docs/CONTRIBUTING.md`, "Consistency checks".
