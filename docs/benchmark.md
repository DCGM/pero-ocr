# The benchmark

For whoever uses the benchmark (`benchmark/`) or changes anything in pero-ocr that can influence what it records: an
engine, the page parser, the line cropper, the decoders, the way models are loaded. What it is for, how it is built
and the rules that keep its records trustworthy. How to run it, its options and the layout of its files are in
`benchmark/README.md`.

## What it is for

The benchmark records what one pero-ocr commit produces with given engines on given pages, page by page and line by
line: the layouts, the line crops, the text, confidences, logits and exported files, and how long each page took and
how much GPU memory it needed. The records of a commit are kept; engines and pages can be added to them later.

Everything else is done with the records, never by running the engines again:

- **Scoring engines** (`score/score.py`): the CER of every OCR engine and decoder on the annotated lines of the
  benchmark (its test lists). For choosing and publishing models.
- **Comparing two record sets** (`consistency/consistency.py`), unit by unit, page by page and line by line:
  - two commits of pero-ocr: does a change of the code change what the engines produce? This is the GPU tier of the
    tests (`docs/testing.md`);
  - two environments (other versions of torch, numpy, opencv, ... or another machine), recorded with the same commit
    by free runs: does a change of libraries change the results? This is how dependency versions are evaluated;
  - two engines in one record set (a new network against the one it would replace): where and how much do they
    differ, and is the new one better on the references.
- **Looking at the outputs**: the exported PAGE XML, ALTO and logits of every unit, a unit's output on the lines of a
  test list side by side with the references, the pages that differ drawn as images.

The benchmarks (pages, test lists, page lists), the engines and the registries are not public. The maintainers'
private repository `pero-ocr-private` describes them and how they are run.

## How it is built

- **A benchmark** is a folder of pages: the page images and their input PAGE XML (the lines to crop), optionally test
  lists (references, one row per annotated line) and page lists (subsets of the pages). Only the pages are required;
  the lists add scoring and detail.
- **A registry** names one benchmark and the engines of each pero-ocr stage to run on it, and on which pages. Registries
  are kept apart from the benchmarks and the engines: they record which engines are benchmarked for a purpose (the
  official benchmark of every commit, a light variant, an experiment), and one benchmark can have several.
- **A unit** is one engine's run within a commit's records: a layout engine, a cropper, an OCR engine on one cropper's
  crops, a decoder on one OCR run. The records are organised by stage and unit, so that units can be added, compared
  and deleted one at a time.
- **Three separate steps.** Inference (`infer.py`) is expensive and runs once per commit and engine; scoring and
  comparison read only the records and can be repeated at any time. Inference is not a test; it records. Each step's
  script plans, runs and reports, and what a stage does is in its own module next to it (`layout.py`, `cropper.py`,
  `ocr.py`, `decoder.py`), sharing only general parts in `common.py`; the records' file format (`records.py`) is
  shared by all three.
- **Nothing is computed twice.** Each cropper crops once and the OCR engines read its crops; the decoders decode the
  stored output of the OCR runs; an OCR engine that differs from another only in a higher
  `FILTER_CONFIDENT_LINES_THRESHOLD` is derived from the other's run. A commit that changes only some stages can adopt
  the complete units of the other stages from an earlier commit's records (same machine, environment and pages; that
  the change does not touch them is the caller's claim, recorded in `adopted.json`).
- **Official and free records.** Official records are what a commit produces: a clean checkout, in a folder named by
  the commit. A free run records into any folder (other environments, uncommitted code, one's own engines or data, a
  trial on a few pages) and notes the commit, the uncommitted changes and the command of every run.

## Every page on its own

`benchmark/infer/infer.py` must process every page as if the engine processed that page alone, right after loading. A
page's records must never depend on the pages processed before it: their order, a page list, a resumed or topped-up
run, another chunk size.

Models are not reloaded per page (that would make a run far too slow). Instead every dependency between pages is wiped
out before each page:

- `start_page()` (in `benchmark/infer/common.py`) runs before every page of every engine: it restores the attributes of pero-ocr's
  objects in the parser to their values after loading (`PageState`), stops the run when a list, dict or array of
  theirs changed in place (a restore cannot undo that), and seeds numpy's and Python's random generators from the page
  name, so random tie-breaks (the layout engine's, issue #100) are the same in every run.
- A change to pero-ocr that keeps anything from one page to the next (a cache, an adapted setting, the text or state
  of the previous page, a counter that changes results), or a change of the benchmark code that does, must be reset
  there. `PageState` resets pero-ocr's object attributes by itself. State it cannot see (module globals, class
  attributes, settings or caches of torch, numpy, opencv or other libraries) is reset in `start_page()` explicitly,
  with a comment saying what and why.
- TorchScript's fuser is switched off (`TORCHSCRIPT_FUSER = no`, the only change `infer.py` makes to an engine's
  config besides the `RUN_*` switches of its stage): with it on, pero-ocr's default, a model's output on the GPU
  depends slightly on the pages processed before it in the same process.
- Check it when adding an engine or changing one: process the same pages once in a longer sequence and once each
  after other predecessors; their records must be identical (apart from the creation times in PAGE XML).

pero-ocr itself does keep state across pages in production, where one parser processes many pages: `LAYOUT_CNN`
starts every page at the downsample it adapted to on the page before, and a decoder with `CARRY_H_OVER` primes the
first line of a page with the last line of the page before. Such behaviour is recorded in issue #96 ("Weird behaviour
to fix or decide"); the benchmark resets it.

## The same conditions within the records of a benchmark

Pages are added to a benchmark's records (a resumed run, a new unit, more pages) only under the conditions they were
recorded with. Each guard can be forced by its flag, and every forced addition is noted in `<benchmark>/forced.json`:

| guard | what must be the same | flag |
|---|---|---|
| environment | the machine (hostname) and the environment (Python, packages, CUDA, cuDNN, GPU, GPU driver), and the pages | `--force-environment` |
| commit | official records: the folder is the commit (a clean checkout); a free run: the commit and uncommitted changes of its first run | `--force-commit` |
| model | a unit: its model files and config (`engine.json`) | `--force-model` |

A run holds `<benchmark>/.lock` while it adds to the records, so two runs never write the same records at once. Each
benchmark's records are self-contained (nothing is stored at the level of the commit), so different benchmarks of one
commit can be recorded by different people on different machines and their folders put together.

## What the records hold

A unit's records are its engine (`engine.json`), its outputs per page and the processing of every page (`pages.tsv`:
seconds, peak GPU memory and the counts of its stage). Keep them so:

- Everything a page produced is in that page's own files, written completely or not at all, so a page can be deleted
  and computed again, and an interrupted run loses at most the chunk of pages in progress.
- Nothing is recorded that the unit's name, its engine or its folders already say; a new piece of information goes
  where it belongs (a page's file, a column of `pages.tsv`, a folder name such as `crops.png.lmdb` or
  `alto.1in64/`), not into a general bag of fields.
- Counts in `pages.tsv` are taken where the engine works, even when they could be derived from the records later:
  they are the check of the records.
- Text is recorded as the engine wrote it (no `OUTPUT_NFC`), with full-precision confidences.
- An output a unit has covers all its pages: a run refuses to add pages to a unit without an output it already holds.

## Comparing records: how consistency judges

`consistency.py` compares every unit both record sets hold on the pages both units hold, and measures per stage how
much the new records differ from the base: the layout's regions and lines, the crops, the text, the lines lost or
added, the confidences and logits, the exported ALTO words, and on the annotated lines the CER. What each stage
measures is in its module (`benchmark/consistency/layout.py`, `cropper.py`, `ocr.py`) and listed in
`benchmark/README.md`.

- **The limits are the noise of one engine under other code.** `TOLERANCES` has a warn and a fail limit per judged
  measure; the warn limits lie above the differences a change of libraries alone gives. Each limit says in a comment
  what it was set from, in general terms (`AGENTS.md`, "Public repository").
- **A unit is judged by its total over all pages**, the only row that can fail. A page list or a page at most warns:
  it shows where the unit differs (on a small list a single line would be several per cent). A page past
  `HEAVY_PAGE_LIMITS`, which a total over many pages could dilute, is marked `HEAVY`; each such limit applies only
  to a page big enough in what it counts that noise in a line or two cannot reach it.
- **Judged and reported measures.** Measures that tell a real change apart from noise are judged; the others are
  reported to explain a verdict (whether a text change sits in a few lines or many, in uncertain places or where both
  sides were sure).
- **A deliberate change is declared**, not tolerated: `--expected` turns its FAIL into EXPECTED, and the pull request
  says why the change is right.
- **What cannot be judged is reported**: units held by one side only, a changed engine, different environments.
- **Two different engines are not judged**: the tolerances are the noise of one engine, not what two networks may
  differ by. Their comparison shows where they differ; whether the new one is better is its CER on the references, and
  for a layout, which has no references, a person's judgement.
- **Logits compatibility** is a strong warning at the top of the report when the two environments differ in it: pero-ocr's logits files are pickles that name numpy's
  and scipy's modules, and logits written under numpy 2 (or scipy >= 1.8) cannot be loaded under numpy 1 (or
  scipy < 1.8). Before workers move to such versions, every reader of their logits has to move first.
- **The reports are written for where they go.** `summary.md` (verdicts and the largest differences per stage, no
  unit names) can go into a public pull request; everything else, the pages that differ above all, shows the private
  data and stays with the private records.

## Not evaluated yet: the layout

The benchmark does not evaluate how good a layout is, neither the regions and lines nor their reading order. The
benchmarks have no reference layouts: their PAGE XML is right only for the annotated lines (their baselines), regions
and unannotated lines are missing and the order is not known to be correct, so any score would be unfair. `infer.py`
records the layout engines' PAGE XML, `score.py` does not score it, and `consistency.py` compares the layouts of two
commits with each other (regions and lines, not their order), never with a reference.

Evaluating it needs, before anything else, benchmark pages with reference layouts known to be correct: acquire them
for the existing benchmarks (regions, all lines, the reading order) or prepare a new benchmark for the layout. Then
it is added to all three: what `infer.py` records of it, how `score.py` scores it against the reference, and, for
the reading order, what `consistency.py` compares between two commits and with which tolerances.
