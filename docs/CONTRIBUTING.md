# Contributing to pero-ocr

The rules every change to pero-ocr follows, whoever makes it. Each rule is complete here; the documents in `docs/`
explain the parts they concern, how they are built and why (`docs/README.md`). How to run the tests is in
`test/README.md`, how to run the benchmark in `benchmark/README.md`.

## The repository is public

pero-ocr, its issues and its pull requests are public. Never put concrete production details into them: not into
code, comments, docs, test data, commit messages, issues or pull requests.

- **No names** of production models, machines, services or deployments, **no concrete production results or
  measurements**, no internal paths, page lists, pages or other data. General statements are fine: "tested in
  production", "known to change results in production", "a known problem in production". Anything concrete stays in
  the maintainers' private notes (`pero-ocr-private`).
- **Measurements on private data are production results**, including those of the GPU tier and the benchmark (its
  records, consistency reports, comparisons of environments or models). A comment or message that explains a limit or
  a constant (`TOLERANCES`, `HEAVY_PAGE_LIMITS`, `FRAME_CHANGE`, ...) says what was measured in general terms ("a
  change of libraries changes the text by a fraction of the warn limit", "rare under a change of libraries, common
  between two networks"), never the measured values, their dates or the versions compared.
- **Check before every commit, not before the push.** Published history cannot be cleaned without a force push, and
  a fix on top of unpushed commits still publishes the commits below it. Before committing, read the diff and the
  message for concrete numbers, names and paths; before pushing, check every unpushed commit
  (`git log -p origin/<branch>..HEAD`), and rewrite the ones that leak before they leave the machine.

## Branches and pull requests

- **Work happens on `develop`.** Branch from it (`git clone -b develop git@github.com:DCGM/pero-ocr.git`) and open the
  pull request into it. `master` holds the releases: a pull request into `master` is a release.
- **A pull request is merged only after the GPU tier was run on its last commit.** The GPU tier runs the benchmark
  with real models on real pages, which are not public, and compares its records with those of the target branch
  (`docs/testing.md`, "The GPU tier"):
  - into `develop`: the **develop tier**, the develop benchmark with its base registry plus the extensions for what
    the change can influence;
  - into `master`: the **official tier**.

  Which benchmarks, registries and models the tiers run, and how, is described in the maintainers' private repository
  `pero-ocr-private`. Contributors without access to it leave the GPU tier to a maintainer.
- **A change pushed after the run that can influence the records needs a new run**; a change of documentation or
  tests only does not.
- **The description says what the change does and why, and ends with a `GPU tier` section**, filled in by whoever ran
  it: the tier, the commit, the registries, a few sentences on the verdicts and the differences (for a FAIL or
  EXPECTED, why the change is right), and the `summary.md` of each consistency report (verdicts and the largest
  differences per stage, no unit names), collapsed in a `<details>` block whose summary line gives the verdict.
  Nothing else concrete: no model names, pages or paths; the full report stays with the private records.

  The section is in the template `.github/PULL_REQUEST_TEMPLATE/gpu_tier.md`. GitHub does not fill it in by itself
  (pull requests into other branches do not need it): open the pull request with `gh pr create --template
  gpu_tier.md`, or add `?template=gpu_tier.md` to the URL of the page that opens it, or copy the section.

## Documentation

- **A change updates the documents that describe it, in the same change.** Each fact is written in one place
  (`docs/README.md`, "Where documentation goes"), so the place to update is the one that says it:
  - a config option or a key of the OCR model's json added, changed or removed: `pero_ocr/README.md`;
  - a `parse-folder` option: its `--help` and `pero_ocr/README.md`;
  - what is read or written (PAGE XML, ALTO, logits, the other outputs): `docs/input-and-output.md`, together with the
    regenerated golden files;
  - a new engine, stage, network interface or output format: `docs/architecture.md`;
  - a known bug or odd behaviour that a document mentions: that document, when the bug is fixed.
- **No production details in any document** (above, "The repository is public").

## Tests

- **Every change keeps `pytest` green**, in the basis environment (`requirements/lock.txt`). A test that fails because
  of a deliberate change is updated in the same change, never deleted or loosened to make it pass.
- **A test goes into the tier of what it tests**, and every test file starts with a docstring saying what it covers.
  The tiers and how to choose one are in `docs/testing.md`, "The tiers follow the call stack".
- **Every new engine gets engine tests and a consistency check**, unless it cannot have a meaningful check: its model
  is loaded by a third-party library (YOLO), or it is trivial and uses no library whose results could change
  (`REGION_WHOLE_PAGE`). Every engine has a row in `test/engines/README.md`; where a test is missing, the row says why.
- **A known bug gets a test that describes the correct behaviour**, marked `@pytest.mark.xfail(reason=...,
  strict=True)`; the reason names what is wrong. Known limits (line shapes the cropper cannot straighten yet) are
  marked the same way. When the bug is fixed the test passes, which fails the run under `strict`: the fix removes the
  marker in the same change.
- **Every bug or odd behaviour found is recorded on GitHub** (DCGM/pero-ocr): in its own issue, or in the plan issue
  #96, under "Bugs found by the test suite" (pinned by an `xfail`) or "Weird behaviour to fix or decide". Keep the
  test paths there current when tests move.
- **Behaviour that is odd but not decided to be wrong** is pinned as current behaviour only when it matters for
  reproducibility, with a docstring pointing to #96.

### Consistency checks

The consistency checks compare the current code with committed snapshots of what earlier code produced:
`test/engines/consistency/` runs every engine with a frozen model on a frozen input and requires the frozen output;
`test/io/consistency/` requires the committed golden PAGE XML, ALTO and logits files. Why they exist:
`docs/testing.md`, "Consistency checks".

Writing a check:

- **Run the engine as production configures it**, on inputs that reach every step production runs. The inputs are
  cases the current code handles; cases it cannot handle yet are known bugs or limits with `xfail` tests in the
  general tests, added to the check when the code learns them. The inputs are committed, not generated in the check,
  so that a check depends only on the engine it checks.
- **Exact comparison.** Text, integers and crops must match exactly; floats up to 1e-5, which ignores the last bits
  of float arithmetic that differ between builds, but no change of behaviour.
- **The snapshots record current behaviour, not ideal behaviour**, known bugs included. Fixing such a bug changes the
  output on purpose; for an IO flaw both its `xfail` test and the check fail, so the fix removes the marker and
  regenerates the data, and the format change is visible in review.
- **Frozen data must be reproducible**: an engine that uses randomness is seeded in its runner, with a comment saying
  why.
- **One class per tiny model network, upgraded in place.** When a test needs a code path a tiny model cannot reach,
  the model is upgraded, never an old and a new class side by side; its frozen data follows (below).

Regenerating the frozen data:

- **A `data/` folder is written only by its `regenerate.py`**, never by hand; pytest only compares.
- **Only in the basis environment** (the scripts refuse otherwise): the tiny models are then exported with the oldest
  torch every worker loads (a model exported with a newer torch does not load in an older one), and the outputs are
  what the live workers produce.
- **Only after a deliberate change, only the engines it concerns**, committed together with the change. Never
  regenerate to make a failing check pass: find out what changed first.
- **The output changes on purpose** (a fixed bug, a new format, a better cropper): regenerate the outputs only
  (`--outputs-only`). The frozen model and input stay, so the model stays old and keeps checking that old models
  load.
- **The model format breaks on purpose** (models have to be re-exported), or a tiny model is upgraded: regenerate the
  engine completely. Until the model is old again, its check then compares the current code with itself.
- **A stand-in that is genuinely old** (made by an older torch or pero-ocr) is not regenerated completely when its
  class is upgraded: the upgrade adds a new `data/<engine>_<variant>/` with its own check, and the old folder keeps
  guarding that a real past export still loads and gives the same output.

When a check fails:

1. Read the failure: it lists every output that changed (for IO, the diff against the committed file).
2. **Not intended**: fix the code, or bound the library version that caused it (below, "Dependencies"): deployed
   models and the consumers of the output depend on the old behaviour.
3. **Intended**:
   - a model no longer loads: this breaks every deployed model of that kind. Announce it, have the production models
     re-exported, then regenerate the engine completely;
   - an engine's output changed: the models were trained on the old crops and tuned with the old decoding, so check
     the change on real pages first (the GPU tier), then regenerate with `--outputs-only`;
   - an output format changed: regenerate the golden files, review their diff, and say in the commit message or the
     pull request that consumers of the output may need to adapt.

## Dependencies

pero-ocr is installed in two ways: from the lock (`requirements/lock.txt`), the basis environment, or from the ranges
in `pyproject.toml`, when another project depends on it (`docs/dependencies.md`).

- **A bound in `pyproject.toml` only for a measured problem**: a release that changes results (a failing consistency
  check, or a difference in the benchmark beyond its tolerances) or does not install. The bound carries a comment
  saying what goes wrong and in which issue; that comment is the only place that says it. A bound is dropped when
  evaluation shows it is no longer needed; everything else stays open.
- **Lower bounds** are the oldest releases known to give the lock's results.
- **Every lock pin stays inside the ranges.**
- **The lock moves only through an evaluation**, never as a routine upgrade:
  1. install the candidate versions and run the CPU suite; its consistency checks show whether any engine output or
     output format changes;
  2. record the benchmark with the same commit in both environments (free runs) and compare them: the change must
     stay at the noise level on real pages, on every engine and on the GPUs in use;
  3. recompile the lock (`requirements/lock.in`), move or add the bounds with their comments, and regenerate the
     frozen data only if the new environment becomes the basis.

## The benchmark

The benchmark (`benchmark/`) records what a commit produces, page by page; the GPU tier and the evaluation of
dependencies rely on its records (`docs/benchmark.md`).

- **A page's records never depend on the pages processed before it**: their order, a page list, a resumed or
  topped-up run, another chunk size. This holds for every change to pero-ocr or to the benchmark that can influence
  what the benchmark records: an engine, the page parser, the line cropper, the decoders, the way models are loaded.
- **State kept from one page to the next is reset before every page**, in `start_page()`
  (`benchmark/infer/common.py`): a cache, an adapted setting, the text or state of the previous page, a counter that
  changes results. `PageState` resets the attributes of pero-ocr's objects by itself; state it cannot see (module
  globals, class attributes, settings or caches of torch, numpy, opencv or other libraries) is reset there
  explicitly, with a comment saying what and why.
- **Check it when adding an engine or changing one**: process the same pages once in a longer sequence and once each
  after other predecessors; their records must be identical (apart from the creation times in PAGE XML).
