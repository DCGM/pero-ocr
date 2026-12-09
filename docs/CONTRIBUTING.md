# Contributing to pero-ocr

The rules every change to pero-ocr follows, whoever makes it. Each rule is complete here; the documents in `docs/`
explain the parts they concern, how they are built and why (`docs/README.md`). How to run the tests is in
`test/README.md`, how to run the benchmark in `benchmark/README.md`.

Everything up to "For maintainers" is for every contributor. The last section is only for the maintainers: those with
access to the private repository `pero-ocr-private`, which holds the models, benchmarks and records that are not
public. They run the GPU tier, merge pull requests and make releases.

## The repository is public

pero-ocr, its issues and its pull requests are public. Never put concrete production details into them: not into
code, comments, docs, test data, commit messages, issues or pull requests.

- **No names** of production models, machines, services or deployments, **no concrete production results or
  measurements**, no internal paths, page lists, pages or other data. General statements are fine: "tested in
  production", "known to change results in production", "a known problem in production". Keep production details in
  the maintainers' private notes (`pero-ocr-private`).
- **The generated GPU-tier consistency `summary.md` is the public exception.** Include it verbatim in the pull
  request as described in "The GPU tier" below. The full consistency report, benchmark performance measurements,
  and underlying records stay private.
- A comment or message that explains a limit or a constant (`TOLERANCES`, `HEAVY_PAGE_LIMITS`, `FRAME_CHANGE`, ...)
  says what was measured in general terms ("a
  change of libraries changes the text by a fraction of the warn limit", "rare under a change of libraries, common
  between two networks"), never the measured values, their dates or the versions compared.
- **Check before every commit, not before the push.** Published history cannot be cleaned without a force push, and
  a fix on top of unpushed commits still publishes the commits below it. Before committing, read the diff and the
  message for concrete numbers, names and paths; before pushing, check every unpushed commit
  (`git log -p origin/<branch>..HEAD`), and rewrite the ones that leak before they leave the machine.

## Branches and pull requests

- **Work happens on `develop`.** Branch from it (`git clone -b develop git@github.com:DCGM/pero-ocr.git`) and open the
  pull request into it. Never into `main`: it holds the releases, which the maintainers make.
- **The description says what the change does and why, and ends with a `Tests` section** (see "Tests" below).
  GitHub fills in the template (`.github/pull_request_template.md`) when the pull request is opened.
- **Before merging a change that can influence the benchmark's records, a maintainer runs the GPU tier** on its last
  commit: the benchmark with real models on real pages, which are not public, compared with the latest release
  (`docs/testing.md`, "The GPU tier"). The maintainer adds its result to the `Tests` section; you need to do nothing
  for it, but a change pushed after the run that can influence the records needs a new run, so say when the pull
  request is ready.
- **Say in the description when the change concerns the benchmark** (its scripts, options or records), the GPU tier,
  the basis environment or the config options of the engines: the maintainers then update `pero-ocr-private`
  ("For maintainers", below).

## Documentation

- **A change updates the documents that describe it, in the same change.** Each fact is written in one place
  (`docs/README.md`, "Where documentation goes"), so the place to update is the one that says it:
  - a config option added, changed or removed: its reference in `pero_ocr/README.md` or the engine README linked there;
  - a key of the OCR model's JSON added, changed or removed: `pero_ocr/ocr_engine/README.md`;
  - a `parse-folder` option: its `--help` and `pero_ocr/README.md`;
  - what is read or written (PAGE XML, ALTO, logits, the other outputs): `docs/input-and-output.md`, together with the
    regenerated golden files;
  - a new engine: its package README and `docs/architecture.md`;
  - a new stage or network interface: `docs/architecture.md`;
  - what the OCR engines give an OCR network or read from it (the crops, the padding, the calls, the json, loading the
    model files): `docs/custom-models.md` and, if it checks it, `check-ocr-model`;
  - a known bug or odd behaviour that a document mentions: that document, when the bug is fixed.
- **No production details in any document** (above, "The repository is public").

## Tests

- **Run `pytest` in the basis environment (`requirements/lock.txt`) after changes that can affect the suite.**
  A test that fails because of a deliberate change is updated in the same change, never deleted or loosened to make
  it pass.
- **Documentation-only changes do not require a `pytest` run.** For a documentation-only pull request, say so in
  `Tests`. For a documentation-only follow-up on a tested pull request, keep the existing results and identify the
  commit they were run on.
- **A pull request reports its checks in a `Tests` section** at the end of its description. For a test run, give the
  tested commit, the environment (including the lock and Python version when using the basis), and pytest's last
  line. Include any other checks the change needed, such as a script run by hand or a fresh install. The GPU tier
  goes under `GPU tier` ("For maintainers"). An issue that reports tests ends with the same section.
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

- **An upper bound in `pyproject.toml` only for a release that breaks something**: a crash, a failing engine test,
  worse quality on the benchmark, or no install. A release that only changes the frozen numbers (a crop pixel, a
  polygon vertex) at the same quality gets no bound: frozen results are guaranteed only in the lock. The bound carries
  a comment saying what goes wrong and in which issue; that comment is the only place that says it. A bound is
  dropped when evaluation shows it is no longer needed; everything else stays open.
- **Lower bounds** are the oldest releases that install on the oldest Python `pyproject.toml` allows and pass the CPU
  suite apart from the frozen checks.
- **Every lock pin stays inside the ranges.**
- **The lock moves only through an evaluation**, never as a routine upgrade:
  1. install the candidate versions and run the CPU suite; its consistency checks show whether any engine output or
     output format changes;
  2. record the benchmark with the same commit in both environments (free runs) and compare them: the change must
     stay at the noise level on real pages, on every engine and on the GPUs in use;
  3. recompile the lock (`requirements/lock.in`), move or add the bounds with their comments, and regenerate the
     frozen data only if the new environment becomes the basis.

## Comparing results

When comparing pero-ocr output, keep the conditions of each run reproducible and vary the factor you are testing.

- **TorchScript's fuser.** Set `[PAGE_PARSER] TORCHSCRIPT_FUSER = no` unless the fuser is what you are testing.
  With the fuser on, a model's GPU output can depend on the inputs it processed earlier in the same process.
- **The environment.** Use the same lock (`requirements/lock.txt`), device and driver for each run. If the test
  compares devices or environments, record what differs. Changes in torch, CUDA and cuDNN can affect the results
  (`docs/dependencies.md`).
- **The same pages, in the same order, in a new process**: pero-ocr keeps state from one page to the next (`LAYOUT_CNN`
  adapts its downsample, a decoder with `CARRY_H_OVER` primes a page with the page before; `docs/benchmark.md`, "Every
  page on its own"), so a page's result depends on the pages processed before it.
- **The layout breaks ties at random** (issue #100): two runs can number the regions and lines differently and order
  lines of the same height differently. Seed numpy's and Python's random generators (the benchmark seeds them per
  page from the page's name), or compare geometry and text rather than ids and order.

The benchmark does all of this for every page (the fuser off, the state reset and the generators seeded before each
page, the environment recorded and guarded): compare with its records, a free run
(`--out`) for an experiment, whenever you can (`benchmark/README.md`).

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

## For maintainers

For those with access to `pero-ocr-private`. Its `AGENTS.md` says where the models, benchmarks, registries and records
are and how a benchmark is run; this section says when.

### The GPU tier

- **A pull request that can influence the benchmark's records** (a change of pero-ocr's code, its dependencies, the
  benchmark or the configs) **is merged only after the GPU tier was run on its last commit**, compared with the
  records of the latest release:
  - into `develop`: the **develop tier**, the develop benchmark with its base registry plus the extensions for what
    the change can influence;
  - into `main` (a release, below): always the **official tier**.

  A change of documentation or tests only does not need it.
- **A change pushed after the run that can influence the records needs a new run.**
- **The base is always the latest release**, for a pull request into `develop` as for a release: the records of the
  newest release kept in the maintainers' backup. `develop` must never drift from the release unnoticed: compared
  only with the commit before it, each pull request could add a difference below the tolerances, and their sum would
  show only at the next release, with no telling where it came from. Compared with the release, every report shows
  the whole drift so far. Every pull request stands on its own: it fixes, or declares and explains, the differences
  its report shows. (The first release, with no release before it, is compared with whatever reference fits.)
- **Run it exactly as `pero-ocr-private` says** (`AGENTS.md`, "Running a benchmark"), step by step, people and
  agents alike: where the models, benchmarks, registries and the release's records come from, how the copies are
  checked, how missing base units are computed, which records are kept. **A GPU tier report against anything else
  than the latest release's records in the backup** (a branch, an earlier develop commit, records of your own,
  copies not checked against the backup) **is not a GPU tier result and must not be posted as one**; when the
  procedure cannot be followed, say so in the pull request instead of reporting a verdict.
- **The result goes into the subsection `GPU tier` of the `Tests` section** (the template has it), filled in by
  whoever ran it: the tier and the registries, a few sentences on the verdicts and the differences (for a FAIL or
  EXPECTED, why the change is right), and the `summary.md` of each consistency report (verdicts and the largest
  differences per stage, no unit names), collapsed in a `<details>` block whose summary line gives the verdict. When
  the tier is not needed, the subsection says so in one line ("not needed: documentation only"). Nothing else
  concrete: no model names, pages or paths; the full report stays with the private records (above, "The repository
  is public").

### Merging into `develop`

- **Fast-forward when you can** (recommended): rebase the pull request onto `develop`'s current tip, complete the
  required checks, and move `develop` to that commit:

      git push origin <commit>:develop

  That commit becomes `develop`'s tip. GitHub marks the pull request as merged by itself. A maintainer can
  rebase a contributor's branch when the pull request allows maintainer edits.
- **Otherwise a merge commit**, for a pull request that cannot be fast-forwarded: an old branch whose author cannot
  update it, a rebase that would rewrite work others build on. It is made locally and pushed (GitHub's merge button
  is blocked by the protection, below), and GitHub marks the pull request as merged by itself:

      git switch develop && git pull --ff-only
      git merge --no-ff origin/<branch>
      git push origin develop

- `main` is different: it is only ever fast-forwarded (below, "Releases").

### Branch protection

Two rulesets (Settings → Rules → Rulesets) hold these rules on GitHub; the repository admins are on their bypass
lists:

- **`main`**: no deletion, no force push, changes only through a pull request and no update at all except by the
  admins, who make the release fast-forward (a push of the release pull request's head, below).
- **`develop`**: no deletion, no force push, changes only through a pull request and only by the admins: they push
  the fast-forward or the merge commit above for a reviewed pull request. Everybody else opens pull requests and
  reviews.

Because only the admins may update them, GitHub's merge button is blocked on both branches, also for the admins
("Cannot update this protected ref"): every merge is a push.

### Keeping `pero-ocr-private` in step

- **A pull request into `develop` that changes what `pero-ocr-private` describes also updates it**, before or with the
  merge: the benchmark's scripts, options and records, the GPU tier, the basis environment, the config options of the
  stored engines. `pero-ocr-private` records the `develop` commit it was last checked against, and whoever works with
  it checks the pero-ocr changes since then (its `AGENTS.md`), because not every change of pero-ocr comes with its
  update.

### Releases

A release is a `develop` commit on which the official tier was run. `main` is fast-forwarded to it, so that the
release, the tip of `main`, the tag and the official records are the same commit.

1. **Prepare the release on `develop`** with an ordinary pull request: the version in `pyproject.toml` and its
   section in `CHANGELOG.md`, headed with the planned release date (`## <version> (<date>)`, not "unreleased"): the
   released commit carries it as it is.
2. **Freeze `develop`**: from now until step 5, nothing is merged into it.
3. **Open a pull request from `develop` into `main`** (`gh pr create --base main --head develop`): the review
   and the record of the release.
4. **Run the test suite and the official tier on its last commit** (as `pero-ocr-private` says: the release's
   records become the base of every tier until the next release, the develop tier included) and fill in the `Tests`
   section with its `GPU tier`. Once the release is made, its records are copied back to the maintainers' backup
   (`pero-ocr-private`, `AGENTS.md`): the only records that go there.
5. **Fast-forward `main` to that commit**, never with GitHub's merge buttons:

       git push origin <commit>:main

   Git refuses anything that is not a fast-forward. GitHub marks the pull request as merged by itself, because its
   head is now in `main`. The buttons would not keep the release on the tested commit: "Create a merge commit" adds
   a commit without records, "Rebase and merge" and "Squash and merge" re-create the commits with new hashes.
6. **Tag the commit** `v<version>` and create the GitHub Release with a copy of the version's section of
   `CHANGELOG.md`.
7. **`develop` is open again.**

`main` thus only ever moves forward to a tested `develop` commit, and nothing exists on `main` that `develop` does
not have.
