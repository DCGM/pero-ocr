# AGENTS.md

Instructions for agents changing pero-ocr. The general rules, for people as well, are in `docs/` (`docs/README.md` lists them, and says where documentation goes); read the one for the part you change before changing it.

## Tests

Before changing code or tests, read `docs/testing.md`: where a test goes, tiny models, consistency checks, regenerating frozen data, known bugs. How to run the tests: `test/README.md`. Every change keeps `pytest` green; a test is never deleted or loosened to make it pass.

## The GPU tier: before a pull request is merged

The test suite above runs on CPU only and is for everybody: it needs no GPU, models or data, and has no GPU tests. Everything on the GPU is checked by the GPU tier, which runs the benchmark (`benchmark/infer/infer.py`; rules in `docs/benchmark.md`) with real models on real pages, which are not public, and compares its records with those of the target branch (`benchmark/consistency/consistency.py`, which fails on differences over its tolerances). Which benchmarks, registries and models it runs, and how, is described in the maintainers' private repository `pero-ocr-private` (its `AGENTS.md`). Contributors without access to it leave this tier to a maintainer.

- **A pull request into `develop`** is merged only after the **develop tier** was run on its last commit: the develop benchmark with its base registry, plus the extensions for what the change can influence.
- **A pull request into `master`** (a release) is merged only after the **official tier** was run on its last commit.
- A change pushed after the run that can influence the records needs a new run; a change of documentation or tests only does not.
- The description of the pull request ends with a `GPU tier` section (`.github/pull_request_template.md`): the `summary.md` of each benchmark's consistency report (verdicts and the largest differences per stage, no unit names), and for a FAIL or EXPECTED why the change is right. Nothing else concrete (the PR is public, see below): no model names, pages or paths; the full report stays with the private records.

## Dependencies: the lock and pyproject.toml

- **pero-ocr on its own: the lock.** `requirements/lock.txt` pins one set of versions for Python 3.8, 3.9 and 3.10 and is the recommended way to run pero-ocr. It is the basis environment: the tests are meant to pass in it, frozen data and golden files are generated only in it (the regeneration scripts refuse otherwise), and the Docker image installs it. The version tested in production is the lock on Python 3.10; variants on Python 3.8 and 3.9 were tested in production too (issue #94, "Stable dependency basis").
- **pero-ocr as a dependency of another project: `pyproject.toml`.** Its ranges are the lock loosened, and installs from it are expected to work as well: the CPU suite passes at both ends of the ranges (the lowest bounds on Python 3.8, the newest releases on Python 3.10) and on Python 3.11 to 3.13, but only the lock and its Python 3.8 and 3.9 variants were tested in production. Lower bounds are the oldest releases known to give the lock's results. Upper bounds exist only for known problems: a release that changes results (a failing consistency check or benchmark) or does not install; each carries a comment saying what goes wrong. Everything else stays open, so downstream projects get current releases; the CPU suite with its consistency checks tells whether they change any output.
- Every lock pin stays inside the `pyproject.toml` ranges. Add a bound only for a measured problem, drop it when evaluation shows it is not needed, and move the lock only through #99-style evaluation (`requirements/lock.in` says how to recompile it).

## Public repository: no production details

pero-ocr and its GitHub issues are public. Never put concrete production details into them (code, comments, docs, test data, commit messages, issues, PRs): no names of production models, machines, services or deployments, no concrete production results or measurements, no internal paths, page lists or data. General statements are fine: "tested in production", "known to change results in production", "a known problem in production". Anything concrete stays in private notes.

- **Measurements on private data are production results**, including those of the GPU tier and the benchmark (its records, consistency reports, comparisons of environments or models). A comment or message that explains a limit or a constant (`TOLERANCES`, `HEAVY_PAGE_LIMITS`, `FRAME_CHANGE`, ...) says what was measured in general terms ("a change of libraries changes the text by a fraction of the warn limit", "rare under a change of libraries, common between two networks"), never the measured values, their dates or the versions compared. The numbers go to the maintainers' private notes (`pero-ocr-private`).
- **Check before every commit, not before the push.** Published history cannot be cleaned without a force push, and a fix on top of unpushed commits still publishes the commits below it. Before committing, read the diff and the message for concrete numbers, names and paths; before pushing, check every unpushed commit (`git log -p origin/<branch>..HEAD`), and rewrite the ones that leak before they leave the machine.

## Benchmark: every page on its own

`benchmark/infer/infer.py` processes every page as if the engine processed it alone, right after loading: a page's records
never depend on the pages before it. Any state a change keeps from one page to the next (in pero-ocr or in the
benchmark) is wiped out before each page in `start_page()`, never by reloading the models; check it by processing the
same pages after other predecessors. The full rules for the benchmark: `docs/benchmark.md`.

