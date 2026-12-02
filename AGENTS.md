# AGENTS.md

Instructions for agents changing pero-ocr. The general rules, for people as well, are in `docs/` (`docs/README.md` lists them, and says where documentation goes); read the one for the part you change before changing it.

## Tests

Before changing code or tests, read `docs/testing.md`: where a test goes, tiny models, consistency checks, regenerating frozen data, known bugs. How to run the tests: `test/README.md`. Every change keeps `pytest` green; a test is never deleted or loosened to make it pass.

## The GPU tier

A pull request is merged only after the GPU tier was run on its last commit, and its description ends with the `GPU
tier` section of `.github/pull_request_template.md`: read `docs/testing.md`, "The GPU tier", before opening or updating
a pull request.

## Dependencies

Before changing a dependency, a version bound in `pyproject.toml` or the lock (`requirements/lock.txt`), read
`docs/dependencies.md`: a bound only for a measured problem, with its comment; the lock moves only through evaluation.

## Public repository: no production details

pero-ocr and its GitHub issues are public. Never put concrete production details into them (code, comments, docs, test data, commit messages, issues, PRs): no names of production models, machines, services or deployments, no concrete production results or measurements, no internal paths, page lists or data. General statements are fine: "tested in production", "known to change results in production", "a known problem in production". Anything concrete stays in private notes.

- **Measurements on private data are production results**, including those of the GPU tier and the benchmark (its records, consistency reports, comparisons of environments or models). A comment or message that explains a limit or a constant (`TOLERANCES`, `HEAVY_PAGE_LIMITS`, `FRAME_CHANGE`, ...) says what was measured in general terms ("a change of libraries changes the text by a fraction of the warn limit", "rare under a change of libraries, common between two networks"), never the measured values, their dates or the versions compared. The numbers go to the maintainers' private notes (`pero-ocr-private`).
- **Check before every commit, not before the push.** Published history cannot be cleaned without a force push, and a fix on top of unpushed commits still publishes the commits below it. Before committing, read the diff and the message for concrete numbers, names and paths; before pushing, check every unpushed commit (`git log -p origin/<branch>..HEAD`), and rewrite the ones that leak before they leave the machine.

## Benchmark

Before changing the benchmark (`benchmark/`) or anything in pero-ocr that can influence what it records (an engine, the
page parser, the cropper, the decoders, loading models), read `docs/benchmark.md`; above all, a page's records must
never depend on the pages before it. How to run it: `benchmark/README.md`.
