# AGENTS.md

Instructions for agents changing pero-ocr. The rules for everybody are in `docs/`: read `docs/CONTRIBUTING.md` before
any change, and the document for the part you change (`docs/README.md` lists them) before changing it.

- **The repository is public.** Keep production model and machine names, benchmark performance measurements,
  internal paths, and private page data out of code, comments, docs, test data, commit messages, issues, and pull
  requests. Check the diff before every commit and every unpushed commit before a push (`docs/CONTRIBUTING.md`).
- **Benchmark consistency summaries go in the public PR.** Include each generated `summary.md` verbatim in the
  PR's `Tests` section under `GPU tier`, including its numeric differences. Add commentary alongside it when useful.
  Keep the full consistency reports and underlying records private (`docs/CONTRIBUTING.md`, "The GPU tier").
- Before changing code or tests, read `docs/testing.md`; how to run the tests: `test/README.md`.
- Before opening or updating a pull request, read `docs/CONTRIBUTING.md`, "Branches and pull requests" and "Tests":
  its description ends with a `Tests` section (the template has it). When working
  for a maintainer (with `pero-ocr-private`: the GPU tier, merging, a release), read its "For maintainers" too;
  `main` is only ever fast-forwarded, never merged into with GitHub's buttons; both `main` and `develop` are
  protected (`docs/CONTRIBUTING.md`, "Branch protection").
- Before adding, changing or removing a config option, a key of the OCR model's json or a `parse-folder` option,
  read `pero_ocr/README.md` and the relevant engine README if linked there. Update the reference that owns the option
  in the same change.
- Before changing what the OCR engines give an OCR network or read from it (the line crops, the padding, the calls,
  the json, loading the model files), read `docs/custom-models.md`, and update it and `user_scripts/check_ocr_model.py` in the
  same change.
- Before changing what pero-ocr reads or writes (PAGE XML, ALTO, logits, the other outputs), read
  `docs/input-and-output.md`, and update it in the same change.
- Before changing a dependency, a version bound in `pyproject.toml` or the lock, read `docs/dependencies.md`.
- Use `[PAGE_PARSER] TORCHSCRIPT_FUSER = no` when comparing results, unless the fuser is what you are testing.
  See `docs/CONTRIBUTING.md`, "Comparing results", for how to control the environment, page order and random ties.
- Before planning a GPU-tier run, read `pero-ocr-private`'s `AGENTS.md`, "Running a benchmark". Follow its procedure
  for using the latest release's records from the maintainers' backup. If a step is blocked, report the blocker
  in the PR (`docs/CONTRIBUTING.md`, "The GPU tier").
- Before changing the benchmark (`benchmark/`) or anything in pero-ocr that can influence what it records (an engine,
  the page parser, the cropper, the decoders, loading models), read `docs/benchmark.md`; how to run it:
  `benchmark/README.md`.
