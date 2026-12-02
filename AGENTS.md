# AGENTS.md

Instructions for agents changing pero-ocr. The rules for everybody are in `docs/`: read `docs/CONTRIBUTING.md` before
any change, and the document for the part you change (`docs/README.md` lists them) before changing it.

- **The repository is public**: never put concrete production details (model names, machines, results or
  measurements, internal paths, pages) into code, comments, docs, test data, commit messages, issues or pull requests;
  check the diff before every commit and every unpushed commit before a push (`docs/CONTRIBUTING.md`).
- Before changing code or tests, read `docs/testing.md`; how to run the tests: `test/README.md`.
- Before opening or updating a pull request, read `docs/CONTRIBUTING.md`, "Branches and pull requests" (the GPU tier
  and the `GPU tier` section of the description).
- Before adding, changing or removing a config option, a key of the OCR model's json or a `parse-folder` option,
  read `pero_ocr/README.md`, and update it in the same change.
- Before changing what pero-ocr reads or writes (PAGE XML, ALTO, logits, the other outputs), read
  `docs/input-and-output.md`, and update it in the same change.
- Before changing a dependency, a version bound in `pyproject.toml` or the lock, read `docs/dependencies.md`.
- Before changing the benchmark (`benchmark/`) or anything in pero-ocr that can influence what it records (an engine,
  the page parser, the cropper, the decoders, loading models), read `docs/benchmark.md`; how to run it:
  `benchmark/README.md`.
