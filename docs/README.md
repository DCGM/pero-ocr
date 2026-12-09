# pero-ocr docs

General rules for working on the parts of pero-ocr: what must hold, why, and how to check it.

## Where documentation goes

Every fact is written in one place; everywhere else links to it.

| where | answers | holds |
|---|---|---|
| `README.md` (top) | what pero-ocr is and how to start | installation, a quick start, models, citation, links to the rest |
| `docs/CONTRIBUTING.md` | what every change must follow | every rule for contributors, complete, so that no other file has to be read to know them; a last section for the maintainers (the GPU tier, merging, releases) |
| `docs/<topic>.md` | what a part is, why it is built so | concepts, design, the reasons for the rules, how the part is checked |
| `<subpackage>/README.md` | how to use a part | commands, options, inputs, output layout, examples, common errors |
| `AGENTS.md` | what an agent must do, and which document to read before which work | instructions for agents only; for general rules, pointers here |
| `CHANGELOG.md` | what changed in each release | the release notes, one section per release; the GitHub Release of a version carries a copy of its section, made once when the version is released (the one exception to a single copy: release notes are not edited afterwards) |
| docstrings and comments | how a module works | the details of one module; documents point to the module instead of repeating it |

- **`docs/` or a README:** a sentence that would change when a flag or a file is renamed belongs in the README; one
  that changes only when the design changes belongs in `docs/`. A README links to `docs/` for the rules instead of
  restating them; a document in `docs/` says first for whom it is and links to the README with the how.
- **`docs/` is organised by topic, not by folder.** A topic can span several folders (testing, dependencies, the GPU
  tier).
- **`AGENTS.md` holds only what is for agents.** Rules that are useful to people as well are written in `docs/` or a
  README, and `AGENTS.md` points to them with the work they concern ("before changing anything under `benchmark/`, read
  `docs/benchmark.md`"). At most a rule that an agent breaks without noticing that a pointer applies is repeated there
  in one line. A folder whose agent instructions apply only to it can have its own `AGENTS.md`.
- **Rules for contributors go into `docs/CONTRIBUTING.md`**, stated completely; a topic document explains them and
  refers to them instead of restating them.
- **Public repository:** no document names production models, machines or deployments, or gives production results,
  internal paths or data (`docs/CONTRIBUTING.md`, "The repository is public").

## Documents

| document | for whom |
|---|---|
| [`architecture.md`](architecture.md) | whoever wants to understand pero-ocr, use it from code, or extend it: the main point, the pipeline, the page object, the stages, the output formats, how to add an engine or a format |
| [`custom-models.md`](custom-models.md) | whoever brings an OCR model of their own (trained elsewhere): the line crops it reads, how pero-ocr calls it, exporting it, its json, checking it with `check-ocr-model` |
| [`input-and-output.md`](input-and-output.md) | whoever gives pages to pero-ocr or uses what it writes: page images, PAGE XML, ALTO, logits, line images, rendered pages; what is read and what is written |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | whoever changes pero-ocr: the rules every change follows; the maintainers: the GPU tier, merging, releases |
| [`testing.md`](testing.md) | whoever changes pero-ocr or its tests: the CPU suite and its tiers, tiny models, consistency checks, known bugs |
| [`dependencies.md`](dependencies.md) | whoever installs pero-ocr, depends on it, or changes a dependency, a bound or the lock |
| [`benchmark.md`](benchmark.md) | whoever works with the benchmark (`benchmark/`) or changes anything in pero-ocr that can influence it |

The [configuration reference](../pero_ocr/README.md) links to the engine parameters in each package README. See
`test/README.md` for running tests and `benchmark/README.md` for running the benchmark.
