# Dependencies: the lock and pyproject.toml

For whoever installs pero-ocr, depends on it from another project, or changes a dependency, a version bound or the
lock: which library versions pero-ocr runs with, what has been tested, and how a version is allowed to move. How to
recompile the lock is in `requirements/lock.in`; how to install for the tests is in `test/README.md`.

pero-ocr's results depend on its libraries, not only on its code. torch, numpy, opencv, scipy and shapely compute
the crops, the layouts, the logits and the text, and a new release can change them slightly: an opencv release that
moves line-crop pixels by a grey level, a shapely release that moves polygons by a few pixels, a torch or cuDNN release
that finds fewer lines. Such a change is invisible in the code and still changes what pero-ocr recognizes, which
matters to deployed models that were trained and tuned on the old behaviour.

## Two ways to install, for two uses

- **pero-ocr on its own: the lock.** `requirements/lock.txt` pins one set of versions for Python 3.8, 3.9 and 3.10. It
  is the recommended way to run pero-ocr and the **basis environment**: the tests are meant to pass in it, frozen data
  and golden files are generated only in it (`docs/testing.md`; the regeneration scripts refuse otherwise), and the
  Docker image installs it.

      pip install -r requirements/lock.txt && pip install --no-deps -e .

- **pero-ocr as a dependency of another project: `pyproject.toml`.** Its ranges are the lock loosened, so that a
  project using pero-ocr can resolve it together with its own dependencies and get current releases. Installs from the
  ranges are expected to give the lock's results; the CPU suite with its consistency checks tells whether a particular
  install does.

## What has been tested

| install | tested |
|---|---|
| the lock on Python 3.10 | in production |
| the lock's variants on Python 3.8 and 3.9 | in production |
| the `pyproject.toml` ranges: the lowest bounds on Python 3.8, the newest releases on Python 3.10, and Python 3.11 to 3.13 | the CPU suite passes; not tested in production |

How this was established is in issue #94 ("Stable dependency basis").

**Python 3.14 is not tested.** `shapely<2.1` has no wheels for it, so an install builds shapely from source and needs
the GEOS headers; and torch does not support TorchScript, which pero-ocr loads every network with, on Python 3.14.
With a newer shapely forced, the CPU suite passes apart from the frozen checks that shapely 2.1 changes (issue #97).

## Bounds in pyproject.toml

- **Lower bounds** are the oldest releases known to give the lock's results.
- **Upper bounds exist only for known problems**: a release that changes results (a failing consistency check, or a
  difference in the benchmark beyond its tolerances) or does not install. Each carries a comment in `pyproject.toml`
  saying what goes wrong and in which issue; that comment is the only place that says it.
- **Everything else stays open**, so downstream projects are not held back without a reason.
- **Every lock pin stays inside the ranges.**
- **A bound is added only for a measured problem, and dropped when evaluation shows it is no longer needed.**

## Moving the lock or a bound

The lock moves only through an evaluation, as in issue #99, never as a routine upgrade:

1. Install the candidate versions and run the CPU suite. Its consistency checks show at once whether any engine output
   or output format changes (`docs/testing.md`, "Consistency checks").
2. Record the benchmark with the same commit in both environments (free runs) and compare them
   (`docs/benchmark.md`): whether the change stays at the noise level on real pages, on every engine and on the GPUs
   in use.
3. Recompile the lock (`requirements/lock.in`), move or add the bounds with their comments, and regenerate the frozen
   data only if the new environment becomes the basis (`docs/testing.md`, "Regenerating frozen data").

## Changes that are not about results

Some library changes break compatibility between environments rather than results:

- **Logits files** are pickles that name numpy's and scipy's modules. Logits written under numpy 2 (or scipy >= 1.8)
  cannot be loaded under numpy 1 (or scipy < 1.8) at all, while older logits load under the newer versions only
  through deprecated aliases. Before workers move to such versions, every reader of their logits (another worker, a
  service) has to move first, and stored logits have to be converted before the aliases are removed. The benchmark's
  consistency report warns when two environments differ so.
- **Models exported with a newer torch** do not load in an older one. The frozen test models are therefore exported in
  the basis environment, with the oldest torch every worker loads.
