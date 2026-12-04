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

- **pero-ocr on its own: the lock.** `requirements/lock.txt` pins one set of versions for Python 3.12: the newest
  release of every dependency, except torch, which stays at 2.13 (issue #107), built for CUDA 12.9 (cuDNN 9.20; it
  needs NVIDIA driver 525 or newer and a GPU of compute capability 7.5 or newer, Turing and later). Machines with older
  GPUs or drivers run the legacy release 0.8.0 (Python 3.8 to 3.10, torch 2.4.1 for CUDA 11.8). The lock is the
  recommended way to run pero-ocr and the **basis environment**: the tests are meant to pass in it, frozen data
  and golden files are generated only in it (`docs/CONTRIBUTING.md`; the regeneration scripts refuse otherwise), and the
  Docker image installs it.

      pip install -r requirements/lock.txt && pip install --no-deps -e .

- **pero-ocr as a dependency of another project: `pyproject.toml`.** Python 3.10 or newer. Its ranges are the lock
  loosened, so that a project using pero-ocr can resolve it together with its own dependencies and get current
  releases, also on Python 3.10. Installs from the ranges work and pass the CPU suite, but only the lock is guaranteed
  to give exactly its results: other releases of opencv, shapely or torch can change crops, polygons or layouts
  slightly (the frozen consistency checks show it, below). safe-gpu, which only `--claim-gpu` of the scripts uses,
  is an optional extra: `pip install "pero-ocr[safe-gpu]"`; the lock includes it. Its floor is 2.0.0: from 2.0.0
  on safe-gpu locks another file than 1.x (`/tmp/safe_gpu/…`), so jobs on 1.x and 2.x do not wait for each other
  while claiming a GPU.

## What has been tested

| install | tested |
|---|---|
| the lock on Python 3.12 | the whole CPU suite with the frozen checks; the full benchmark against the legacy lock: issue #97 |
| the `pyproject.toml` ranges: the lowest bounds on Python 3.10 (torch 2.4.0, numpy 1.23.0, scipy 1.10.0, shapely 1.8.0, opencv 4.11) | the CPU suite passes apart from the frozen checks of the layout and the cropper (older shapely and opencv), as the rules allow |
| the `pyproject.toml` ranges: the newest releases on Python 3.10, 3.11 and 3.13 | the whole CPU suite passes, frozen checks included |
| the legacy lock (release 0.8.0) on Python 3.8 to 3.10 | in production |

How the legacy lock was established is in issue #94 ("Stable dependency basis"); the move to Python 3.12 in issue #97,
with the measurements of the newest releases in issue #99.

**Python 3.14 is not claimed.** pero-ocr installs there from wheels and the whole CPU suite passes, frozen checks
included (torch 2.13, numpy 2.5, shapely 2.2, opencv 5.1; issue #97), but torch declares TorchScript, which pero-ocr
loads every network with, unsupported on Python 3.14 ("may break"), and real models were not tried there. It follows
the move away from TorchScript (issue #107).

## Bounds and the lock

The rules for the bounds in `pyproject.toml` and for moving the lock are in `docs/CONTRIBUTING.md`, "Dependencies".
Their reasons:

- **Upper bounds only for known problems**, so that projects depending on pero-ocr are not held back without a
  reason and get current releases. Each bound's comment in `pyproject.toml` is the only record of what goes wrong
  with the releases it excludes.
- **The lock moves only through an evaluation**, because a new release can change results without any change in the
  code (above). The CPU suite's consistency checks show at once whether an engine output or an output format changes
  (`docs/testing.md`, "Consistency checks"); free benchmark runs of the same commit in both environments show
  whether the change stays at the noise level on real pages (`docs/benchmark.md`). Issue #99 is such an evaluation.

## Changes that are not about results

Some library changes break compatibility between environments rather than results:

- **Logits files** are pickles that name numpy's and scipy's modules. Logits written under numpy 2 (or scipy >= 1.8)
  cannot be loaded under numpy 1 (or scipy < 1.8) at all, while older logits load under the newer versions only
  through deprecated aliases. Before workers move to such versions, every reader of their logits (another worker, a
  service) has to move first, and stored logits have to be converted before the aliases are removed. The benchmark's
  consistency report warns when two environments differ so.
- **Models exported with a newer torch** do not load in an older one. The frozen test models were therefore exported
  with torch 2.4.1, the oldest torch `pyproject.toml` allows, and are kept when the lock moves.
