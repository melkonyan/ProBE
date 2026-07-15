# ProBE

Production model package for **ProBE** — prediction of adenine base-editing
efficiency across Cas9 variants and deaminases.

This is the single, maintained home for the ProBE model. It is meant to be
imported as a library by downstream consumers (the serving backend, screening
pipelines, notebooks) instead of each of them copy-pasting the model code. The
paper-reproduction scripts live in a separate, frozen repo.

## Status: skeleton

The model files here are **copied as-is** from the paper repo to establish the
repository. They have not yet been refactored into a clean package. Expect:

- `src/probe/models.py` — model architecture, dataset, `predict_all`
- `src/probe/train.py` — training / prediction entry point
- `src/probe/train_utils.py` — metrics and plots

### Known follow-ups (not done yet)

- [ ] Fix imports for packaging: `train.py` uses bare `from models import ...`
      / `from train_utils import ...`, which assume `src/` is on the path rather
      than importing from the `probe` package.
- [ ] Define the public interface consumers import (e.g. `from probe import ...`).
- [ ] Decide the artifact format (weights + config + label maps + metadata) and
      a versioned export path.
- [ ] Move the categorical maps (screen / deaminase) out of module-level dicts so
      they cannot drift from the weights. Resolve the `VX08 -> 4` (production) vs
      `VX08 -> 5` (paper / as-trained) discrepancy before the first export.
- [ ] Tests, including a golden-vector check that a loaded model reproduces
      expected predictions.

## Install

```bash
poetry install
```

## Layout

```
src/probe/     the package
pyproject.toml Poetry, installable as `probe`
```
