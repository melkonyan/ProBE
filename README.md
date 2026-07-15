# ProBE

Deploy package for **ProBE** — prediction of adenine base-editing efficiency
across Cas9 variants and deaminases.

This is the single, maintained home for the deployed ProBE model. It is meant to
be imported by the serving backend (and other consumers) instead of each of them
vendoring a copy of the model code and weights. It is **inference only** — no
training code lives here. Training and paper reproduction live in separate repos.

## What's here

```
src/probe/models.py           model architecture, dataset, predict_all
src/probe/model/config.json   architecture + vocabularies for the release model
src/probe/model/model.safetensors   release model weights
pyproject.toml                Poetry, installable as `probe`
```

## The bundled release model

`src/probe/model/` is the current release checkpoint — the exact model production
serves.

- `model.safetensors` — 98,097 parameters, 396 KB
- sha256 `5b0de52084d4c5525f32eed45a186d1340ddcb0fd8f67a75164cdc3ac959fdf8`
- byte-identical to the deployed backend weights and the `db_neraitek` registry
- `config.json` uses the published editor/variant names (matches the website)

## Status: skeleton

The model code (`models.py`) is **copied as-is** from the paper repo and not yet
refactored. Known follow-ups, not done:

- [ ] Fix packaging import paths in `models.py` for clean `import probe` usage.
- [ ] Define the public interface consumers import (e.g. `from probe import load`).
- [ ] Bundle the editor metadata table needed for end-to-end `predict_all`
      (it currently carries internal `nb-c5-*` names — needs a sanitization pass
      before this repo can be public).
- [ ] Move the screen / deaminase maps out of module-level dicts into the
      artifact so they cannot drift from the weights. Resolve `VX08 -> 4`
      (production) vs `VX08 -> 5` (paper / as-trained) before re-exporting.
- [ ] Tests, incl. a golden-vector check.

### Before making this repo public

`config.json`'s `variant_list` still contains **4 internal `nb-c5-*` names**; the
other 89 are published names. Those 4 need renaming before public release.

## Install

```bash
poetry install
```
