# ProBE

Deploy package for **ProBE** — prediction of adenine base-editing efficiency
across Cas9 variants and deaminases.

This is the single, maintained home for the deployed ProBE model. It is meant to
be imported by the serving backend (and other consumers) instead of each of them
vendoring a copy of the model code and weights. It is **inference only** — no
training code lives here. Training and paper reproduction live in separate repos.

## Usage

```python
import probe

model = probe.load()            # the bundled release model — no paths, no config

# targets: DataFrame with columns
#   [editor, PAM, spacer, edit_position, deaminase, screen]
preds = model.predict(targets)  # returns targets + a `predicted_edit_rate` column

model.editors                   # catalog of known editors (defaults for predict)
```

`predict` uses the bundled editor catalog by default; pass `editors=` to override.

## What's here

```
src/probe/__init__.py         public API: `probe.load`, `probe.ProBE`
src/probe/api.py              the ProBE wrapper (load / predict)
src/probe/models.py           model architecture + inference internals
src/probe/model/              bundled release artifact:
    config.json                 architecture + vocabularies
    model.safetensors           weights
    editors.csv                 editor catalog (sanitized: no internal names)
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

`models.py` (the architecture + inference internals) is **copied as-is** from the
paper repo. The public API in `api.py` wraps it so consumers never import it
directly. Known follow-ups, not done:

- [ ] Move the screen / deaminase maps out of module-level dicts in `models.py`
      into the artifact config so they cannot drift from the weights. Resolve
      `VX08 -> 4` (production) vs `VX08 -> 5` (paper / as-trained) before
      re-exporting.
- [ ] Silence the debug `print` in `BaseEditorConfig.__init__` (fires on load).

### Before making this repo public

`config.json`'s `variant_list` still contains **4 internal `nb-c5-*` names**; the
other 89 are published names. Those 4 need renaming before public release.

## Install

```bash
poetry install
```

## Tests

```bash
poetry run pytest
```

- `test_bundled_artifact_present` / `test_model_loads_with_expected_size` —
  the release checkpoint is present and loads to the expected 98,097 params.
- `test_config_vocab_consistent` — config vocabularies match their counts.
- `test_golden_predictions` — the model reproduces frozen predictions on fixed
  inputs (`tests/fixtures/`). This is the drift guard: any change that alters the
  numbers fails here. Regenerate the fixtures with `tests/generate_fixtures.py`
  only when the model intentionally changes.
