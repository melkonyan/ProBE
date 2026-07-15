# ProBE

Prediction of adenine base-editing efficiency across Cas9 variants and deaminases.

## Install

```bash
poetry install
```

## Usage

```python
import probe

model = probe.load()
# targets: DataFrame with columns
#   [editor, PAM, spacer, edit_position, deaminase, screen]
preds = model.predict(targets)   # adds a `predicted_edit_rate` column

model.editors                    # catalog of known editors
```

`predict` uses the bundled editor catalog by default; pass `editors=` to override.

## Layout

```
src/probe/            package; public API in api.py
src/probe/model/      release checkpoint: config.json, model.safetensors, editors.csv
tests/
```

## Tests

```bash
poetry run pytest
```
