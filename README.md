# ProBE

Predicted base-editing efficiency for a target site, across the editors in
[Supplementary Table 1](https://github.com/melkonyan/probe-dev) and across mRNA dose.

```python
import pandas as pd, probe

model = probe.load()

targets = pd.DataFrame([
    ("GAGTCCGAGCAGAAGAAGAA", "TGGA", 5),
], columns=["spacer", "PAM", "edit_position"])

model.predict(targets)                                         # every editor, at 5 pmol
model.predict(targets, editors=["SpRY-ABEmax"], doses=[0.2, 1, 5])
model.editor_score(targets)                                    # rank editors, no dose
```

## What the model takes

A **target** is a site: `PAM`, `spacer`, `edit_position`. Nothing else — an editor brings its
own deaminase, so it cannot be contradicted by the caller.

An **editor** is a name from `model.editors`. A **dose** is mRNA in pmol.

`predict` crosses the three and returns one row per combination, with the target frame's index
carried through as `target_id`:

| target_id | PAM | spacer | edit_position | editor | deaminase | cas9_variant | editor_score | dose_pmol | predicted_edit_rate |
|---|---|---|---|---|---|---|---|---|---|

The cross product is yours to size: a thousand targets against the whole catalog at five doses
is just under a million rows. Pass `editors=` to narrow it.

## What the numbers mean

**`editor_score`** is the model's view of an editor on a target before any dose or assay is
applied — one number, screen-independent, which is what makes it comparable across targets.
It ranks editors. It is not a rate.

**`predicted_edit_rate`** is that score at a dose, in (0, 1). It is the rate the model expects
at a ceiling of 1.0, so it is an upper estimate of what an assay with its own detection limit
would report.

**Doses** were fitted at 0.2, 1 and 5 pmol. In between is interpolation along a fitted line;
outside is extrapolation, and the model has not been checked there.

## Editors

`model.editors` lists what can be asked for — the published names, as the paper writes them.
A name the catalog does not carry raises rather than resolving to something plausible:

```python
>>> model.predict(targets, editors=["SpCas9-dABEmax"])
AssertionError: 1 editor(s) are not in this model's catalog: ['SpCas9-dABEmax'].
`model.editors` lists the 190 it can answer for.
```

Three editors the table names are absent, because no screen measured them: `SpCas9-NATR.2`,
`SpCas9-NGNN.2`, `SpCas9-NGNN.5`.

## Changes from 0.1.0

The model, the editor names and the API all changed. Nothing written against 0.1.0 runs here.

| | 0.1.0 | 1.0.0 |
|---|---|---|
| targets | `[editor, PAM, spacer, edit_position, deaminase, screen]` | `[PAM, spacer, edit_position]` |
| editors | passed per row, inside `targets` | an argument, defaulting to the whole catalog |
| dose | not expressible | an argument |
| screen | required, and an internal label | gone |
| output | `targets` plus a column | long: target x editor x dose |
| editor names | internal | published |
| unknown editor | silently predicted as SpCas9 | raises |

The last one is [#2](https://github.com/melkonyan/ProBE/issues/2), and it matters more than it
did: the names changed, so every 0.1.0 editor name is now unknown. Under the old behaviour all
of them would have come back as SpCas9.

## Install

```bash
pip install git+https://github.com/melkonyan/ProBE.git@v1.0.0
```

The weights ship inside the package; `probe.load()` needs no network and no configuration.
`probe.load(path)` loads another artifact directory instead.
