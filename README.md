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

The package is published as a wheel to the project's Artifact Registry Python repository,
`probe-python` in `us-central1` (Google Cloud project `crispr-probe`), beside `probe-off`:

```bash
pip install keyring keyrings.google-artifactregistry-auth    # signs pip in with your gcloud login
pip install probe==1.0.0 \
  --extra-index-url https://us-central1-python.pkg.dev/crispr-probe/probe-python/simple/
```

Installing needs Artifact Registry Reader on the repository. With Poetry, add the repository
as an explicit source and name it on the dependency, as probe-web does:
`probe = {version = "1.0.0", source = "probe-python"}`.

The weights ship inside the package; `probe.load()` needs no network and no configuration.
`probe.load(path)` loads another artifact directory instead.

## Publishing a release

A release is one version in the registry, built from the commit its tag names. **A version,
once uploaded, is never replaced**: a change to the code or the weights is a new version,
even a patch. That is the point of the registry over a git tag, which can be moved and was
(`v1.0.0` was moved in place in October 2026, so a rebuild from the same pin got different
weights). Installs that lock the wheel's hash, as probe-web's does, fail rather than get a
different file.

```bash
git checkout v1.0.0
poetry build                     # dist/probe-<version>-py3-none-any.whl and the sdist
pytest                           # the golden tests, against the code and weights just built
poetry config repositories.probe-python https://us-central1-python.pkg.dev/crispr-probe/probe-python/
poetry config http-basic.probe-python oauth2accesstoken "$(gcloud auth print-access-token)"
poetry publish -r probe-python
```

The token is your own `gcloud` login's and lasts an hour; nothing is stored. Uploading needs
Artifact Registry Writer on the repository. The build is reproducible: poetry-core stamps
every file with a fixed date, so building the same commit twice gives the same bytes and the
same sha256 that consumers' lock files record.
