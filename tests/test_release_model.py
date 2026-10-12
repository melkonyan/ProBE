"""What has to stay true about the bundled model.

Two kinds of check. The first is that it loads and predicts what it predicted yesterday. The
second is that the package speaks the published namespace and nothing else -- the editors here
are the ones the paper names, and an internal name reaching a user is a defect even when the
numbers behind it are right.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import probe

PACKAGE = Path(probe.__file__).parent

# (spacer, PAM, edit_position)
SITES = [
    ("GAGTCCGAGCAGAAGAAGAA", "TGGA", 5),
    ("GTCACCTCCAATGACTAGGG", "AGGT", 6),
    ("GGGTGGGGGGAGTTTGCTCC", "GGGT", 4),
]
EDITORS = ["SpCas9-ABEmax", "SpCas9-ABE8e", "SpG-ABEmax", "SpRY-ABEmax"]

# How the screens and the editor registry name things. None of it may appear in anything the
# package ships.
INTERNAL = re.compile(r"\bnb-|\bVX\d|bld_|-[dn]ABEmax\b|-[dn]ABE8e\b")


@pytest.fixture(scope="module")
def model():
    return probe.load()


@pytest.fixture(scope="module")
def targets():
    return pd.DataFrame(SITES, columns=["spacer", "PAM", "edit_position"])


def test_loads(model):
    assert isinstance(model, probe.ProBE)
    assert model.num_parameters > 0


def test_the_catalog_is_the_published_one(model):
    catalog = model.editors
    assert {"editor", "deaminase", "cas9_variant"}.issubset(catalog.columns)
    assert catalog.editor.is_unique
    offenders = [e for e in catalog.editor if INTERNAL.search(str(e))]
    assert not offenders, offenders[:8]


def test_no_internal_name_is_shipped():
    """The leak this guards is silent: a wrong name still returns a number."""
    offenders = {}
    for path in PACKAGE.rglob("*"):
        if not path.is_file() or path.suffix in {".safetensors", ".pyc", ".bin"}:
            continue
        hits = sorted(set(INTERNAL.findall(path.read_text(errors="ignore"))))
        if hits:
            offenders[path.relative_to(PACKAGE).as_posix()] = hits
    assert not offenders, offenders


def test_every_editor_resolves_to_a_variant_the_weights_know(model):
    """An editor off the variant list has no embedding row of its own (ProBE#2)."""
    known = set(model.config.variant_list)
    missing = sorted(set(model.editors.cas9_variant) - known)
    assert not missing, missing[:8]


def test_predict_crosses_targets_editors_and_doses(model, targets):
    doses = [0.2, 1.0, 5.0]
    out = model.predict(targets, editors=EDITORS, doses=doses)
    assert len(out) == len(targets) * len(EDITORS) * len(doses)
    assert {"target_id", "editor", "editor_score", "dose_pmol",
            "predicted_edit_rate"}.issubset(out.columns)
    assert set(out.target_id) == set(targets.index)
    assert out.predicted_edit_rate.between(0, 1).all()


def test_the_score_does_not_depend_on_the_dose(model, targets):
    """Which is what makes the sweep exact rather than an approximation."""
    out = model.predict(targets, editors=EDITORS, doses=[0.2, 5.0])
    per_pair = out.groupby(["target_id", "editor"]).editor_score.nunique()
    assert (per_pair == 1).all()


def test_more_dose_means_more_editing(model, targets):
    out = model.predict(targets, editors=EDITORS, doses=[0.2, 1.0, 5.0])
    wide = out.pivot_table(index=["target_id", "editor"], columns="dose_pmol",
                           values="predicted_edit_rate")
    assert (wide[0.2] <= wide[1.0]).all()
    assert (wide[1.0] <= wide[5.0]).all()


def test_predict_defaults_to_the_whole_catalog(model, targets):
    out = model.predict(targets.head(1))
    assert len(out) == len(model.editors)


def test_an_unknown_editor_is_an_error_not_a_guess(model, targets):
    """ProBE#2: an unresolvable editor used to come back as SpCas9."""
    with pytest.raises(AssertionError, match="not in this model's catalog"):
        model.predict(targets, editors=["SpCas9-dABEmax"])


def test_targets_must_carry_the_site_columns(model):
    with pytest.raises(AssertionError, match="missing columns"):
        model.predict(pd.DataFrame({"PAM": ["TGGA"]}))


def test_a_repeated_index_is_an_error(model, targets):
    """target_id is how a row is traced back to its target; repeats make it ambiguous."""
    with pytest.raises(AssertionError, match="unique index"):
        model.predict(targets.set_axis([0, 0, 1]))


def test_editor_score_matches_what_predict_reports(model, targets):
    scores = model.editor_score(targets, editors=EDITORS)
    rates = model.predict(targets, editors=EDITORS)
    merged = scores.merge(rates, on=["target_id", "editor"], suffixes=("_a", "_b"))
    np.testing.assert_allclose(merged.editor_score_a, merged.editor_score_b, atol=0)
