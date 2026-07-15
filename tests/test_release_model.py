"""Checks that the bundled model loads and reproduces known predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import probe

# (spacer, PAM, edit_position)
SITES = [
    ("GAGTCCGAGCAGAAGAAGAA", "TGGA", 5),
    ("GTCACCTCCAATGACTAGGG", "AGGT", 6),
    ("GGGTGGGGGGAGTTTGCTCC", "GGGT", 4),
]
# (editor, deaminase)
EDITORS = [
    ("SpCas9-ABEmax", "ABEmax"),
    ("SpCas9-ABE8e", "ABE8e"),
    ("SpG-ABEmax", "ABEmax"),
    ("SpRY-ABEmax", "ABEmax"),
    ("SpCas9-NRCH-ABEmax", "ABEmax"),
]
# Predictions for EDITORS x SITES (editor-major). Regenerate if the model changes:
#   probe.load().predict(_targets())["predicted_edit_rate"].round(6).tolist()
EXPECTED = [
    0.667334, 0.781191, 0.415958,
    0.803368, 0.839447, 0.731072,
    0.481609, 0.566412, 0.196864,
    0.141172, 0.373403, 0.079345,
    0.073891, 0.180171, 0.045663,
]


def _targets() -> pd.DataFrame:
    return pd.DataFrame(
        dict(editor=e, PAM=pam, spacer=spacer, edit_position=pos, deaminase=d, screen="VX08")
        for e, d in EDITORS
        for spacer, pam, pos in SITES
    )


@pytest.fixture(scope="module")
def model():
    return probe.load()


def test_load(model):
    assert isinstance(model, probe.ProBE)
    assert model.num_parameters == 98_097


def test_editor_catalog(model):
    assert {"editor", "genotype_list", "cas9_variant"}.issubset(model.editors.columns)


def test_predictions(model):
    preds = model.predict(_targets())["predicted_edit_rate"].to_numpy()
    np.testing.assert_allclose(preds, EXPECTED, atol=1e-4)
