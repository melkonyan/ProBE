"""Tests for the bundled release model.

The golden test is the important one: it freezes the current model's predictions
on fixed inputs so any later change that alters them — new weights, an
architecture edit, a featurization or label-map change — fails the suite instead
of silently shipping different numbers. Regenerate fixtures with
``tests/generate_fixtures.py`` only when the model intentionally changes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import probe.models as M

PKG_DIR = Path(M.__file__).parent
MODEL_DIR = PKG_DIR / "model"
FIXTURES = Path(__file__).parent / "fixtures"

EXPECTED_PARAM_COUNT = 98_097


@pytest.fixture(scope="module")
def model():
    m = M.BaseEditorModel.from_pretrained(MODEL_DIR)
    m.eval()
    return m


def test_bundled_artifact_present():
    assert (MODEL_DIR / "config.json").exists()
    assert (MODEL_DIR / "model.safetensors").exists()


def test_model_loads_with_expected_size(model):
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == EXPECTED_PARAM_COUNT


def test_config_vocab_consistent(model):
    cfg = model.config
    assert len(cfg.variant_list) == cfg.num_cas9_variants
    assert len(cfg.mutation_list) == cfg.num_cas9_mutations


def test_golden_predictions(model):
    targets = pd.read_csv(FIXTURES / "targets.csv")
    editors = pd.read_csv(FIXTURES / "editors.csv").fillna("")
    expected = pd.read_csv(FIXTURES / "expected_predictions.csv")["predicted_edit_rate"].to_numpy()

    preds = model.predict_all(targets, editors).to_numpy()

    assert preds.shape == expected.shape
    np.testing.assert_allclose(preds, expected, atol=1e-4)
