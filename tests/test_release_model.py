"""Tests for the bundled release model, driven through the public API.

The golden test is the important one: it loads the bundled model with
``probe.load()`` and asserts it reproduces frozen predictions on fixed inputs —
the drift guard against silent weight / architecture / label-map changes.
Regenerate fixtures with ``tests/generate_fixtures.py`` only when the model
intentionally changes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import probe

FIXTURES = Path(__file__).parent / "fixtures"
EXPECTED_PARAM_COUNT = 98_097


@pytest.fixture(scope="module")
def model():
    return probe.load()


def test_load_returns_probe(model):
    assert isinstance(model, probe.ProBE)


def test_expected_size(model):
    assert model.num_parameters == EXPECTED_PARAM_COUNT


def test_config_vocab_consistent(model):
    cfg = model.config
    assert len(cfg.variant_list) == cfg.num_cas9_variants
    assert len(cfg.mutation_list) == cfg.num_cas9_mutations


def test_bundled_editor_catalog(model):
    editors = model.editors
    assert {"editor", "genotype_list", "cas9_variant"}.issubset(editors.columns)
    assert "internal_name" not in editors.columns  # catalog is sanitized
    assert len(editors) > 0


def test_golden_predictions(model):
    targets = pd.read_csv(FIXTURES / "targets.csv")
    expected = pd.read_csv(FIXTURES / "expected_predictions.csv")["predicted_edit_rate"].to_numpy()

    preds = model.predict(targets)["predicted_edit_rate"].to_numpy()

    assert preds.shape == expected.shape
    np.testing.assert_allclose(preds, expected, atol=1e-4)
