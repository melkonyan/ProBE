"""Public API for the ProBE deploy package.

    import probe

    model = probe.load()              # the bundled release model
    preds = model.predict(targets)    # DataFrame in, DataFrame out

Consumers use this module; they never touch the underlying model classes,
weight files, or config paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import pandas as pd

from probe.models import BaseEditorModel

# The bundled release checkpoint (config.json + model.safetensors + editors.csv).
_BUNDLED_MODEL_DIR = Path(__file__).parent / "model"

TARGET_COLUMNS = ["editor", "PAM", "spacer", "edit_position", "deaminase", "screen"]


class ProBE:
    """A loaded ProBE model together with its editor catalog."""

    def __init__(self, model: BaseEditorModel, editors: Optional[pd.DataFrame] = None):
        model.eval()
        self._model = model
        self._editors = editors

    @classmethod
    def load(cls, path: Union[str, Path, None] = None) -> "ProBE":
        """Load a ProBE model.

        With no argument, loads the release model bundled with the package. Pass
        ``path`` to load a different artifact directory (containing
        ``config.json`` + ``model.safetensors``, and optionally ``editors.csv``).
        """
        model_dir = Path(path) if path is not None else _BUNDLED_MODEL_DIR
        model = BaseEditorModel.from_pretrained(model_dir)
        editors_csv = model_dir / "editors.csv"
        editors = pd.read_csv(editors_csv) if editors_csv.exists() else None
        return cls(model, editors)

    @property
    def editors(self) -> pd.DataFrame:
        """Catalog of known editors (editor, deaminase, cas9_variant, genotype_list)."""
        if self._editors is None:
            raise RuntimeError(
                "This model has no bundled editor catalog; pass editors= to predict()."
            )
        return self._editors.copy()

    @property
    def config(self):
        """The model configuration."""
        return self._model.config

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self._model.parameters())

    def predict(
        self,
        targets: pd.DataFrame,
        editors: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Predict editing rates for a table of target sites.

        Args:
            targets: DataFrame with columns
                ``[editor, PAM, spacer, edit_position, deaminase, screen]``.
            editors: DataFrame with columns
                ``[editor, genotype_list, cas9_variant]``. Defaults to the
                bundled editor catalog.

        Returns:
            ``targets`` with an added ``predicted_edit_rate`` column.
        """
        missing = set(TARGET_COLUMNS) - set(targets.columns)
        if missing:
            raise ValueError(f"targets is missing columns: {sorted(missing)}")
        catalog = editors if editors is not None else self.editors
        preds = self._model.predict_all(targets, catalog)
        out = targets.copy()
        out["predicted_edit_rate"] = preds.values
        return out


def load(path: Union[str, Path, None] = None) -> ProBE:
    """Load a ProBE model (the bundled release model by default)."""
    return ProBE.load(path)
