"""Public API for ProBE.

    import probe

    model = probe.load()
    rates = model.predict(targets)                       # every editor, at 5 pmol
    curve = model.predict(targets, editors=['SpRY-ABEmax'], doses=[0.2, 1, 5])

A target is a site: a PAM, a spacer and the position being edited. An editor is a name from
the catalog. A dose is an mRNA amount in pmol. `predict` crosses the three and returns one row
per combination.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch

from probe.models import BaseEditorModel

_BUNDLED_MODEL_DIR = Path(__file__).parent / "model"

#: A target is the site alone. The editor supplies its own deaminase, so passing one here --
#: as the previous release required -- could build a combination that does not exist.
TARGET_COLUMNS = ["PAM", "spacer", "edit_position"]

#: The doses the model was fitted at, in pmol. Between them is interpolation along a fitted
#: line; outside them the prediction is marked `extrapolated` and is not validated.
FITTED_DOSES_PMOL = (0.2, 1.0, 5.0)

#: The default: the arm with the most signal and the ceiling nearest 1.
DEFAULT_DOSES_PMOL = (5.0,)


class ProBE:
    """A loaded ProBE model together with its editor catalog."""

    def __init__(self, model: BaseEditorModel, editors: pd.DataFrame):
        model.eval()
        self._model = model
        self._editors = editors

    @classmethod
    def load(cls, path: Union[str, Path, None] = None) -> "ProBE":
        """Load a model. Defaults to the bundled release model; pass ``path`` for another
        artifact directory (config.json + model.safetensors + editors.csv)."""
        model_dir = Path(path) if path is not None else _BUNDLED_MODEL_DIR
        model = BaseEditorModel.from_pretrained(model_dir)
        editors_csv = model_dir / "editors.csv"
        assert editors_csv.is_file(), f"no editor catalog beside the weights: {editors_csv}"
        return cls(model, pd.read_csv(editors_csv))

    @property
    def editors(self) -> pd.DataFrame:
        """The editors this model can answer for: name, deaminase and Cas9 variant."""
        return self._editors.copy()

    @property
    def config(self):
        """The model configuration, including the label maps the weights were trained with."""
        return self._model.config

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self._model.parameters())

    def editor_score(self, targets: pd.DataFrame,
                     editors: Optional[Sequence[str]] = None) -> pd.DataFrame:
        """The screen-independent score for every (target, editor) pair.

        One number per pair, out of the model's editor head, before any dose or assay is
        applied. It is what the dose response is built on, and on its own it ranks editors for
        a target. It is not an editing rate -- `predict` turns it into one.
        """
        pairs = self._checked(targets).merge(self._editors_info(editors), how="cross")
        pairs["editor_score"] = self._model.score_all(pairs, self._editors).to_numpy()
        return pairs

    def predict(
        self,
        targets: pd.DataFrame,
        editors: Optional[Sequence[str]] = None,
        doses: Iterable[float] = DEFAULT_DOSES_PMOL,
    ) -> pd.DataFrame:
        """Predicted editing rate for every target, editor and dose.

        Args:
            targets: DataFrame with columns ``[PAM, spacer, edit_position]``. Its index is
                carried through as ``target_id``.
            editors: editor names from `self.editors`. Defaults to the whole catalog.
            doses: mRNA doses in pmol. Defaults to 5 pmol.

        Returns:
            One row per (target, editor, dose), with the editor's score, the predicted rate
            and whether the dose is outside the fitted range.

        The score depends on the target and the editor but not on the dose, so it is computed
        once per pair and the doses are crossed onto it. The cross product is the caller's to
        size: a thousand targets against the whole catalog at five doses is just under a
        million rows.
        """
        doses = [float(d) for d in doses]
        assert doses, "predict needs at least one dose"
        assert all(d > 0 for d in doses), f"doses must be positive pmol: {doses}"

        scores = self.editor_score(targets, editors)
        rates = scores.merge(pd.DataFrame({"dose_pmol": doses}), how="cross")
        rates["predicted_edit_rate"] = self._rate(rates)
        lo, hi = min(FITTED_DOSES_PMOL), max(FITTED_DOSES_PMOL)
        rates["extrapolated"] = (rates.dose_pmol < lo) | (rates.dose_pmol > hi)
        return rates

    # -- internals ----------------------------------------------------------------

    def _checked(self, targets: pd.DataFrame) -> pd.DataFrame:
        """The target columns, with the caller's index kept as `target_id`.

        The result is long -- one row per target, editor and dose -- and a cross merge drops
        the index, so without this there is no way to say which row came from which target.
        It is also what makes dropping the caller's other columns safe: they would collide
        with the ones added here, and `target_id` joins them back.
        """
        missing = set(TARGET_COLUMNS) - set(targets.columns)
        assert not missing, f"targets is missing columns: {sorted(missing)}"
        assert targets.index.is_unique, (
            "targets must have a unique index: it is carried through as `target_id`, which is "
            "how a result row is traced back to the target it came from.")
        out = targets[TARGET_COLUMNS].copy()
        out.insert(0, "target_id", targets.index)
        return out

    def _editors_info(self, editors: Optional[Sequence[str]]) -> pd.DataFrame:
        catalog = self._editors
        if editors is None:
            return catalog.copy()
        wanted = list(dict.fromkeys(editors))
        unknown = sorted(set(wanted) - set(catalog.editor))
        assert not unknown, (
            f"{len(unknown)} editor(s) are not in this model's catalog: {unknown[:8]}. "
            f"`model.editors` lists the {len(catalog)} it can answer for.")
        return catalog[catalog.editor.isin(wanted)].copy()

    def _rate(self, rates: pd.DataFrame) -> np.ndarray:
        """`model.rate_at_dose` over a frame carrying `editor_score` and `dose_pmol`."""
        score = torch.as_tensor(rates["editor_score"].to_numpy(),
                                dtype=torch.float).unsqueeze(-1)
        pmol = torch.as_tensor(rates["dose_pmol"].to_numpy(),
                               dtype=torch.float).unsqueeze(-1)
        with torch.no_grad():
            return self._model.rate_at_dose(score, pmol).squeeze(-1).numpy()


def load(path: Union[str, Path, None] = None) -> ProBE:
    """Load a ProBE model (the bundled release model by default)."""
    return ProBE.load(path)
