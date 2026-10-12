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

from probe.models import BaseEditorDataset, BaseEditorModel

_BUNDLED_MODEL_DIR = Path(__file__).parent / "model"

#: A target is the site alone. The editor supplies its own deaminase, so passing one here --
#: as the previous release required -- could build a combination that does not exist.
TARGET_COLUMNS = ["PAM", "spacer", "edit_position"]

#: The doses the model was fitted at, in pmol. Between them is interpolation along a fitted
#: line; outside them the prediction is marked `extrapolated` and is not validated.
FITTED_DOSES_PMOL = (0.2, 1.0, 5.0)

#: The default: the arm with the most signal and the ceiling nearest 1.
DEFAULT_DOSES_PMOL = (5.0,)

_BATCH = 4096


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
        targets = self._checked(targets)
        catalog = self._editors_info(editors)
        pairs = targets.merge(catalog, how="cross")
        pairs["editor_score"] = self._scores(pairs)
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

        The score is computed once per (target, editor) and the doses are swept over it, which
        is exact: the dose enters only after the editor head, so nothing upstream depends on
        it.

        The returned rate carries **no screen ceiling** -- it is the rate at a ceiling of 1.0.
        A ceiling describes what fraction of a library an assay can edit at all, which is a
        property of the assay rather than of the dose; folding one in would make two models
        incomparable and would need a ceiling for doses no assay measured.

        The cross product is the caller's to size: a thousand targets against the whole catalog
        at five doses is just under a million rows.
        """
        doses = [float(d) for d in doses]
        assert doses, "predict needs at least one dose"
        assert all(d > 0 for d in doses), f"doses must be positive pmol: {doses}"

        pairs = self.editor_score(targets, editors)
        lo, hi = min(FITTED_DOSES_PMOL), max(FITTED_DOSES_PMOL)
        scores = pairs["editor_score"].to_numpy()

        frames = []
        for dose in doses:
            frame = pairs.copy()
            frame["dose_pmol"] = dose
            frame["predicted_edit_rate"] = self._rate(scores, dose)
            frame["extrapolated"] = not (lo <= dose <= hi)
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    # -- internals ----------------------------------------------------------------

    def _checked(self, targets: pd.DataFrame) -> pd.DataFrame:
        missing = set(TARGET_COLUMNS) - set(targets.columns)
        assert not missing, f"targets is missing columns: {sorted(missing)}"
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

    def _scores(self, pairs: pd.DataFrame) -> np.ndarray:
        """`model.editor_score` over the pairs, in batches.

        The dataset wants a screen column because the model's forward does; the score is read
        before any screen is applied, so which label it is cannot matter. Any served one will
        do and the value never reaches the result.
        """
        frame = pairs.copy()
        frame["screen"] = next(iter(self._model.config.screen_map))
        dataset = BaseEditorDataset(frame, self._editors, self._model.config.variant_list)
        out = []
        for start in range(0, len(dataset), _BATCH):
            batch = torch.utils.data.default_collate(
                [dataset[i] for i in range(start, min(start + _BATCH, len(dataset)))])
            batch.pop("labels", None)
            with torch.no_grad():
                out.append(self._model.editor_score(
                    batch["pam"], batch["cas9_variant"], batch["deaminase"],
                    batch["spacer"], batch["edit_pos"]).squeeze(-1))
        return torch.cat(out).cpu().numpy()

    def _rate(self, scores: np.ndarray, pmol: float) -> np.ndarray:
        """`model.rate_at_dose` over a column of scores."""
        s = torch.as_tensor(scores, dtype=torch.float).unsqueeze(-1)
        with torch.no_grad():
            return self._model.rate_at_dose(s, pmol).squeeze(-1).numpy()


def load(path: Union[str, Path, None] = None) -> ProBE:
    """Load a ProBE model (the bundled release model by default)."""
    return ProBE.load(path)
