"""Regenerate the golden test fixtures from the bundled release model.

Run this only when the bundled model in ``src/probe/model/`` intentionally
changes. The committed fixtures freeze the current model's predictions so the
test suite fails if a later change silently alters them (training/serving skew).

    PYTHONPATH=src python tests/generate_fixtures.py \
        --editors_csv /path/to/editors.csv --out_dir tests/fixtures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import probe.models as M

# Fixed, arbitrary-but-valid target sites. Biology is irrelevant here; what
# matters is that the inputs are frozen so the outputs can be frozen too.
SPACERS = [
    ("GAGTCCGAGCAGAAGAAGAA", "TGGA", 5),
    ("GTCACCTCCAATGACTAGGG", "AGGT", 6),
    ("GGGTGGGGGGAGTTTGCTCC", "GGGT", 4),
]
SCREEN = "VX08"  # production default
PREFERRED_EDITORS = [
    "SpCas9-ABEmax",
    "SpCas9-ABE8e",
    "SpG-ABEmax",
    "SpRY-ABEmax",
    "SpCas9-NRCH-ABEmax",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--editors_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    model_dir = Path(M.__file__).parent / "model"
    model = M.BaseEditorModel.from_pretrained(model_dir)
    model.eval()

    all_editors = pd.read_csv(args.editors_csv)
    known = set(all_editors["editor"])
    chosen = [e for e in PREFERRED_EDITORS if e in known] or list(all_editors["editor"].head(4))

    ed = (
        all_editors[all_editors["editor"].isin(chosen)][["editor", "genotype_list", "cas9_variant"]]
        .copy()
        .drop_duplicates("editor")
    )
    ed["genotype_list"] = ed["genotype_list"].fillna("")
    deaminase_of = dict(zip(all_editors["editor"], all_editors["deaminase"]))

    rows = [
        dict(editor=e, PAM=pam, spacer=spacer, edit_position=epos,
             deaminase=deaminase_of[e], screen=SCREEN)
        for e in chosen
        for spacer, pam, epos in SPACERS
    ]
    targets = pd.DataFrame(rows)

    preds = model.predict_all(targets, ed)
    out = targets.copy()
    out["predicted_edit_rate"] = preds.values

    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    ed.to_csv(od / "editors.csv", index=False)
    targets.to_csv(od / "targets.csv", index=False)
    out.to_csv(od / "expected_predictions.csv", index=False)
    print(f"wrote {len(out)} golden rows for editors {chosen} -> {od}")


if __name__ == "__main__":
    main()
