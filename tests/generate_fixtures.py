"""Regenerate the golden test fixtures from the bundled release model.

Run this only when the bundled model in ``src/probe/model/`` intentionally
changes. The committed fixtures freeze the current model's predictions so the
test suite fails if a later change silently alters them.

    PYTHONPATH=src python tests/generate_fixtures.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import probe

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
    model = probe.load()
    catalog = model.editors
    known = set(catalog["editor"])
    chosen = [e for e in PREFERRED_EDITORS if e in known] or list(catalog["editor"].head(4))
    deaminase_of = dict(zip(catalog["editor"], catalog["deaminase"]))

    targets = pd.DataFrame(
        [
            dict(editor=e, PAM=pam, spacer=spacer, edit_position=epos,
                 deaminase=deaminase_of[e], screen=SCREEN)
            for e in chosen
            for spacer, pam, epos in SPACERS
        ]
    )
    out = model.predict(targets)

    od = Path(__file__).parent / "fixtures"
    od.mkdir(parents=True, exist_ok=True)
    targets.to_csv(od / "targets.csv", index=False)
    out.to_csv(od / "expected_predictions.csv", index=False)
    print(f"wrote {len(out)} golden rows for editors {chosen} -> {od}")


if __name__ == "__main__":
    main()
