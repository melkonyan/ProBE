from __future__ import annotations

"""
Training + prediction entrypoint for the ProBE paper artifacts.

Design goals:
- Self-contained: no dependency on internal lab packages (e.g. neraitek/nerai_utils).
- Path-driven: all inputs/outputs are provided explicitly via CLI flags.

Expected inputs:
- editors.csv: columns include editor, genotype_list, cas9_variant
- mutations.csv: column mutation
- cas9_variants.csv: column cas9_variant
- data/*.csv: train.csv, eval.csv, test.csv (optional: eval_held_out.csv)
"""

from argparse import ArgumentParser
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import torch
from transformers import EarlyStoppingCallback, Trainer, TrainingArguments

from models import BaseEditorConfig, BaseEditorDataset, BaseEditorModel
from train_utils import collect_metrics, compute_metrics, evaluate_and_plot, num_trainable_params


# =============================================================================
# Hyperparameters (same as beml/experiments/2025-12-20_ax02/train.py)
# =============================================================================
HP = {
    # Model architecture
    "hidden_size": 32,
    "num_layers": 2,
    "num_attention_heads": 4,
    "attention_dim": 64,
    # Training
    "learning_rate": 1e-3,
    "weight_decay": 5e-4,
    "per_device_train_batch_size": 32,
    "num_train_epochs": 15,
    "early_stopping_patience": 3,
}

SEED = 42


# =============================================================================
# Helpers
# =============================================================================


def _read_mutations(mutations_csv: Path) -> list[str]:
    df = pd.read_csv(mutations_csv)
    if "mutation" not in df.columns:
        raise ValueError(f"{mutations_csv}: expected column 'mutation'")
    return df["mutation"].astype(str).tolist()


def _read_variants(variants_csv: Path) -> list[str]:
    df = pd.read_csv(variants_csv)
    if "cas9_variant" not in df.columns:
        raise ValueError(f"{variants_csv}: expected column 'cas9_variant'")
    return df["cas9_variant"].astype(str).tolist()


def _resolve_defaults_from_run_dir(run_dir: Path) -> dict[str, Path]:
    """
    Convenience: infer standard file locations from a run directory.

    Expected structure:
      run_dir/
        editors.csv
        mutations.csv
        cas9_variants.csv
        data/
          train.csv, eval.csv, test.csv, (optional eval_held_out.csv)
    """
    return {
        "editors_csv": run_dir / "editors.csv",
        "mutations_csv": run_dir / "mutations.csv",
        "variants_csv": run_dir / "cas9_variants.csv",
        "data_dir": run_dir / "data",
    }


def _ensure_exists(p: Path, what: str) -> None:
    if not p.exists():
        raise FileNotFoundError(f"{what} not found: {p}")


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _build_model_config(
    mutations: list[str],
    variants: list[str],
    loss_fn: str = "mse",
) -> BaseEditorConfig:
    """Build model config using hardcoded HP constants."""
    return BaseEditorConfig(
        mutation_list=mutations,
        variant_list=variants,
        loss_fn=loss_fn,
        cas9_hidden_size=HP["hidden_size"],
        cas9_num_layers=HP["num_layers"],
        deam_hidden_size=HP["hidden_size"],
        deam_num_layers=HP["num_layers"],
        cnn_hidden_size=HP["hidden_size"],
        cnn_num_layers=HP["num_layers"],
        editor_hidden_size=HP["hidden_size"],
        editor_num_layers=HP["num_layers"],
        attention_num_heads=HP["num_attention_heads"],
        attention_dim=HP["attention_dim"],
        variant_attention_dim=HP["attention_dim"],
    )


# =============================================================================
# Training
# =============================================================================


def train_and_save(
    *,
    data_dir: Path,
    editors_csv: Path,
    mutations_csv: Path,
    variants_csv: Path,
    model_out: Path,
    eval_out: Path,
    device: str = "cpu",
    seed: int = SEED,
) -> None:
    """Train a model and save it to model_out."""
    _set_seed(seed)
    model_out.mkdir(parents=True, exist_ok=True)
    eval_out.mkdir(parents=True, exist_ok=True)

    editors = pd.read_csv(editors_csv)
    mutations = _read_mutations(mutations_csv)
    variants = _read_variants(variants_csv)

    df_train = pd.read_csv(data_dir / "train.csv")
    df_eval = pd.read_csv(data_dir / "eval.csv")

    train_ds = BaseEditorDataset(df_train, editors, mutations, variants, device=device)
    eval_ds = BaseEditorDataset(df_eval, editors, mutations, variants, device=device)

    model_cfg = _build_model_config(mutations, variants)
    model = BaseEditorModel(model_cfg, device=device)
    print(f"Trainable parameters: {num_trainable_params(model)}")
    print("Device:", next(model.parameters()).device)

    training_args = TrainingArguments(
        output_dir=str(eval_out / "trainer"),
        per_device_train_batch_size=HP["per_device_train_batch_size"],
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        seed=seed,
        metric_for_best_model="eval_loss",
        num_train_epochs=HP["num_train_epochs"],
        learning_rate=HP["learning_rate"],
        weight_decay=HP["weight_decay"],
        use_cpu=(device == "cpu"),
        dataloader_pin_memory=False,
        save_total_limit=2,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=HP["early_stopping_patience"])],
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(model_out)
    print(f"Saved model to: {model_out}")

    # metrics plot/csv
    collect_metrics(trainer, eval_out)


# =============================================================================
# Prediction
# =============================================================================


def predict_splits(
    *,
    data_dir: Path,
    editors_csv: Path,
    mutations_csv: Path,
    variants_csv: Path,
    model_dir: Path,
    pred_out: Path,
    plots_out: Optional[Path],
    device: str = "cpu",
) -> None:
    """Load a trained model and predict on train/eval/test/held_out splits."""
    pred_out.mkdir(parents=True, exist_ok=True)
    if plots_out is not None:
        plots_out.mkdir(parents=True, exist_ok=True)

    model = BaseEditorModel.from_pretrained(model_dir)
    model.to(device=device)
    editors = pd.read_csv(editors_csv)
    # Use the lists from the loaded model config for strict compatibility with pretrained weights.
    mutations = list(model.config.mutation_list)
    variants = list(model.config.variant_list)

    def _predict_one(name: str, path: Path) -> None:
        if not path.exists():
            print(f"Skipping {name}: not found: {path}")
            return
        df = pd.read_csv(path)
        ds = BaseEditorDataset(df, editors, mutations, variants, device=device)
        if plots_out is not None:
            preds = evaluate_and_plot(model, ds, plots_out, prefix=name)
        else:
            # no plots: call predict() and skip saving pngs
            from train_utils import predict as _predict

            preds, _ = _predict(model, ds, batch_size=32)
        df["edit_rate_pred"] = preds
        df.to_csv(pred_out / f"{name}_pred.csv", index=False)
        print(f"Wrote {name} predictions: {pred_out / f'{name}_pred.csv'}")

    _predict_one("train", data_dir / "train.csv")
    _predict_one("eval", data_dir / "eval.csv")
    _predict_one("test", data_dir / "test.csv")
    _predict_one("held_out", data_dir / "eval_held_out.csv")


# =============================================================================
# CLI
# =============================================================================


def main(argv: Iterable[str] | None = None) -> int:
    p = ArgumentParser()
    p.add_argument("--run_dir", type=Path, help="Optional convenience root (contains editors/mutations/variants + data/)")
    p.add_argument("--data_dir", type=Path, help="Directory containing train/eval/test CSVs")
    p.add_argument("--editors_csv", type=Path, help="Path to editors.csv")
    p.add_argument("--mutations_csv", type=Path, help="Path to mutations.csv")
    p.add_argument("--variants_csv", type=Path, help="Path to cas9_variants.csv")

    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])

    p.add_argument("--do_train", action="store_true")
    p.add_argument("--do_predict", action="store_true")

    p.add_argument("--model_out", type=Path, required=True, help="Where to save/load the exported model")
    p.add_argument("--pred_out", type=Path, required=True, help="Where to write prediction CSVs")
    p.add_argument("--eval_out", type=Path, required=True, help="Where to write metrics plots/CSVs")
    p.add_argument("--plots_out", type=Path, help="Where to write scatter plots for predictions (optional)")

    args = p.parse_args(list(argv) if argv is not None else None)

    resolved: dict[str, Path] = {}
    if args.run_dir is not None:
        resolved.update(_resolve_defaults_from_run_dir(args.run_dir))
    # explicit flags override inferred ones
    for key in ("data_dir", "editors_csv", "mutations_csv", "variants_csv"):
        v = getattr(args, key)
        if v is not None:
            resolved[key] = v

    for key in ("data_dir", "editors_csv", "mutations_csv", "variants_csv"):
        if key not in resolved:
            raise ValueError(f"Missing required argument: --{key} (or provide --run_dir)")
        _ensure_exists(resolved[key], key)

    if not args.do_train and not args.do_predict:
        raise ValueError("Nothing to do. Provide --do_train and/or --do_predict.")

    if args.do_train:
        train_and_save(
            data_dir=resolved["data_dir"],
            editors_csv=resolved["editors_csv"],
            mutations_csv=resolved["mutations_csv"],
            variants_csv=resolved["variants_csv"],
            model_out=args.model_out,
            eval_out=args.eval_out,
            seed=args.seed,
            device=args.device,
        )

    if args.do_predict:
        predict_splits(
            data_dir=resolved["data_dir"],
            editors_csv=resolved["editors_csv"],
            mutations_csv=resolved["mutations_csv"],
            variants_csv=resolved["variants_csv"],
            model_dir=args.model_out,
            pred_out=args.pred_out,
            plots_out=args.plots_out,
            device=args.device,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
