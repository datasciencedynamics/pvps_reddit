"""
modeling/train_cat.py

Classical text baseline: CatBoost on the raw text column (its built-in
BoW / BM25 / naive-Bayes text features), tuned with model_tuner on the
same fixed train / val / test splits that bertuner uses, so the three
models in evaluation.py are scored on identical posts.

Steps
  1. randomized search over core.config.cat_text_only_parameters, scored
     by validation AUC, with early stopping on the validation split
  2. refit the best configuration on train with early stopping on val
  3. Platt (sigmoid) calibration fitted on validation probabilities
  4. F1-tuned decision threshold on the calibrated validation probabilities
     (same rule bertuner and the TF-IDF baseline use)
  5. export the native CatBoost model (.cbm) plus calibration.json

Usage:
    python modeling/train_cat.py --outcome pvps
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import json

import numpy as np
import pandas as pd
import typer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, roc_auc_score)

from core.config import TEXT_COL, model_definitions, rstate

app = typer.Typer(add_completion=False)
MODEL_KEY = "cat_text_only"


def platt(p_raw, y):
    """Fit sigmoid(w * p_raw + c) to y on the validation split."""
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(np.asarray(p_raw).reshape(-1, 1), np.asarray(y))
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def apply_platt(p_raw, w, c):
    return 1.0 / (1.0 + np.exp(-(w * np.asarray(p_raw) + c)))


def f1_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 91)
    return float(max(grid, key=lambda t: f1_score(y, (p >= t).astype(int))))


def quick_metrics(y, p, thr):
    return {"auc": float(roc_auc_score(y, p)),
            "avg_precision": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "f1": float(f1_score(y, (p >= thr).astype(int)))}


@app.command()
def main(
    outcome: str = typer.Option("pvps"),
    splits_dir: Path = typer.Option(Path("data/processed/splits")),
    results_dir: Path = typer.Option(Path("models/results")),
    n_iter: int = typer.Option(0, help="override config n_iter (0 = use config)"),
):
    """Tune, fit, calibrate and export the CatBoost text model."""
    from model_tuner import Model

    train = pd.read_csv(splits_dir / "train.csv")
    val = pd.read_csv(splits_dir / "val.csv")
    test = pd.read_csv(splits_dir / "test.csv")
    typer.echo(f"train {len(train)}  val {len(val)}  test {len(test)}  "
               f"(test labels: {test['label_source'].iloc[0]})")

    # single text column; CatBoost reads it via text_features=[0]
    X = {k: d[[TEXT_COL]].fillna("").reset_index(drop=True)
         for k, d in {"train": train, "valid": val, "test": test}.items()}
    y = {k: d[outcome].astype(int).reset_index(drop=True)
         for k, d in {"train": train, "valid": val, "test": test}.items()}
    X_all = pd.concat([X["train"], X["valid"], X["test"]], ignore_index=True)
    y_all = pd.concat([y["train"], y["valid"], y["test"]], ignore_index=True)
    custom_splits = {"X_train": X["train"], "X_valid": X["valid"], "X_test": X["test"],
                     "y_train": y["train"], "y_valid": y["valid"], "y_test": y["test"]}

    d = model_definitions[MODEL_KEY]
    model = Model(
        name=MODEL_KEY,
        estimator_name=d["estimator_name"],
        estimator=d["clc"],
        model_type="classification",
        calibrate=False,                 # calibration is done explicitly below
        kfold=False,
        grid=d["tuned_parameters"],
        randomized_grid=d["randomized_grid"],
        n_iter=n_iter or d["n_iter"],
        scoring=["roc_auc"],
        random_state=rstate,
        stratify_y=True,
        boost_early=d["early"],
        pipeline_steps=[],
    )

    typer.echo("\nrandomized search (validation AUC)...")
    model.grid_search_param_tuning(X_all, y_all, f1_beta_tune=True, betas=[1],
                                   custom_splits=custom_splits)
    best = model.best_params_per_score["roc_auc"]
    typer.echo(f"best val AUC {best.get('score', float('nan')):.4f}")

    typer.echo("\nrefit best configuration with early stopping on val...")
    model.fit(X["train"], y["train"], validation_data=(X["valid"], y["valid"]))

    # ---- calibration and threshold on the validation split -----------------
    p_val_raw = model.predict_proba(X["valid"])[:, 1]
    w, c = platt(p_val_raw, y["valid"])
    p_val = apply_platt(p_val_raw, w, c)
    thr = f1_threshold(y["valid"], p_val)
    typer.echo(f"platt w={w:.3f} c={c:.3f}  threshold (F1 on val) {thr:.2f}  "
               f"model_tuner threshold {model.threshold['roc_auc']:.2f}")

    p_test = apply_platt(model.predict_proba(X["test"])[:, 1], w, c)
    metrics = {"val": quick_metrics(y["valid"], p_val, thr),
               "test": quick_metrics(y["test"], p_test, thr),
               "threshold": thr, "platt": {"w": w, "c": c},
               "best_params": {k: (v if isinstance(v, (int, float, str)) else str(v))
                               for k, v in best["params"].items()},
               "test_label_source": test["label_source"].iloc[0]}
    for split in ("val", "test"):
        m = metrics[split]
        typer.echo(f"{split:<5} auc {m['auc']:.3f}  ap {m['avg_precision']:.3f}  "
                   f"brier {m['brier']:.3f}  f1 {m['f1']:.3f}")

    # ---- export -------------------------------------------------------------
    out = results_dir / outcome / MODEL_KEY
    out.mkdir(parents=True, exist_ok=True)
    cb = model.estimator.named_steps[d["estimator_name"]]
    cb.save_model(str(out / f"{MODEL_KEY}.cbm"))
    (out / "calibration.json").write_text(json.dumps(
        {"method": "platt", "formula": "p = sigmoid(w * p_raw + c)",
         "w": w, "c": c, "threshold": thr, "text_col": TEXT_COL}, indent=2))
    (out / "cat_metrics.json").write_text(json.dumps(metrics, indent=2))
    typer.echo(f"\nsaved -> {out}")


if __name__ == "__main__":
    app()
