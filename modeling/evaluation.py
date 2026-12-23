"""
modeling/evaluation.py

Evaluate the final bertuner model, the calibrated CatBoost text model,
and a TF-IDF + logistic regression baseline on the test split. Reports AUC, average precision, Brier score,
and F1 at the tuned threshold, each with a bootstrap 95% CI, plus a
calibration table. Writes test predictions and metrics to models/eval/.

Usage:
    python modeling/evaluation.py --outcome pvps
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import json

import numpy as np
import pandas as pd
import typer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, roc_auc_score)
from sklearn.pipeline import make_pipeline

app = typer.Typer(add_completion=False)


def boot_metrics(y, p, thr, n_boot=2000, seed=42):
    """Point estimate and percentile CI for AUC, AP, Brier, F1."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)

    def calc(yy, pp):
        return {"auc": roc_auc_score(yy, pp),
                "avg_precision": average_precision_score(yy, pp),
                "brier": brier_score_loss(yy, pp),
                "f1": f1_score(yy, (pp >= thr).astype(int))}

    point = calc(y, p)
    boots = {k: [] for k in point}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        for k, v in calc(y[i], p[i]).items():
            boots[k].append(v)
    return {k: {"value": point[k],
                "ci_low": float(np.percentile(boots[k], 2.5)),
                "ci_high": float(np.percentile(boots[k], 97.5))}
            for k in point}


def calibration_table(y, p, bins=5):
    """Mean predicted vs observed rate by probability quantile."""
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"], bins, labels=False, duplicates="drop")
    return (df.groupby("bin").agg(n=("y", "size"), predicted=("p", "mean"),
                                  observed=("y", "mean")).round(3))


def fmt(m):
    return "\n".join(f"  {k:<14} {v['value']:.3f}  ({v['ci_low']:.3f} to {v['ci_high']:.3f})"
                     for k, v in m.items())


@app.command()
def main(
    outcome: str = typer.Option("pvps"),
    splits_dir: Path = typer.Option(Path("data/processed/splits")),
    models_dir: Path = typer.Option(Path("models/results")),
    eval_dir: Path = typer.Option(Path("models/eval")),
    batch_size: int = typer.Option(16),
):
    """Baseline and BERT on the test split, with CIs and calibration."""
    train = pd.read_csv(splits_dir / "train.csv")
    val = pd.read_csv(splits_dir / "val.csv")
    test = pd.read_csv(splits_dir / "test.csv")
    src = test["label_source"].iloc[0]
    note = {"human": "human-adjudicated",
            "consensus": "LLM rater consensus (reportable; state the no-human-labels limitation)",
            }.get(src, "LLM placeholder, NOT reportable")
    typer.echo(f"test labels are {src}: {note}")
    out = eval_dir / outcome
    out.mkdir(parents=True, exist_ok=True)
    results = {"test_label_source": src, "n_test": int(len(test))}

    # ---- baseline: TF-IDF + logistic regression -----------------------------
    base = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000),
    )
    base.fit(pd.concat([train["text"], val["text"]]),
             pd.concat([train[outcome], val[outcome]]))
    p_base = base.predict_proba(test["text"])[:, 1]
    # threshold tuned on val for F1, same rule bertuner uses
    pv = base.predict_proba(val["text"])[:, 1]
    thr_base = max(np.linspace(0.05, 0.95, 91),
                   key=lambda t: f1_score(val[outcome], (pv >= t).astype(int)))
    results["baseline"] = boot_metrics(test[outcome], p_base, thr_base)
    results["baseline"]["threshold"] = float(thr_base)
    typer.echo(f"\nTF-IDF + LR baseline (thr {thr_base:.2f}):\n" + fmt(
        {k: v for k, v in results["baseline"].items() if k != "threshold"}))

    preds = test[["id", "subreddit", "stratum", outcome]].assign(p_baseline=p_base)

    # ---- CatBoost text model (model_tuner), calibrated ----------------------
    cat_dir = models_dir / outcome / "cat_text_only"
    if (cat_dir / "cat_text_only.cbm").exists():
        from catboost import CatBoostClassifier
        cal = json.loads((cat_dir / "calibration.json").read_text())
        cb = CatBoostClassifier()
        cb.load_model(str(cat_dir / "cat_text_only.cbm"))
        raw = cb.predict_proba(test[[cal.get("text_col", "text")]].fillna(""))[:, 1]
        p_cat = 1.0 / (1.0 + np.exp(-(cal["w"] * raw + cal["c"])))
        thr_cat = float(cal["threshold"])
        results["cat"] = boot_metrics(test[outcome], p_cat, thr_cat)
        results["cat"]["threshold"] = thr_cat
        typer.echo(f"\nCatBoost text model (thr {thr_cat:.2f}):\n" + fmt(
            {k: v for k, v in results["cat"].items() if k != "threshold"}))
        preds = preds.assign(p_cat=p_cat)
    else:
        typer.echo(f"\nno CatBoost model at {cat_dir}; run train_cat.py to include it")

    # ---- bertuner final model -----------------------------------------------
    model_dir = models_dir / outcome / "final_model" / "model"
    if model_dir.exists():
        from bertuner.Predictor import BERTunePredictor
        pred = BERTunePredictor(str(model_dir), batch_size=batch_size)
        p_bert = np.asarray(pred.predict_proba(test["text"].tolist()))
        if p_bert.ndim == 2:
            p_bert = p_bert[:, -1]
        # the predictor already loaded the tuned threshold from bertuner_config.json
        thr_bert = float(pred.threshold)
        meta = pred.config.get("model_metadata", {})
        results["bert"] = boot_metrics(test[outcome], p_bert, thr_bert)
        results["bert"]["threshold"] = thr_bert
        results["bert"]["model"] = str(meta.get("model_name", meta.get("model", "")))
        typer.echo(f"\nbertuner final model (thr {thr_bert:.2f}):\n" + fmt(
            {k: v for k, v in results["bert"].items() if k not in ("threshold", "model")}))
        typer.echo("\ncalibration, BERT:")
        typer.echo(calibration_table(test[outcome], p_bert).to_string())
        preds = preds.assign(p_bert=p_bert)
    else:
        typer.echo(f"\nno BERT model at {model_dir}; run train.py first")

    preds.to_csv(out / "test_predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    typer.echo(f"\nsaved -> {out}")


if __name__ == "__main__":
    app()
