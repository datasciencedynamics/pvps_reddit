"""
modeling/train.py

Fine-tune a BERT-style classifier for one outcome with bertuner:
Optuna hyperparameter search on train/val, then a final model retrained
on the best trial with the decision threshold tuned on val and metrics
reported on test. Everything is logged to MLflow under mlruns/.

Usage:
    python modeling/train.py --outcome pvps --n-trials 10
    python modeling/train.py --outcome pvps --models distilbert --n-trials 3   # CPU smoke test
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import json

import pandas as pd
import typer
from bertuner.BERTuner import BERTuneClassifier
from bertuner.constants import DEFAULT_SEARCH_SPACE_SINGLELABEL

app = typer.Typer(add_completion=False)

# short name -> Hugging Face path. distilbert is the CPU-friendly option;
# roberta-base is usually the strongest of the 512-token encoders on Reddit text.
MODEL_CHOICES = {
    "distilbert": "distilbert-base-uncased",
    "bert-base": "bert-base-uncased",
    "roberta-base": "roberta-base",
    "bioclinicalbert": "emilyalsentzer/Bio_ClinicalBERT",  # clinical-notes encoder, for comparison
}


def to_jsonable(v):
    """Coerce numpy / pandas / torch values into plain Python for JSON."""
    if isinstance(v, dict):
        return {k: to_jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [to_jsonable(x) for x in v]
    if isinstance(v, pd.Series):
        return v.to_dict()
    if isinstance(v, pd.DataFrame):
        return v.to_dict("records")
    if hasattr(v, "tolist"):          # numpy scalars/arrays, torch tensors
        return v.tolist()
    if hasattr(v, "__float__"):
        return float(v)
    return v if isinstance(v, (str, int, float, bool, type(None))) else str(v)


@app.command()
def main(
    outcome: str = typer.Option("pvps", help="Target column: pvps or regret."),
    splits_dir: Path = typer.Option(Path("data/processed/splits")),
    models_dir: Path = typer.Option(Path("models/results")),
    models: list[str] = typer.Option(["distilbert", "bert-base", "roberta-base"],
                                     help="Encoders to search over (keys of MODEL_CHOICES)."),
    n_trials: int = typer.Option(10, help="Optuna trials."),
    max_length: int = typer.Option(512, help="Token cap; p90 post is ~470 tokens."),
    optimize_metric: str = typer.Option("avg_precision", help="Optuna objective."),
    study_name: str = typer.Option(None, help="MLflow/Optuna study name."),
    seed: int = typer.Option(42),
):
    """Search, train the final model, write metrics JSON."""
    splits = {s: pd.read_csv(splits_dir / f"{s}.csv") for s in ("train", "val", "test")}
    src = splits["test"]["label_source"].iloc[0]
    typer.echo(f"test labels are {src}" + (
        "" if src in ("human", "consensus") else "  <-- placeholder, test metrics are NOT reportable"))

    out = models_dir / outcome
    out.mkdir(parents=True, exist_ok=True)
    study = study_name or f"{outcome}_bertuner"

    clf = BERTuneClassifier(
        data_splits={"train": splits["train"], "validation": splits["val"],
                     "test": splits["test"]},
        text_feature="text",
        target_cols=[outcome],
        models_dir=str(out),
        max_length=max_length,
        precision="auto",
        threshold_metric="f1",
        mlflow_tracking_uri="mlruns",
        seed=seed,
    )
    clf.initialize_model_choices({k: MODEL_CHOICES[k] for k in models})
    # the search space's "model" list must name keys of model_choices
    search_space = {**DEFAULT_SEARCH_SPACE_SINGLELABEL, "model": list(models)}
    clf.initialize_search_space(search_space)

    best = clf.optimize(n_trials=n_trials, optimize_metric=optimize_metric,
                        study_name=study)
    typer.echo(f"best {optimize_metric} on val: {best:.4f}")

    metrics, model, test_ds = clf.train_final_model()
    metrics = {k: to_jsonable(v) for k, v in metrics.items()}
    metrics["test_label_source"] = src
    (out / "final_metrics.json").write_text(json.dumps(metrics, indent=2))
    typer.echo(json.dumps(metrics, indent=2))
    typer.echo(f"model -> {out / 'final_model' / 'model'}")


if __name__ == "__main__":
    app()
