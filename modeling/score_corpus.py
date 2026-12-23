"""
modeling/score_corpus.py

Score every cleaned post with the final bertuner model and save the
calibrated PVPS probability per post. The notebook turns this into the
monthly trend figure.

Prevalence over the corpus should be read as the MEAN of these
probabilities (or a quantification estimate), not the share of posts
above the threshold: at a 5% base rate, thresholded counts are dominated
by false positives even for a good classifier.

Usage:
    python modeling/score_corpus.py --outcome pvps
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import numpy as np
import pandas as pd
import typer

app = typer.Typer(add_completion=False)


@app.command()
def main(
    outcome: str = typer.Option("pvps"),
    posts_file: Path = typer.Option(Path("data/processed/posts.parquet")),
    models_dir: Path = typer.Option(Path("models/results")),
    output_file: Path = typer.Option(Path("data/processed/posts_scored.parquet")),
    batch_size: int = typer.Option(32),
    chunk_size: int = typer.Option(2000, help="posts per predictor call"),
    limit: int = typer.Option(0, help="score only the first N posts (0 = all)"),
):
    """Attach p_<outcome> and pred_<outcome> to every post."""
    from bertuner.Predictor import BERTunePredictor

    posts = pd.read_parquet(posts_file)
    if limit:
        posts = posts.head(limit)
    model_dir = models_dir / outcome / "final_model" / "model"
    pred = BERTunePredictor(str(model_dir), batch_size=batch_size)
    thr = float(pred.threshold)
    typer.echo(f"{len(posts):,} posts, model {model_dir}, threshold {thr:.2f}")

    texts = posts["text"].fillna("").tolist()
    probs = []
    for start in range(0, len(texts), chunk_size):
        p = np.asarray(pred.predict_proba(texts[start:start + chunk_size]))
        probs.append(p[:, -1] if p.ndim == 2 else p)
        typer.echo(f"  {min(start + chunk_size, len(texts)):>6,} / {len(texts):,}")
    p = np.concatenate(probs)

    scored = posts[["id", "subreddit", "created_utc"]].assign(
        **{f"p_{outcome}": p, f"pred_{outcome}": (p >= thr).astype(int)})
    output_file.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(output_file, index=False)
    typer.echo(f"\nmean p_{outcome}: {p.mean():.4f}   share >= thr: {(p >= thr).mean():.4f}")
    typer.echo(scored.groupby("subreddit")[f"p_{outcome}"].mean().round(4).to_string())
    typer.echo(f"saved -> {output_file}")


if __name__ == "__main__":
    app()
