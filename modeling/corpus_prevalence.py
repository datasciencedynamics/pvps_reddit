"""
modeling/corpus_prevalence.py

Corpus-level PVPS prevalence by subreddit, using epitext.

1. Calibration check: on the random-stratum posts that were never used in
   training (the random half of the test pool), compare the model's mean
   predicted probability with rater A's label rate.
2. Corpus prevalence: the mean predicted probability over every post in the
   subreddit, corrected by the model's average error from step 1, with a 95%
   interval that carries over how uncertain that error is.

Run after `make score_corpus`. Writes one CSV per step.

Usage:
    python modeling/corpus_prevalence.py --outcome pvps
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import epitext
import pandas as pd
import typer

app = typer.Typer(add_completion=False)


@app.command()
def main(
    outcome: str = typer.Option("pvps"),
    scored_file: Path = typer.Option(Path("data/processed/posts_scored.parquet")),
    sample_file: Path = typer.Option(Path("data/labels/label_sample.csv")),
    llm_file: Path = typer.Option(Path("data/labels/label_sample_llm.csv")),
    heldout_file: Path = typer.Option(Path("data/labels/human_subset.csv"),
                                      help="test pool; its posts were never trained on"),
    out_dir: Path = typer.Option(Path("data/processed")),
):
    """Calibration check and corrected corpus prevalence, by subreddit."""
    pcol, lcol = f"p_{outcome}", f"llm_{outcome}"
    scored = pd.read_parquet(scored_file)
    scored[pcol] = scored[pcol].astype("float64")

    # held-out random sample: random stratum, inside the test pool
    sample = pd.read_csv(sample_file)[["id", "stratum"]]
    labels = pd.read_csv(llm_file)[["id", lcol]]
    heldout_ids = set(pd.read_csv(heldout_file)["id"])
    held = (sample[(sample["stratum"] == "random") & sample["id"].isin(heldout_ids)]
            .merge(labels, on="id")
            .merge(scored[["id", "subreddit", pcol]], on="id")
            .dropna(subset=[lcol]))

    # 1. calibration check, overall and per subreddit
    cal = epitext.calibration_by_group(held[lcol].astype(int), held[pcol], held["subreddit"])
    typer.echo("Calibration on held-out random posts (difference = mean p - label rate):")
    typer.echo(cal.round(4).to_string(index=False))

    # 2. corrected corpus prevalence per subreddit
    rows = []
    for sub, g in held.groupby("subreddit"):
        corpus_p = scored.loc[scored["subreddit"] == sub, pcol]
        r = epitext.corpus_prevalence(corpus_p, g[lcol].astype(int), g[pcol])
        rows.append({"subreddit": sub, **r._asdict()} if hasattr(r, "_asdict")
                    else {"subreddit": sub, **vars(r)})
    prev = pd.DataFrame(rows)
    typer.echo("\nCorpus prevalence (mean probability, corrected by the held-out error):")
    typer.echo(prev.round(4).to_string(index=False))

    out_dir.mkdir(parents=True, exist_ok=True)
    cal.to_csv(out_dir / "calibration_heldout.csv", index=False)
    prev.to_csv(out_dir / "corpus_prevalence.csv", index=False)
    typer.echo(f"\nsaved -> {out_dir / 'calibration_heldout.csv'}, {out_dir / 'corpus_prevalence.csv'}")


if __name__ == "__main__":
    app()
