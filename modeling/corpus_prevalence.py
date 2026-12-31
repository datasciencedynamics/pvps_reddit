"""
modeling/corpus_prevalence.py

Corpus-level PVPS prevalence by subreddit, using epitext.

1. Calibration check: on the random-stratum posts that were never used in
   training (the random half of the test pool), compare the model's mean
   predicted probability with rater A's label rate.
2. Corpus prevalence: the mean predicted probability over every post in the
   subreddit, corrected by the model's average error from step 1, with a 95%
   interval that carries over how uncertain that error is.

Both steps run twice: on all posts, and on original posts only (stories
reposted from other sites removed, by the rule in labeling/check_reposts.py).
A correction needs at least 10 held-out posts; below that, only the plain
mean is reported.

Run after `make score_corpus`. Writes one CSV per step.

Usage:
    python modeling/corpus_prevalence.py --outcome pvps
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import epitext
import numpy as np
import pandas as pd
import typer

from labeling.check_reposts import flag_reposts

app = typer.Typer(add_completion=False)
MIN_HELDOUT = 10  # epitext needs at least 10 labeled texts to correct


def as_dict(r):
    return r._asdict() if hasattr(r, "_asdict") else dict(vars(r))


@app.command()
def main(
    outcome: str = typer.Option("pvps"),
    posts_file: Path = typer.Option(Path("data/processed/posts.parquet")),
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
    reposts = flag_reposts(pd.read_parquet(posts_file)[["id", "subreddit", "text"]])
    scored = scored.merge(reposts[["id", "repost"]], on="id", how="left")
    scored["repost"] = scored["repost"].fillna(False).astype(bool)

    # held-out random sample: random stratum, inside the test pool
    sample = pd.read_csv(sample_file)[["id", "stratum"]]
    labels = pd.read_csv(llm_file)[["id", lcol]]
    heldout_ids = set(pd.read_csv(heldout_file)["id"])
    held = (sample[(sample["stratum"] == "random") & sample["id"].isin(heldout_ids)]
            .merge(labels, on="id")
            .merge(scored[["id", "subreddit", "repost", pcol]], on="id")
            .dropna(subset=[lcol]))

    cal_rows, prev_rows = [], []
    for posts_kept, keep in [("all posts", lambda d: d),
                             ("original posts", lambda d: d[~d["repost"]])]:
        h, corpus = keep(held), keep(scored)

        # 1. calibration check, overall and per subreddit
        cal = epitext.calibration_by_group(h[lcol].astype(int), h[pcol], h["subreddit"])
        cal.insert(0, "posts", posts_kept)
        cal_rows.append(cal)

        # 2. corrected corpus prevalence per subreddit
        for sub, c in corpus.groupby("subreddit"):
            g = h[h["subreddit"] == sub]
            if len(g) >= MIN_HELDOUT:
                r = as_dict(epitext.corpus_prevalence(c[pcol], g[lcol].astype(int), g[pcol]))
            else:  # too few held-out posts to correct
                r = {"mean_probability": float(c[pcol].mean()), "adjusted": np.nan,
                     "ci_low": np.nan, "ci_high": np.nan, "n_corpus": len(c), "n_checked": len(g)}
            prev_rows.append({"posts": posts_kept, "subreddit": sub, **r})

    cal = pd.concat(cal_rows, ignore_index=True)
    prev = pd.DataFrame(prev_rows)
    typer.echo("Calibration on held-out random posts (difference = mean p - label rate):")
    typer.echo(cal.round(4).to_string(index=False))
    typer.echo("\nCorpus prevalence (mean probability, corrected by the held-out error;"
               f" blank when fewer than {MIN_HELDOUT} held-out posts):")
    typer.echo(prev.round(4).to_string(index=False))

    out_dir.mkdir(parents=True, exist_ok=True)
    cal.to_csv(out_dir / "calibration_heldout.csv", index=False)
    prev.to_csv(out_dir / "corpus_prevalence.csv", index=False)
    typer.echo(f"\nsaved -> {out_dir / 'calibration_heldout.csv'}, {out_dir / 'corpus_prevalence.csv'}")


if __name__ == "__main__":
    app()
