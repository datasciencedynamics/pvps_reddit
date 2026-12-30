"""
labeling/check_reposts.py

Sensitivity check for reposted stories. About half of r/postvasectomypain is
stories copied from other sites ("Name: ... https://source"), and some of them
carry a metadata block that states the outcome ("Months: 12 Resolved: Yes").
Counts both, then recomputes prevalence, rater agreement and test AUC on
original posts only. Reads stored outputs; changes nothing.

The repost rule is a text pattern, so counts are approximate.

Usage:
    python labeling/check_reposts.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import numpy as np
import pandas as pd
import typer
from sklearn.metrics import roc_auc_score

from core.stats import kappa_ci, wilson

app = typer.Typer(add_completion=False)

# "Name: " within the first 40 characters, plus a link somewhere in the post
REPOST = r"(?s)^[^:]{2,40}: .*https?://"
METADATA = r"Storycodes:"


def flag_reposts(df: pd.DataFrame) -> pd.DataFrame:
    """Add boolean columns `metadata` and `repost`."""
    text = df["text"].fillna("")
    metadata = text.str.contains(METADATA)
    return df.assign(metadata=metadata, repost=metadata | text.str.contains(REPOST))


def auc_ci(y, p, n_boot: int = 2000, seed: int = 42):
    """AUC with a percentile bootstrap 95% CI."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            boots.append(roc_auc_score(y[i], p[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return roc_auc_score(y, p), lo, hi


@app.command()
def main(
    posts_file: Path = typer.Option(Path("./data/processed/posts.parquet")),
    scored_file: Path = typer.Option(Path("./data/processed/posts_scored.parquet")),
    sample_file: Path = typer.Option(Path("./data/labels/label_sample.csv")),
    file_a: Path = typer.Option(Path("./data/labels/label_sample_llm.csv")),
    file_b: Path = typer.Option(Path("./data/labels/label_sample_llm_opus.csv")),
    preds_file: Path = typer.Option(Path("./models/eval/pvps/test_predictions.csv")),
):
    # ---- 1. how many reposts are there? --------------------------------------
    posts = flag_reposts(pd.read_parquet(posts_file)[["id", "subreddit", "text"]])
    scores = pd.read_parquet(scored_file)[["id", "p_pvps"]]
    posts = posts.merge(scores, on="id", validate="1:1")
    typer.echo("Full corpus")
    for sub, g in posts.groupby("subreddit"):
        original = g[~g["repost"]]
        typer.echo(f"  r/{sub}: {len(g):,} posts, {g['repost'].sum():,} reposts "
                   f"({g['repost'].mean():.1%}), {g['metadata'].sum():,} with metadata")
        typer.echo(f"    mean predicted PVPS: all {g['p_pvps'].mean():.1%}, "
                   f"original posts {original['p_pvps'].mean():.1%}")

    # ---- 2. labeled sample ---------------------------------------------------
    sample = flag_reposts(pd.read_csv(sample_file))[
        ["id", "subreddit", "stratum", "repost", "metadata"]]
    a = pd.read_csv(file_a)[["id", "llm_pvps", "llm_secondhand"]]
    b = pd.read_csv(file_b)[["id", "llm_pvps"]]
    df = a.merge(sample, on="id")
    reposts = df[df["repost"]]
    typer.echo(f"\nLabeled sample: {len(reposts)} reposts of {len(df):,}, "
               f"{reposts['llm_secondhand'].mean():.1%} of them labeled secondhand")

    typer.echo("\nPVPS prevalence, random stratum")
    for sub, g in df[df["stratum"] == "random"].groupby("subreddit"):
        for name, part in [("all posts", g), ("original posts", g[~g["repost"]])]:
            rate = part["llm_pvps"].mean()
            lo, hi = wilson(rate, len(part))
            typer.echo(f"  r/{sub}, {name}: {rate:.1%} ({lo:.1%} to {hi:.1%}), n = {len(part)}")

    # ---- 3. rater agreement --------------------------------------------------
    both = df.merge(b, on="id", suffixes=("_a", "_b"))
    typer.echo("\nPVPS kappa between the two LLM raters")
    for name, part in [("all posts", both), ("original posts", both[~both["repost"]])]:
        k, lo, hi = kappa_ci(part["llm_pvps_a"], part["llm_pvps_b"])
        typer.echo(f"  {name}: {k:.3f} ({lo:.3f} to {hi:.3f}), n = {len(part)}")

    # ---- 4. test set ---------------------------------------------------------
    preds = pd.read_csv(preds_file).merge(sample[["id", "repost"]], on="id")
    parts = [("all posts", preds), ("original posts", preds[~preds["repost"]]),
             ("r/Vasectomy only", preds[preds["subreddit"] == "Vasectomy"])]
    typer.echo("\nTest AUC (95% CI)")
    for name, part in parts:
        typer.echo(f"  {name}: n = {len(part)}, positives = {part['pvps'].sum()}")
        for col in ["p_baseline", "p_cat", "p_bert"]:
            auc, lo, hi = auc_ci(part["pvps"], part[col])
            typer.echo(f"    {col[2:]:<9} {auc:.3f} ({lo:.3f} to {hi:.3f})")


if __name__ == "__main__":
    app()
