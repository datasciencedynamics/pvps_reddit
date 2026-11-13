"""
labeling/make_label_sample.py

Draw the annotation sample from data/processed/posts.parquet.

Two strata, both labeled, both kept:
  random    unbiased draw from the whole corpus; gives the prevalence
            estimate and its CI
  enriched  posts matching a pain + duration pattern, half from
            r/postvasectomypain; gives the classifier enough positives

Each row carries `stratum` and `weight` (population / sampled) so
prevalence can be estimated from the random stratum alone or weighted
across both. Posts are shuffled so labeling order carries no signal.

Usage:
    python labeling/make_label_sample.py --input-data-file data/processed/posts.parquet
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import typer

app = typer.Typer(add_completion=False)

# Words that, together, suggest a post describes lasting pain. This only
# decides which posts get OVERSAMPLED; it is not a label.
PAIN = r"\b(?:pain|painful|ache|aching|achy|hurt|hurts|hurting|sore|soreness|" \
       r"discomfort|tender|epididymitis|orchialgia|pvps)\b"
DURATION = r"\b(?:\d+\s*(?:months?|mos?|years?|yrs?)|month|months|year|years|" \
           r"chronic|permanent|long[- ]term|still|never went away|won'?t go away)\b"

LABEL_COLS = ["stage", "pvps", "regret", "secondhand", "notes"]


def enriched_mask(text: pd.Series) -> pd.Series:
    """True where a post mentions pain AND a duration cue."""
    t = text.str.lower()
    return t.str.contains(PAIN, regex=True) & t.str.contains(DURATION, regex=True)


@app.command()
def main(
    input_data_file: Path = typer.Option(..., help="Clean posts Parquet."),
    out_dir: Path = typer.Option(Path("data/labels"), help="Where to write."),
    n_random: int = typer.Option(800, help="Size of the random stratum."),
    n_enriched: int = typer.Option(700, help="Size of the enriched stratum."),
    seed: int = typer.Option(42, help="RNG seed."),
):
    """Write label_sample.parquet/.csv with empty label columns."""
    rng = np.random.default_rng(seed)
    posts = pd.read_parquet(input_data_file)
    typer.echo(f"corpus: {len(posts):,} posts")

    # ---- random stratum -------------------------------------------------
    rand_idx = rng.choice(posts.index, size=n_random, replace=False)
    rand = posts.loc[rand_idx].copy()
    rand["stratum"] = "random"
    rand["weight"] = len(posts) / n_random

    # ---- enriched stratum -----------------------------------------------
    rest = posts.drop(rand_idx)
    pool = rest[enriched_mask(rest["text"])]
    typer.echo(f"enriched pool: {len(pool):,} posts match pain+duration "
               f"({len(pool) / len(rest):.1%} of remaining corpus)")

    # half from r/postvasectomypain, half from r/Vasectomy, capped by pool size
    # if the smaller sub can't fill its half, the shortfall goes to the other
    pvp_pool = pool[pool["subreddit"] == "postvasectomypain"]
    n_pvp = min(n_enriched // 2, len(pvp_pool))
    quota = {"postvasectomypain": n_pvp, "Vasectomy": n_enriched - n_pvp}
    parts = []
    for sub, n in quota.items():
        sub_pool = pool[pool["subreddit"] == sub]
        n = min(n, len(sub_pool))
        take = sub_pool.loc[rng.choice(sub_pool.index, size=n, replace=False)].copy()
        take["weight"] = len(sub_pool) / n if n else np.nan
        parts.append(take)
        typer.echo(f"  {sub}: {n} of {len(sub_pool):,} eligible")
    enr = pd.concat(parts)
    enr["stratum"] = "enriched"

    # ---- assemble ---------------------------------------------------------
    sample = pd.concat([rand, enr], ignore_index=True)
    sample = sample.sample(frac=1, random_state=seed).reset_index(drop=True)
    sample.insert(0, "order", range(1, len(sample) + 1))
    for col in LABEL_COLS:
        sample[col] = ""

    keep = ["order", "id", "subreddit", "created_utc", "stratum", "weight",
            "n_words", "text"] + LABEL_COLS
    sample = sample[keep]

    out_dir.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(out_dir / "label_sample.parquet", index=False)
    sample.to_csv(out_dir / "label_sample.csv", index=False)

    typer.echo(f"\nsample: {len(sample):,} posts")
    typer.echo(sample.groupby(["stratum", "subreddit"]).size().to_string())
    typer.echo(f"\nsaved -> {out_dir / 'label_sample.csv'}")


if __name__ == "__main__":
    app()
