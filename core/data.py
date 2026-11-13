"""
core/data.py

Reusable data functions shared by preprocessing, labeling, and modeling.
"""

from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

# Reddit substitutes these strings for the body of removed/deleted posts.
TOMBSTONES = {"[removed]", "[deleted]", "[removed by reddit]", ""}


def load_raw(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Concatenate every *_posts.parquet in data/raw into one frame."""
    files = sorted(raw_dir.glob("*_posts.parquet"))
    if not files:
        raise FileNotFoundError(f"no *_posts.parquet in {raw_dir}; run data_gen.py")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["created_utc"] = pd.to_datetime(df["created_utc"], utc=True)
    return df


def clean_posts(df: pd.DataFrame) -> pd.DataFrame:
    """Keep self-posts with a readable body, merge title + body, dedupe.

    Steps:
      1. drop link posts (no body to classify)
      2. drop removed / deleted / empty bodies
      3. drop posts flagged removed by mods or Reddit
      4. text = title + body, whitespace-normalised
      5. dedupe on post id, then on exact text (reposts)
    """
    out = df.copy()
    out["selftext"] = out["selftext"].fillna("").str.strip()
    out["title"] = out["title"].fillna("").str.strip()

    out = out[out["is_self"].fillna(True)]
    out = out[~out["selftext"].isin(TOMBSTONES)]
    out = out[out["removed_by_category"].isna()]

    out["text"] = (out["title"] + "\n\n" + out["selftext"]).str.replace(
        r"\s+", " ", regex=True
    ).str.strip()
    out["n_words"] = out["text"].str.split().str.len()

    out = out.drop_duplicates("id").drop_duplicates("text")
    return out.sort_values("created_utc").reset_index(drop=True)


def monthly_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Posts per month per subreddit, wide format."""
    m = df.assign(month=df["created_utc"].dt.tz_localize(None).dt.to_period("M"))
    return m.pivot_table(index="month", columns="subreddit",
                         values="id", aggfunc="count", fill_value=0)
