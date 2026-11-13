"""
data_gen.py

Fetch raw Reddit posts from r/Vasectomy and r/postvasectomypain via the
Arctic Shift API and save them to data/raw/. No filtering or feature
engineering happens here; that lives in preprocessing.py.

Usage:
    python data_gen.py                  # both subreddits, full history
    python data_gen.py --csv            # also write a CSV backup
    python data_gen.py --subreddit Vasectomy --since 2023-01-01
"""

import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import typer

app = typer.Typer(add_completion=False)

API_URL = "https://arctic-shift.photon-reddit.com/api/posts/search"
SUBREDDITS = ["Vasectomy", "postvasectomypain"]
DATA_DIR = Path("data/raw")

# Fields to keep from each post. Everything else from the API is dropped.
FIELDS = [
    "id",
    "subreddit",
    "created_utc",
    "title",
    "selftext",
    "score",
    "num_comments",
    "upvote_ratio",
    "link_flair_text",
    "is_self",
    "over_18",
    "removed_by_category",
]


def fetch_subreddit(
    subreddit: str,
    since: int,
    until: int,
    page_size: int = 100,
    sleep: float = 1.0,
) -> pd.DataFrame:
    """Page through the Arctic Shift API by created_utc, ascending.

    Each request returns up to `page_size` posts. We advance `after`
    to the last post's created_utc + 1 second and stop when the API
    returns nothing.
    """
    rows = []
    after = since
    while True:
        params = {
            "subreddit": subreddit,
            "after": after,
            "before": until,
            "limit": page_size,
            "sort": "asc",
        }
        resp = requests.get(API_URL, params=params, timeout=60)
        resp.raise_for_status()
        batch = resp.json().get("data", [])
        if not batch:
            break
        rows.extend({k: post.get(k) for k in FIELDS} for post in batch)
        after = batch[-1]["created_utc"] + 1
        typer.echo(f"  {subreddit}: {len(rows):>7} posts, up to "
                   f"{datetime.fromtimestamp(after, tz=timezone.utc):%Y-%m-%d}")
        time.sleep(sleep)  # be polite to a free API
    return pd.DataFrame(rows)


@app.command()
def main(
    subreddit: list[str] = typer.Option(
        SUBREDDITS, help="Subreddit(s) to fetch. Repeat flag for several."
    ),
    since: str = typer.Option("2010-01-01", help="Start date, YYYY-MM-DD."),
    until: str = typer.Option(None, help="End date, YYYY-MM-DD. Default: now."),
    csv: bool = typer.Option(False, help="Also write a CSV backup."),
):
    """Fetch raw posts and save one Parquet file per subreddit."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    since_ts = int(datetime.fromisoformat(since)
                   .replace(tzinfo=timezone.utc).timestamp())
    until_ts = (int(datetime.fromisoformat(until)
                    .replace(tzinfo=timezone.utc).timestamp())
                if until else int(time.time()))

    for sub in subreddit:
        typer.echo(f"Fetching r/{sub} ...")
        df = fetch_subreddit(sub, since_ts, until_ts)
        df["created_utc"] = pd.to_datetime(df["created_utc"], unit="s", utc=True)

        out = DATA_DIR / f"{sub.lower()}_posts.parquet"
        df.to_parquet(out, index=False)
        typer.echo(f"Saved {len(df):,} posts -> {out}")
        if csv:
            df.to_csv(out.with_suffix(".csv"), index=False)


if __name__ == "__main__":
    app()
