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


def get_page(params: dict, max_tries: int = 6) -> list[dict]:
    """One API call with exponential backoff on 4xx/5xx or network errors.

    Arctic Shift rate-limits with 422/429 mid-stream; waiting and retrying
    is enough. Gives up after `max_tries`.
    """
    wait = 5.0
    for attempt in range(1, max_tries + 1):
        try:
            resp = requests.get(API_URL, params=params, timeout=60)
            if resp.status_code in (422, 429, 500, 502, 503, 504):
                raise requests.HTTPError(f"{resp.status_code}", response=resp)
            resp.raise_for_status()
            return resp.json().get("data", [])
        except (requests.HTTPError, requests.ConnectionError,
                requests.Timeout) as err:
            if attempt == max_tries:
                raise
            typer.echo(f"    retry {attempt}/{max_tries} after {err}; "
                       f"sleeping {wait:.0f}s")
            time.sleep(wait)
            wait = min(wait * 2, 120)
    return []


def fetch_subreddit(
    subreddit: str,
    since: int,
    until: int,
    out: Path,
    page_size: int = 100,
    sleep: float = 1.5,
    checkpoint_every: int = 20,
) -> pd.DataFrame:
    """Page through the Arctic Shift API by created_utc, ascending.

    Resumes from an existing Parquet at `out` if present. Writes a
    checkpoint every `checkpoint_every` pages so a crash loses little.
    """
    rows: list[dict] = []
    after = since
    if out.exists():
        prev = pd.read_parquet(out)
        if len(prev):
            rows = prev.to_dict("records")
            after = int(pd.Timestamp(prev["created_utc"].max()).timestamp()) + 1
            typer.echo(f"  resuming from {len(rows):,} saved posts")

    page = 0
    while True:
        params = {
            "subreddit": subreddit,
            "after": after,
            "before": until,
            "limit": page_size,
            "sort": "asc",
        }
        batch = get_page(params)
        if not batch:
            break
        rows.extend({k: post.get(k) for k in FIELDS} for post in batch)
        after = batch[-1]["created_utc"] + 1
        page += 1
        typer.echo(f"  {subreddit}: {len(rows):>7} posts, up to "
                   f"{datetime.fromtimestamp(after, tz=timezone.utc):%Y-%m-%d}")
        if page % checkpoint_every == 0:
            save(pd.DataFrame(rows), out)
        time.sleep(sleep)  # be polite to a free API
    return pd.DataFrame(rows)


def save(df: pd.DataFrame, out: Path, csv: bool = False) -> None:
    """Normalise created_utc to a UTC timestamp and write Parquet (+CSV)."""
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["created_utc"]):
        df["created_utc"] = pd.to_datetime(df["created_utc"], unit="s", utc=True)
    df.to_parquet(out, index=False)
    if csv:
        df.to_csv(out.with_suffix(".csv"), index=False)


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
        out = DATA_DIR / f"{sub.lower()}_posts.parquet"
        df = fetch_subreddit(sub, since_ts, until_ts, out)
        save(df, out, csv=csv)
        typer.echo(f"Saved {len(df):,} posts -> {out}")


if __name__ == "__main__":
    app()
