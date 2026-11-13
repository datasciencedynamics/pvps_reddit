"""
preprocessing.py

Turn the raw Arctic Shift pulls in data/raw/ into one clean posts table
in data/processed/posts.parquet. All filtering lives here, not in
data_gen.py.

Usage:
    python preprocessing.py
    python preprocessing.py --csv
"""

from pathlib import Path

import typer

from core.data import PROCESSED_DIR, clean_posts, load_raw, monthly_counts

app = typer.Typer(add_completion=False)


@app.command()
def main(csv: bool = typer.Option(False, help="Also write a CSV copy.")):
    """Clean raw posts and report what survived."""
    raw = load_raw()
    typer.echo(f"raw posts:        {len(raw):>7,}")

    posts = clean_posts(raw)
    typer.echo(f"after cleaning:   {len(posts):>7,}  "
               f"({len(posts) / len(raw):.0%} kept)")
    typer.echo("\nby subreddit:")
    typer.echo(posts["subreddit"].value_counts().to_string())
    typer.echo(f"\nwords per post: median {posts['n_words'].median():.0f}, "
               f"p90 {posts['n_words'].quantile(.9):.0f}, "
               f"max {posts['n_words'].max():,}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "posts.parquet"
    posts.to_parquet(out, index=False)
    if csv:
        posts.to_csv(out.with_suffix(".csv"), index=False)
    typer.echo(f"\nsaved -> {out}")

    mc = monthly_counts(posts)
    mc.to_csv(PROCESSED_DIR / "monthly_counts.csv")
    typer.echo("\nposts per month (last 12):")
    typer.echo(mc.tail(12).to_string())


if __name__ == "__main__":
    app()
