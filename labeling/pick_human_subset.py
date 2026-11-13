"""
labeling/pick_human_subset.py

Draw the human gold subset from the annotation sample: half from the
random stratum, half from the enriched stratum. Writes a CSV with the
label columns empty for the human annotator to fill, in a different
shuffle order from the LLM file so neither leaks into the other.

Usage:
    python labeling/pick_human_subset.py --n 300
"""

from pathlib import Path

import pandas as pd
import typer

app = typer.Typer(add_completion=False)
LABEL_COLS = ["stage", "pvps", "regret", "secondhand", "notes"]


@app.command()
def main(
    input_data_file: Path = typer.Option(Path("data/labels/label_sample.csv")),
    output_data_file: Path = typer.Option(Path("data/labels/human_subset.csv")),
    n: int = typer.Option(300, help="Total human-labeled posts."),
    seed: int = typer.Option(42),
):
    """Write human_subset.csv with empty label columns."""
    sample = pd.read_csv(input_data_file)
    parts = [
        sample[sample["stratum"] == s].sample(n // 2, random_state=seed)
        for s in ("random", "enriched")
    ]
    sub = pd.concat(parts).sample(frac=1, random_state=seed + 1)
    sub = sub.reset_index(drop=True)
    sub.insert(0, "human_order", range(1, len(sub) + 1))
    for c in LABEL_COLS:
        sub[c] = ""
    cols = ["human_order", "id", "stratum", "subreddit", "n_words", "text"] + LABEL_COLS
    sub[cols].to_csv(output_data_file, index=False)
    typer.echo(f"{len(sub)} posts -> {output_data_file}")
    typer.echo(sub.groupby(["stratum", "subreddit"]).size().to_string())


if __name__ == "__main__":
    app()
