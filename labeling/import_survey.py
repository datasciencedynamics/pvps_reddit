"""
labeling/import_survey.py

Merge a reviewer's downloaded survey CSV into data/labels/human_labels.csv,
one row per (id, reviewer). agreement.py reads human_subset.csv; to use a
reviewer's labels there, pass --write-subset to copy them in.

Usage:
    python labeling/import_survey.py --csv ~/Downloads/pvps_labels_urologist.csv
    python labeling/import_survey.py --csv ... --write-subset
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import pandas as pd
import typer

app = typer.Typer(add_completion=False)
LABEL_COLS = ["stage", "pvps", "regret", "secondhand", "notes"]


@app.command()
def main(
    csv: Path = typer.Option(..., help="The pvps_labels_<name>.csv the reviewer sent back."),
    labels_file: Path = typer.Option(Path("data/labels/human_labels.csv")),
    subset_file: Path = typer.Option(Path("data/labels/human_subset.csv")),
    write_subset: bool = typer.Option(False, help="Also copy labels into human_subset.csv."),
):
    """Append reviewer labels to the long-format human_labels.csv."""
    new = pd.read_csv(csv, dtype=str).fillna("")
    new = new[new["pvps"].str.strip() != ""]
    typer.echo(f"{len(new)} labeled rows from reviewer {new['reviewer'].iloc[0]}")

    if labels_file.exists():
        old = pd.read_csv(labels_file, dtype=str).fillna("")
        old = old[~old.set_index(["id", "reviewer"]).index
                  .isin(new.set_index(["id", "reviewer"]).index)]
        allrows = pd.concat([old, new], ignore_index=True)
    else:
        allrows = new
    allrows.to_csv(labels_file, index=False)
    typer.echo(f"human_labels.csv now has {len(allrows)} rows, "
               f"{allrows['reviewer'].nunique()} reviewer(s)")

    if write_subset:
        sub = pd.read_csv(subset_file, dtype=str).fillna("")
        sub = sub.set_index("id")
        for r in new.itertuples():
            if r.id in sub.index:
                for c in LABEL_COLS:
                    sub.loc[r.id, c] = getattr(r, c)
        sub.reset_index().to_csv(subset_file, index=False)
        typer.echo(f"copied into {subset_file}; run make agreement")


if __name__ == "__main__":
    app()
