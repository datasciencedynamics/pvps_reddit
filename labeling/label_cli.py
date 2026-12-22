"""
labeling/label_cli.py

Terminal labeler for human_subset.csv. Shows one post at a time, asks
for the five codebook fields, writes after every post so Ctrl-C loses
nothing. Rerun to resume at the first unlabeled row.

Keys:
  stage       p=pre  e=early  l=late  r=reversal  o=other
  pvps        0 / 1
  regret      0 / 1
  secondhand  0 / 1  (Enter = 0)
  notes       free text (Enter = none)
  commands    s = skip for now, b = back one, q = quit

Usage:
    python labeling/label_cli.py
    python labeling/label_cli.py --limit 50
"""

import textwrap
from pathlib import Path

import pandas as pd
import typer

app = typer.Typer(add_completion=False)

STAGE_KEYS = {"p": "pre", "e": "early", "l": "late", "r": "reversal", "o": "other"}
LABEL_COLS = ["stage", "pvps", "regret", "secondhand", "notes"]


def ask(prompt: str, valid: dict | None, default=None):
    """Prompt until a valid key is typed. Returns the mapped value or a command."""
    while True:
        raw = input(prompt).strip().lower()
        if raw in ("s", "b", "q"):
            return raw
        if raw == "" and default is not None:
            return default
        if valid is None:
            return raw
        if raw in valid:
            return valid[raw]
        typer.echo(f"    options: {', '.join(valid)}")


@app.command()
def main(
    file: Path = typer.Option(Path("data/labels/human_subset.csv")),
    limit: int = typer.Option(0, help="Stop after this many labeled this session (0 = all)."),
    width: int = typer.Option(100, help="Wrap width for post text."),
):
    """Label posts one at a time."""
    df = pd.read_csv(file, dtype=str).fillna("")
    df = df.sort_values("human_order").reset_index(drop=True)
    todo = df.index[df["pvps"].str.strip() == ""].tolist()
    typer.echo(f"{len(df) - len(todo)} labeled, {len(todo)} to go")

    done_this_session = 0
    i = 0
    while i < len(todo):
        idx = todo[i]
        row = df.loc[idx]
        typer.echo("\n" + "=" * width)
        typer.echo(f"[{row['human_order']}/{len(df)}]  r/{row['subreddit']}  "
                   f"{row['n_words']} words  ({row['stratum']})")
        typer.echo("-" * width)
        typer.echo(textwrap.fill(row["text"], width=width))
        typer.echo("-" * width)

        stage = ask("stage [p/e/l/r/o]: ", STAGE_KEYS)
        if stage in ("s", "b", "q"):
            if stage == "q":
                break
            i = max(i - 1, 0) if stage == "b" else i + 1
            continue
        pvps = ask("pvps  [0/1]: ", {"0": "0", "1": "1"})
        if pvps in ("s", "b", "q"):
            if pvps == "q":
                break
            i = max(i - 1, 0) if pvps == "b" else i + 1
            continue
        regret = ask("regret [0/1]: ", {"0": "0", "1": "1"})
        if regret in ("s", "b", "q"):
            if regret == "q":
                break
            i = max(i - 1, 0) if regret == "b" else i + 1
            continue
        secondhand = ask("secondhand [0/1, Enter=0]: ", {"0": "0", "1": "1"}, default="0")
        if secondhand in ("s", "b", "q"):
            if secondhand == "q":
                break
            i = max(i - 1, 0) if secondhand == "b" else i + 1
            continue
        notes = ask("notes (Enter=none): ", None, default="")
        if notes == "q":
            break

        df.loc[idx, LABEL_COLS] = [stage, pvps, regret, secondhand, notes]
        df.to_csv(file, index=False)
        done_this_session += 1
        i += 1
        if limit and done_this_session >= limit:
            break

    remaining = (df["pvps"].str.strip() == "").sum()
    typer.echo(f"\nsaved. {done_this_session} labeled this session, {remaining} remaining.")


if __name__ == "__main__":
    app()
