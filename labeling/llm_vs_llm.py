"""
labeling/llm_vs_llm.py

Agreement between two LLM raters over the full annotation sample.
Writes llm_disagreements.csv: posts where the two models differ on
pvps or regret, with both reasons and the text. These are the posts
most worth a human look.

Usage:
    python labeling/llm_vs_llm.py --file-a A.csv --file-b B.csv
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import pandas as pd
import typer
from sklearn.metrics import confusion_matrix

from core.stats import kappa_ci

app = typer.Typer(add_completion=False)
FIELDS = ["pvps", "regret", "secondhand", "stage"]


@app.command()
def main(
    file_a: Path = typer.Option(...),
    file_b: Path = typer.Option(...),
    sample_file: Path = typer.Option(Path("data/labels/label_sample.csv")),
    out_dir: Path = typer.Option(Path("data/labels")),
):
    """Kappa, confusion tables, disagreement list for two LLM raters."""
    a = pd.read_csv(file_a)
    b = pd.read_csv(file_b)
    sample = pd.read_csv(sample_file)[["id", "stratum", "subreddit", "text"]]
    both = a.merge(b, on="id", suffixes=("_a", "_b")).merge(sample, on="id")
    name_a, name_b = a["llm_model"].iloc[0], b["llm_model"].iloc[0]
    typer.echo(f"{name_a} vs {name_b}: {len(both):,} posts in common")

    for f in FIELDS:
        x = both[f"llm_{f}_a"].astype(str).str.lower()
        y = both[f"llm_{f}_b"].astype(str).str.lower()
        k, lo, hi = kappa_ci(x, y)
        typer.echo(f"\n{f}: kappa {k:.3f} ({lo:.3f} to {hi:.3f}), "
                   f"agreement {(x == y).mean():.1%}")
        labels = sorted(set(x) | set(y))
        cm = pd.DataFrame(confusion_matrix(x, y, labels=labels),
                          index=[f"{name_a}={v}" for v in labels],
                          columns=[f"{name_b}={v}" for v in labels])
        typer.echo(cm.to_string())

    dis = both[(both["llm_pvps_a"] != both["llm_pvps_b"]) |
               (both["llm_regret_a"] != both["llm_regret_b"])]
    cols = ["id", "stratum", "subreddit", "llm_stage_a", "llm_stage_b",
            "llm_pvps_a", "llm_pvps_b", "llm_regret_a", "llm_regret_b",
            "llm_reason_a", "llm_reason_b", "text"]
    dis[cols].to_csv(out_dir / "llm_disagreements.csv", index=False)
    typer.echo(f"\n{len(dis)} disagreements -> {out_dir / 'llm_disagreements.csv'}")


if __name__ == "__main__":
    app()
