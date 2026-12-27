"""
labeling/agreement.py

Compare human labels (human_subset.csv, filled in) against LLM labels
(label_sample_llm.csv) on the posts both have labeled.

Reports, per field:
  - Cohen's kappa with a bootstrap 95% CI
  - percent agreement
  - confusion table
and writes disagreements.csv with both labels, the LLM's reason, and
the post text for adjudication.

Also reports the LLM-labeled PVPS prevalence in the random stratum
with a Wilson 95% CI, which is the headline number before adjudication.

Usage:
    python labeling/agreement.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import numpy as np
import pandas as pd
import typer
from sklearn.metrics import confusion_matrix

from core.stats import kappa_ci, wilson

app = typer.Typer(add_completion=False)
FIELDS = ["pvps", "regret", "secondhand", "stage"]




@app.command()
def main(
    human_file: Path = typer.Option(Path("data/labels/human_subset.csv")),
    llm_file: Path = typer.Option(Path("data/labels/label_sample_llm.csv")),
    sample_file: Path = typer.Option(Path("data/labels/label_sample.csv")),
    out_dir: Path = typer.Option(Path("data/labels")),
):
    """Human vs LLM agreement and LLM prevalence in the random stratum."""
    human = pd.read_csv(human_file)
    llm = pd.read_csv(llm_file)
    sample = pd.read_csv(sample_file)

    # ---- prevalence from LLM labels, random stratum only -------------------
    rand = sample[sample["stratum"] == "random"].merge(llm, on="id")
    n = len(rand)
    p = rand["llm_pvps"].mean()
    lo, hi = wilson(p, n)
    typer.echo(f"LLM PVPS prevalence, random stratum: "
               f"{p:.1%} (95% CI {lo:.1%} to {hi:.1%}), n={n}")
    p_r = rand["llm_regret"].mean()
    lo_r, hi_r = wilson(p_r, n)
    typer.echo(f"LLM regret prevalence, random stratum: "
               f"{p_r:.1%} (95% CI {lo_r:.1%} to {hi_r:.1%})")
    typer.echo("\nLLM stage distribution, random stratum:")
    typer.echo(rand["llm_stage"].value_counts(normalize=True)
               .round(3).to_string())

    # per-subreddit, and among late-stage posts only (the self-selection view)
    typer.echo("\nPVPS prevalence by subreddit, random stratum:")
    for sub, g in rand.groupby("subreddit"):
        ps = g["llm_pvps"].mean()
        lo_s, hi_s = wilson(ps, len(g))
        typer.echo(f"  {sub:<20} {ps:.1%} ({lo_s:.1%} to {hi_s:.1%}), n={len(g)}")
    late = rand[rand["llm_stage"] == "late"]
    if len(late):
        pl = late["llm_pvps"].mean()
        lo_l, hi_l = wilson(pl, len(late))
        typer.echo(f"\nPVPS among late-stage posts only: "
                   f"{pl:.1%} ({lo_l:.1%} to {hi_l:.1%}), n={len(late)}")

    # ---- agreement on the human-labeled subset -----------------------------
    done = human.dropna(subset=["pvps"])
    done = done[done["pvps"].astype(str).str.strip() != ""]
    if len(done) < 30:
        typer.echo(f"\n{len(done)} human labels; need at least 30 for agreement, skipping")
        raise typer.Exit()

    both = done.merge(llm, on="id", suffixes=("", "_llm"))
    typer.echo(f"\nhuman-labeled and LLM-labeled: {len(both)} posts")

    for f in FIELDS:
        h = both[f].astype(str).str.strip().str.lower()
        l = both[f"llm_{f}"].astype(str).str.strip().str.lower()
        if f != "stage":
            h, l = h.astype(float).astype(int), l.astype(float).astype(int)
        k, lo, hi = kappa_ci(h, l)
        agree = (h == l).mean()
        typer.echo(f"\n{f}: kappa {k:.3f} (95% CI {lo:.3f} to {hi:.3f}), "
                   f"agreement {agree:.1%}")
        labels = sorted(set(h) | set(l))
        cm = pd.DataFrame(confusion_matrix(h, l, labels=labels),
                          index=[f"human={x}" for x in labels],
                          columns=[f"llm={x}" for x in labels])
        typer.echo(cm.to_string())

    # ---- disagreement list for adjudication --------------------------------
    dis = both[(both["pvps"].astype(float).astype(int) != both["llm_pvps"]) |
               (both["regret"].astype(float).astype(int) != both["llm_regret"])]
    cols = ["id", "stratum", "stage", "llm_stage", "pvps", "llm_pvps",
            "regret", "llm_regret", "notes", "llm_reason", "text"]
    dis[cols].to_csv(out_dir / "disagreements.csv", index=False)
    typer.echo(f"\n{len(dis)} disagreements on pvps or regret "
               f"-> {out_dir / 'disagreements.csv'}")


if __name__ == "__main__":
    app()
