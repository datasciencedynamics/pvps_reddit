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

from pathlib import Path

import numpy as np
import pandas as pd
import typer
from sklearn.metrics import cohen_kappa_score, confusion_matrix

app = typer.Typer(add_completion=False)
FIELDS = ["pvps", "regret", "secondhand", "stage"]


def kappa_ci(a, b, n_boot=2000, seed=42):
    """Cohen's kappa with a percentile bootstrap CI."""
    a, b = np.asarray(a), np.asarray(b)
    k = cohen_kappa_score(a, b)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        if len(set(a[i]) | set(b[i])) < 2:
            continue
        boots.append(cohen_kappa_score(a[i], b[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return k, lo, hi


def wilson(p_hat, n, z=1.96):
    """Wilson score interval for a proportion."""
    denom = 1 + z**2 / n
    centre = (p_hat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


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

    # ---- agreement on the human-labeled subset -----------------------------
    done = human.dropna(subset=["pvps"])
    done = done[done["pvps"].astype(str).str.strip() != ""]
    if done.empty:
        typer.echo("\nno human labels yet; fill in human_subset.csv first")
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
