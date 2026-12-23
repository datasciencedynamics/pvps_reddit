"""
labeling/keyword_label.py

Keyword rater replicating the prior-work method (Pimbblet 2025): a post
counts as PVPS if it mentions pain. Two variants are written so the
comparison with the codebook-based LLM labels is explicit:

  kw_pain        "pain" (or close synonyms) appears anywhere
  kw_pain_dur    pain word AND a duration word (month/year/chronic/still)

Also writes kw_regret: the word "regret" appears. Runs on the same
1,500-post annotation sample so prevalence under each definition is
directly comparable.

Usage:
    python labeling/keyword_label.py
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import pandas as pd
import typer

from core.stats import wilson

app = typer.Typer(add_completion=False)

PAIN = re.compile(r"\b(?:pain|painful|ache|aching|achy|hurt|hurts|hurting|sore|"
                  r"soreness|discomfort|tender|pvps|orchialgia)\b", re.I)
DURATION = re.compile(r"\b(?:\d+\s*(?:months?|mos?|years?|yrs?)|month|months|year|"
                      r"years|chronic|permanent|long[- ]term|still)\b", re.I)
REGRET = re.compile(r"\bregret", re.I)


@app.command()
def main(
    sample_file: Path = typer.Option(Path("data/labels/label_sample.csv")),
    llm_file: Path = typer.Option(Path("data/labels/label_sample_llm.csv")),
    output_file: Path = typer.Option(Path("data/labels/label_sample_keyword.csv")),
):
    """Keyword labels plus a prevalence comparison against the LLM labels."""
    s = pd.read_csv(sample_file)
    t = s["text"].fillna("")
    out = pd.DataFrame({
        "id": s["id"],
        "kw_pain": t.str.contains(PAIN).astype(int),
        "kw_pain_dur": (t.str.contains(PAIN) & t.str.contains(DURATION)).astype(int),
        "kw_regret": t.str.contains(REGRET).astype(int),
    })
    out.to_csv(output_file, index=False)

    # prevalence in the random stratum, per definition, r/Vasectomy only
    rand = s[s["stratum"] == "random"].merge(out, on="id").merge(
        pd.read_csv(llm_file)[["id", "llm_pvps"]], on="id")
    typer.echo("PVPS-style prevalence, random stratum, r/Vasectomy only:")
    v = rand[rand["subreddit"] == "Vasectomy"]
    for col, name in [("kw_pain", "keyword: pain"),
                      ("kw_pain_dur", "keyword: pain + duration"),
                      ("llm_pvps", "codebook (LLM)")]:
        p = v[col].mean(); lo, hi = wilson(p, len(v))
        typer.echo(f"  {name:<26} {p:5.1%}  ({lo:.1%} to {hi:.1%})  n={len(v)}")

    # how the keyword hits break down under the codebook label
    hits = rand[rand["kw_pain"] == 1]
    typer.echo(f"\nof {len(hits)} random-stratum posts mentioning pain, "
               f"{hits['llm_pvps'].mean():.0%} meet the codebook definition")
    typer.echo(f"saved -> {output_file}")


if __name__ == "__main__":
    app()
