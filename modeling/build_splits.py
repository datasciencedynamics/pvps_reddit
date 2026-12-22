"""
modeling/build_splits.py

Assemble train / validation / test splits for the classifier.

  test        the human gold subset (human_subset.csv). Uses human labels
              once they exist; until then falls back to the LLM labels for
              those same ids so the pipeline can be exercised end to end,
              and says so loudly.
  train, val  every other post in the annotation sample, with LLM labels,
              split stratified on the target.

Writes data/processed/splits/{train,val,test}.csv with columns
id, text, subreddit, stratum, pvps, regret, label_source.

Usage:
    python modeling/build_splits.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import pandas as pd
import typer
from sklearn.model_selection import train_test_split

app = typer.Typer(add_completion=False)
TARGETS = ["pvps", "regret"]


def human_labels_present(human: pd.DataFrame) -> bool:
    col = human["pvps"].astype(str).str.strip()
    return (col != "").sum() == len(human) and col.str.lower().isin(["0", "1", "0.0", "1.0"]).all()


@app.command()
def main(
    sample_file: Path = typer.Option(Path("data/labels/label_sample.csv")),
    llm_file: Path = typer.Option(Path("data/labels/label_sample_llm.csv")),
    human_file: Path = typer.Option(Path("data/labels/human_subset.csv")),
    llm_b_file: Path = typer.Option(Path("data/labels/label_sample_llm_opus.csv"),
                                    help="Second LLM rater, used for consensus test labels."),
    out_dir: Path = typer.Option(Path("data/processed/splits")),
    val_frac: float = typer.Option(0.2, help="Share of non-test posts held out for validation."),
    seed: int = typer.Option(42),
):
    """Write train/val/test CSVs."""
    sample = pd.read_csv(sample_file)[["id", "text", "subreddit", "stratum"]]
    llm = pd.read_csv(llm_file)[["id"] + [f"llm_{t}" for t in TARGETS]]
    llm = llm.rename(columns={f"llm_{t}": t for t in TARGETS})
    human = pd.read_csv(human_file)

    # ---- test: the human subset --------------------------------------------
    test_ids = set(human["id"])
    if human_labels_present(human):
        test = human[["id"] + TARGETS].copy()
        for t in TARGETS:
            test[t] = test[t].astype(float).astype(int)
        test["label_source"] = "human"
        typer.echo("test labels: HUMAN (gold)")
    elif llm_b_file.exists():
        # consensus: keep subset posts where both LLM raters agree on pvps
        b = pd.read_csv(llm_b_file)[["id", "llm_pvps", "llm_regret"]]
        both = llm[llm["id"].isin(test_ids)].merge(b, on="id", suffixes=("", "_b"))
        agree = both["pvps"] == both["llm_pvps"]
        test = both.loc[agree, ["id"] + TARGETS].copy()
        test["label_source"] = "consensus"
        typer.echo(f"test labels: CONSENSUS of two LLM raters on pvps "
                   f"({agree.sum()} of {len(both)} subset posts agree; "
                   f"{(~agree).sum()} disagreements dropped from test)")
    else:
        test = llm[llm["id"].isin(test_ids)].copy()
        test["label_source"] = "llm_placeholder"
        typer.echo("test labels: LLM PLACEHOLDER. Add a second rater file or "
                   "human labels before reporting any test metric.")
    test = test.merge(sample, on="id")

    # ---- train / val: everything else, LLM-labeled -------------------------
    rest = llm[~llm["id"].isin(test_ids)].merge(sample, on="id")
    rest["label_source"] = "llm"
    train, val = train_test_split(rest, test_size=val_frac, random_state=seed,
                                  stratify=rest["pvps"])

    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["id", "text", "subreddit", "stratum"] + TARGETS + ["label_source"]
    for name, df in [("train", train), ("val", val), ("test", test)]:
        df[cols].to_csv(out_dir / f"{name}.csv", index=False)
        typer.echo(f"{name:<5} {len(df):>5} posts, "
                   f"pvps={df['pvps'].mean():.1%}, regret={df['regret'].mean():.1%}")
    typer.echo(f"saved -> {out_dir}")


if __name__ == "__main__":
    app()
