"""
labeling/llm_label.py

Label every post in the annotation sample with an LLM following
CODEBOOK.md verbatim. Writes one row per post with the five codebook
fields plus the model's one-line reason. Resumable: already-labeled ids
in the output file are skipped.

Requires an API key in the environment:
    ANTHROPIC_API_KEY   (provider=anthropic, default)
    OPENAI_API_KEY      (provider=openai)

Usage:
    python labeling/llm_label.py --input-data-file data/labels/label_sample.csv
    python labeling/llm_label.py --provider openai --model gpt-4o-mini
"""

import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import typer

app = typer.Typer(add_completion=False)

FIELDS = ["stage", "pvps", "regret", "secondhand"]
STAGES = {"pre", "early", "late", "reversal", "other"}

SYSTEM_TEMPLATE = """You are an annotator for a research study on post-vasectomy pain.
Label ONE Reddit post at a time, following the codebook below exactly.
Label only what the author reports. Do not infer. Do not use outside knowledge
about the author.

Return ONLY a JSON object with these keys and nothing else:
{{"stage": "pre|early|late|reversal|other",
  "pvps": 0 or 1,
  "regret": 0 or 1,
  "secondhand": 0 or 1,
  "reason": "one sentence citing the words in the post that decided pvps"}}

=== CODEBOOK ===
{codebook}
=== END CODEBOOK ==="""


def build_system_prompt(codebook_path: Path) -> str:
    return SYSTEM_TEMPLATE.format(codebook=codebook_path.read_text())


def call_anthropic(client, model: str, system: str, text: str) -> str:
    base = dict(
        model=model,
        max_tokens=800,
        system=system,
        messages=[{"role": "user", "content": f"POST:\n{text}"}],
    )
    # Model families differ in how thinking is turned off; try each form,
    # and pass temperature 0 through the raw body for determinism.
    variants = [
        {"thinking": {"type": "between_tools"}},
        {"thinking": {"type": "disabled"}},
        {},
    ]
    last = None
    for extra in variants:
        for body in ({"temperature": 0}, {}):
            try:
                msg = client.messages.create(**base, **extra, extra_body=body)
                return next(b.text for b in msg.content
                            if getattr(b, "type", "") == "text")
            except Exception as err:
                last = err
                low = str(err).lower()
                if "thinking" in low or "temperature" in low:
                    continue
                raise
    raise last


def call_openai(client, model: str, system: str, text: str) -> str:
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=300,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": f"POST:\n{text}"}],
    )
    return resp.choices[0].message.content


def parse(raw: str) -> dict:
    """Pull the JSON object out of the reply and validate the fields."""
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {raw[:120]}")
    d = json.loads(m.group(0))
    if d.get("stage") not in STAGES:
        raise ValueError(f"bad stage {d.get('stage')!r}")
    for k in ("pvps", "regret", "secondhand"):
        d[k] = int(d[k])
        if d[k] not in (0, 1):
            raise ValueError(f"bad {k} {d[k]!r}")
    d["reason"] = str(d.get("reason", ""))[:300]
    return d


@app.command()
def main(
    input_data_file: Path = typer.Option(Path("data/labels/label_sample.csv")),
    output_data_file: Path = typer.Option(Path("data/labels/label_sample_llm.csv")),
    codebook: Path = typer.Option(Path("CODEBOOK.md")),
    provider: str = typer.Option("anthropic", help="anthropic or openai"),
    model: str = typer.Option("claude-sonnet-5-5", help="Model name."),
    limit: int = typer.Option(0, help="Label only the first N unlabeled (0 = all)."),
    sleep: float = typer.Option(0.3, help="Seconds between calls."),
):
    """LLM-label the annotation sample from the codebook."""
    system = build_system_prompt(codebook)

    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        call = lambda t: call_anthropic(client, model, system, t)
    elif provider == "openai":
        import openai
        client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        call = lambda t: call_openai(client, model, system, t)
    else:
        raise typer.BadParameter("provider must be anthropic or openai")

    sample = pd.read_csv(input_data_file)
    done = set()
    if output_data_file.exists():
        done = set(pd.read_csv(output_data_file)["id"])
        typer.echo(f"resuming: {len(done):,} already labeled")

    todo = sample[~sample["id"].isin(done)]
    if limit:
        todo = todo.head(limit)
    typer.echo(f"labeling {len(todo):,} posts with {provider}/{model}")

    header = not output_data_file.exists()
    n_ok = n_fail = 0
    for i, row in enumerate(todo.itertuples(), 1):
        rec = {"id": row.id, "order": row.order}
        try:
            raw = call(row.text)
            d = parse(raw)
            rec.update({f"llm_{k}": d[k] for k in FIELDS})
            rec["llm_reason"] = d["reason"]
            rec["llm_model"] = model
            n_ok += 1
        except Exception as err:  # keep going; failures are re-tried on rerun
            typer.echo(f"  [{row.order}] failed: {type(err).__name__}: {err}")
            n_fail += 1
            if "credit balance" in str(err).lower():
                typer.echo("billing error, stopping; add credits and rerun")
                break
            time.sleep(2)
            continue
        pd.DataFrame([rec]).to_csv(output_data_file, mode="a",
                                   header=header, index=False)
        header = False
        if i % 25 == 0:
            typer.echo(f"  {i:>5}/{len(todo)}  ok={n_ok} fail={n_fail}")
        time.sleep(sleep)

    typer.echo(f"\ndone: ok={n_ok} fail={n_fail} -> {output_data_file}")
    if n_fail:
        typer.echo("rerun the same command to retry failures")


if __name__ == "__main__":
    app()