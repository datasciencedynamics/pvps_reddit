"""
labeling/make_survey.py

Build a self-contained HTML annotation survey: one post per screen, tap
buttons for the five codebook fields, autosave in the browser, and a
Download CSV button at the end. No install, works on a phone, blind
(no model labels are embedded).

Posts are drawn from human_subset.csv: n_random at random, plus
n_disagree where two LLM files disagree on pvps (if both files exist),
so the reviewer's time lands on the hard cases.

Usage:
    python labeling/make_survey.py --name urologist --n-random 25 --n-disagree 25
    python labeling/make_survey.py --name leon --n-random 100
Then send data/labels/survey_<name>.html. Import the returned CSV with
labeling/import_survey.py.
"""

import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import pandas as pd
import typer

app = typer.Typer(add_completion=False)

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PVPS annotation: __NAME__</title>
<style>
 body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f6f6;color:#222}
 .wrap{max-width:720px;margin:0 auto;padding:16px}
 .card{background:#fff;border-radius:12px;padding:18px;box-shadow:0 1px 4px rgba(0,0,0,.08);margin-bottom:14px}
 .meta{color:#666;font-size:13px;margin-bottom:8px}
 .post{white-space:pre-wrap;line-height:1.5;font-size:16px;max-height:45vh;overflow:auto;border:1px solid #eee;padding:12px;border-radius:8px;background:#fafafa}
 .q{margin:14px 0 6px;font-weight:600}
 .opts{display:flex;flex-wrap:wrap;gap:8px}
 button{font-size:16px;padding:12px 16px;border-radius:10px;border:1px solid #ccc;background:#fff;cursor:pointer;flex:1 1 auto}
 button.sel{background:#1a73e8;color:#fff;border-color:#1a73e8}
 button.nav{background:#eee;flex:0 0 auto}
 button.primary{background:#1a73e8;color:#fff;border-color:#1a73e8}
 button:disabled{opacity:.4;cursor:default}
 textarea{width:100%;box-sizing:border-box;font-size:15px;padding:10px;border-radius:8px;border:1px solid #ccc;min-height:56px}
 .bar{height:8px;background:#e0e0e0;border-radius:4px;overflow:hidden;margin:8px 0 14px}
 .bar div{height:100%;background:#1a73e8;width:0}
 .row{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-top:14px}
 .hint{font-size:13px;color:#666}
 details{margin-top:10px} summary{cursor:pointer;font-weight:600}
 ul{padding-left:18px} li{margin:4px 0}
</style></head><body><div class="wrap">

<div id="intro" class="card">
 <h2>Post-vasectomy pain annotation</h2>
 <p>You will read <b>__N__</b> Reddit posts and answer five quick questions about each. About 30 seconds per post. Your answers save automatically in this browser; you can close and come back. At the end, tap <b>Download CSV</b> and send the file back.</p>
 <details open><summary>The rules (short version)</summary>
 <ul>
  <li><b>Stage</b>: has the author had the procedure? <i>pre</i> = not yet. <i>early</i> = under 3 months (or recovery language with no duration). <i>late</i> = 3+ months or clearly long-term. <i>reversal</i> = post is about reversal. <i>other</i> = no personal procedure status.</li>
  <li><b>PVPS</b> = Yes only if ALL hold: had the procedure; reports own pain in scrotum/testicle/groin/epididymis or with ejaculation; pain present at or beyond 3 months (or a clinician named it PVPS / chronic orchialgia). Pain under 3 months, fear of pain, questions about PVPS without own pain, numbness or lumps without pain: No.</li>
  <li><b>Regret</b> = Yes only if explicitly stated (regrets it, wouldn't do it again). Don't infer from pain.</li>
  <li><b>Secondhand</b> = Yes if the author is describing someone else (partner, friend, reposted story). Answer the other questions for the person described.</li>
  <li>Label what the author says, not what you suspect. Use Notes for anything a second reader would need.</li>
 </ul></details>
 <div class="row"><span class="hint">Reviewer: __NAME__</span><button class="primary" onclick="start()">Start</button></div>
</div>

<div id="main" style="display:none">
 <div class="bar"><div id="prog"></div></div>
 <div class="card">
  <div class="meta" id="meta"></div>
  <div class="post" id="post"></div>
  <div class="q">Stage</div>
  <div class="opts" id="stage"></div>
  <div class="q">Pain persisting 3+ months post-procedure (PVPS)?</div>
  <div class="opts" id="pvps"></div>
  <div class="q">Explicit regret?</div>
  <div class="opts" id="regret"></div>
  <div class="q">About someone else (secondhand)?</div>
  <div class="opts" id="secondhand"></div>
  <div class="q">Notes (optional)</div>
  <textarea id="notes" placeholder="e.g. clinician diagnosed PVPS at 10 weeks"></textarea>
  <div class="row">
   <button class="nav" id="back" onclick="go(-1)">Back</button>
   <span class="hint" id="count"></span>
   <button class="primary" id="next" onclick="go(1)">Next</button>
  </div>
 </div>
</div>

<div id="done" class="card" style="display:none">
 <h2>All done. Thank you.</h2>
 <p>Tap below to download your answers, then send the file back.</p>
 <div class="row"><button class="nav" onclick="review()">Review answers</button><button class="primary" onclick="download()">Download CSV</button></div>
</div>

</div><script>
const POSTS = __POSTS__;
const NAME = "__NAME__";
const KEY = "pvps_survey_" + NAME;
const OPTS = {
  stage: [["pre","Pre-op"],["early","Early (<3 mo)"],["late","Late (3+ mo)"],["reversal","Reversal"],["other","Other"]],
  pvps: [["1","Yes"],["0","No"]],
  regret: [["1","Yes"],["0","No"]],
  secondhand: [["1","Yes"],["0","No"]],
};
let ans = JSON.parse(localStorage.getItem(KEY) || "{}");
let i = 0;

function start(){ document.getElementById("intro").style.display="none";
  document.getElementById("main").style.display="block";
  i = firstUnanswered(); render(); }
function firstUnanswered(){ for (let k=0;k<POSTS.length;k++){ if(!complete(ans[POSTS[k].id])) return k; } return 0; }
function complete(a){ return a && a.stage && a.pvps!==undefined && a.regret!==undefined && a.secondhand!==undefined; }
function cur(){ const p=POSTS[i]; if(!ans[p.id]) ans[p.id]={notes:""}; return ans[p.id]; }
function save(){ localStorage.setItem(KEY, JSON.stringify(ans)); }

function render(){
  const p = POSTS[i], a = cur();
  document.getElementById("meta").textContent = `Post ${i+1} of ${POSTS.length}  ·  r/${p.subreddit}  ·  ${p.n_words} words`;
  document.getElementById("post").textContent = p.text;
  for (const f of Object.keys(OPTS)){
    const box = document.getElementById(f); box.innerHTML="";
    for (const [v,label] of OPTS[f]){
      const b=document.createElement("button"); b.textContent=label;
      if (a[f]===v) b.classList.add("sel");
      b.onclick=()=>{ a[f]=v; save(); render(); };
      box.appendChild(b);
    }
  }
  const t=document.getElementById("notes"); t.value=a.notes||""; t.oninput=()=>{a.notes=t.value; save();};
  document.getElementById("back").disabled = (i===0);
  document.getElementById("next").disabled = !complete(a);
  const n = POSTS.filter(p=>complete(ans[p.id])).length;
  document.getElementById("count").textContent = `${n}/${POSTS.length} answered`;
  document.getElementById("prog").style.width = (100*n/POSTS.length)+"%";
  document.getElementById("post").scrollTop = 0; window.scrollTo(0,0);
}
function go(d){ i += d;
  if (i >= POSTS.length){ document.getElementById("main").style.display="none"; document.getElementById("done").style.display="block"; return; }
  if (i < 0) i = 0; render(); }
function review(){ i=0; document.getElementById("done").style.display="none"; document.getElementById("main").style.display="block"; render(); }
function csvq(s){ return '"' + String(s==null?"":s).replace(/"/g,'""') + '"'; }
function download(){
  const rows=[["id","reviewer","stage","pvps","regret","secondhand","notes"]];
  for (const p of POSTS){ const a=ans[p.id]||{}; rows.push([p.id,NAME,a.stage||"",a.pvps||"",a.regret||"",a.secondhand||"",a.notes||""]); }
  const csv = rows.map(r=>r.map(csvq).join(",")).join("\n");
  const blob = new Blob([csv],{type:"text/csv"}); const url=URL.createObjectURL(blob);
  const a=document.createElement("a"); a.href=url; a.download=`pvps_labels_${NAME}.csv`; a.click();
}
</script></body></html>
"""


@app.command()
def main(
    name: str = typer.Option(..., help="Reviewer tag, e.g. urologist or leon."),
    human_file: Path = typer.Option(Path("data/labels/human_subset.csv")),
    llm_a: Path = typer.Option(Path("data/labels/label_sample_llm.csv")),
    llm_b: Path = typer.Option(Path("data/labels/label_sample_llm_opus.csv")),
    n_random: int = typer.Option(25),
    n_disagree: int = typer.Option(25, help="Posts where the two LLMs disagree on pvps."),
    out_dir: Path = typer.Option(Path("data/labels")),
    seed: int = typer.Option(42),
):
    """Write data/labels/survey_<name>.html with the drawn posts embedded."""
    sub = pd.read_csv(human_file)
    pool = sub.copy()

    picks = []
    if n_disagree and llm_a.exists() and llm_b.exists():
        a = pd.read_csv(llm_a)[["id", "llm_pvps"]]
        b = pd.read_csv(llm_b)[["id", "llm_pvps"]]
        dis = a.merge(b, on="id", suffixes=("_a", "_b"))
        dis = dis[dis["llm_pvps_a"] != dis["llm_pvps_b"]]
        cand = pool[pool["id"].isin(dis["id"])]
        take = cand.sample(min(n_disagree, len(cand)), random_state=seed)
        picks.append(take.assign(draw="disagree"))
        pool = pool.drop(take.index)
        typer.echo(f"disagreements in subset: {len(cand)}, took {len(take)}")
    elif n_disagree:
        typer.echo("second LLM file missing; drawing random only")
        n_random += n_disagree

    take = pool.sample(min(n_random, len(pool)), random_state=seed + 1)
    picks.append(take.assign(draw="random"))
    posts = pd.concat(picks).sample(frac=1, random_state=seed + 2)

    records = [
        {"id": r.id, "subreddit": r.subreddit, "n_words": int(r.n_words),
         "text": html.unescape(str(r.text))}
        for r in posts.itertuples()
    ]
    page = (TEMPLATE.replace("__POSTS__", json.dumps(records, ensure_ascii=False))
                    .replace("__NAME__", name).replace("__N__", str(len(records))))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"survey_{name}.html"
    out.write_text(page, encoding="utf-8")
    posts[["id", "draw"]].to_csv(out_dir / f"survey_{name}_ids.csv", index=False)
    typer.echo(f"{len(records)} posts -> {out}  ({posts['draw'].value_counts().to_dict()})")


if __name__ == "__main__":
    app()
