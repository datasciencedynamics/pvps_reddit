<p align="left">
  <img src="https://raw.githubusercontent.com/datasciencedynamics/datasciencedynamics.github.io/refs/heads/main/Astro/public/data_science_dynamics_logo.svg" alt="Data Science Dynamics" width="250"/>
</p>
<table border="0" cellspacing="0" cellpadding="0">
  <tr>
    <td valign="middle">
      <h1>PVPS Reddit</h1>
      <p>Definition-based measurement of chronic post-vasectomy pain (PVPS) in Reddit posts: a published codebook, LLM annotation under that codebook, a distilled RoBERTa classifier, and a head-to-head comparison against keyword counting on the same posts.</p>
    </td>
    <td valign="middle" width="200" align="center">
      <img src="https://raw.githubusercontent.com/datasciencedynamics/datasciencedynamics.github.io/refs/heads/main/Astro/public/pvps_reddit_logo.svg" alt="pvps_reddit" width="200"/>
    </td>
  </tr>
</table>

**Core finding (preliminary).** On 691 randomly sampled r/Vasectomy posts, 48.6% mention a pain word, 27.5% mention a pain word and a duration word, and 4.6% (95% CI 3.3 to 6.5) describe pain persisting three or more months post-procedure under a written clinical definition. The any-pain-word rule gives a rate about 10x the codebook rate (ratio 10.5, 95% CI 7.8 to 15.3); only about one in ten posts that mention pain meets the definition. Two independent LLM raters applying the codebook agree at Cohen's kappa 0.94 on the PVPS label (n = 900).

Author: Leonid Shpaner. Affiliation for this work: University of San Diego.

---

## Contents

- [What the project does](#what-the-project-does)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Pipeline](#pipeline)
  - [Run everything, start to finish](#run-everything-start-to-finish)
  - [1. Data pull](#1-data-pull)
  - [2. Preprocessing](#2-preprocessing)
  - [3. Annotation sample](#3-annotation-sample)
  - [4. LLM annotation](#4-llm-annotation)
  - [5. Agreement and keyword comparison](#5-agreement-and-keyword-comparison)
  - [6. Splits](#6-splits)
  - [7. Models](#7-models)
  - [8. Evaluation](#8-evaluation)
  - [9. Optional human review](#9-optional-human-review)
- [Makefile reference](#makefile-reference)
- [Outputs and logs](#outputs-and-logs)
- [Codebook](#codebook)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [Reproducibility](#reproducibility)
- [Ethics](#ethics)
- [Citation](#citation)

---

## What the project does

Prior work estimated PVPS discourse on Reddit by counting posts containing the word "pain" (6 to 8%). That counts "nervous about pain," "no pain at all," and "day 3, sore" as hits. This project replaces the keyword with a definition:

> A post is PVPS-positive when the author (or the person described) has had a vasectomy, reports pain in the scrotum, testicle, groin, or epididymis or with ejaculation, and that pain was present at or beyond three months after the procedure (or a clinician named it PVPS or chronic orchialgia).

The full operational rules, edge cases, and worked examples are in [`CODEBOOK.md`](CODEBOOK.md).

The pipeline then:

1. pulls every post from r/Vasectomy and r/postvasectomypain (2016 to present) via the Arctic Shift API,
2. cleans the corpus to self-posts with a readable body,
3. draws a 1,500-post annotation sample (800 random, 700 enriched for pain-plus-duration language),
4. labels the sample with two LLMs (Claude Sonnet and Claude Opus) using the codebook as the system prompt,
5. measures inter-rater agreement and compares codebook prevalence against keyword prevalence on the same posts,
6. trains three classifiers (TF-IDF + logistic regression, CatBoost with native text features, fine-tuned RoBERTa via Optuna) on the labels,
7. evaluates them on a consensus test set with bootstrap confidence intervals and calibration.

The trained classifier can then score the full 23,545-post corpus for monthly trend analysis.

---

## Repository layout

```
pvps_reddit/
├── CODEBOOK.md               annotation rules (frozen v1.0)
├── Makefile                  every stage as a target; `make help` lists them
├── requirements.txt
├── data_gen.py               raw pull from Arctic Shift -> data/raw/   (no filtering here)
├── preprocessing.py          cleaning -> data/processed/posts.parquet
├── core/
│   ├── data.py               load_raw, clean_posts, monthly_counts
│   ├── stats.py              kappa with bootstrap CI, Wilson interval
│   └── config.py             model_tuner / CatBoost definitions (ported from dusc_nuforc)
├── labeling/
│   ├── make_label_sample.py  stratified 1,500-post draw with sampling weights
│   ├── llm_label.py          LLM annotator (Anthropic or OpenAI), resumable
│   ├── llm_vs_llm.py         agreement between two LLM label files
│   ├── keyword_label.py      Pimbblet-style keyword rater on the same sample
│   ├── agreement.py          human-vs-LLM agreement and LLM prevalence
│   ├── pick_human_subset.py  draws the 300-post gold subset
│   ├── label_cli.py          terminal labeler (optional human review)
│   ├── make_survey.py        phone-friendly HTML survey for a reviewer
│   └── import_survey.py      merges a returned survey CSV
├── modeling/
│   ├── build_splits.py       train / val / test; test = consensus or human labels
│   ├── train.py              bertuner: Optuna search + final RoBERTa/BERT/DistilBERT
│   ├── train_cat.py          model_tuner: CatBoost text-only, Platt-calibrated, .cbm export
│   ├── evaluation.py         LR baseline, CatBoost, BERT on test; CIs; calibration
│   └── score_corpus.py       p_pvps for every cleaned post (trend figure input)
├── notebooks/
│   └── paper_results.ipynb   every table and figure for the manuscript (model_metrics)
├── assets/
│   └── logo.svg
├── data/                     gitignored
│   ├── raw/                  *_posts.parquet per subreddit
│   ├── processed/            posts.parquet, monthly_counts.csv, splits/
│   └── labels/               sample, LLM labels, keyword labels, agreement outputs
├── models/                   gitignored; results/<outcome>/ and eval/<outcome>/
└── mlruns/                   gitignored; MLflow tracking
```

`data/`, `models/`, `mlruns/`, and any virtual environment are never committed.

---

## Setup

Python 3.12. The venv is created on top of an existing conda environment so it inherits the interpreter.

```bash
conda activate conda_312
make create_venv            # python -m venv pvps_venv
source pvps_venv/bin/activate
make requirements
make create_folders
```

`requirements.txt` pins `model_tuner==0.0.34b8`, which in turn pins `scikit-learn<1.9` and `pandas<2.2.3`. Both are installed at compatible versions by `make requirements`.

LLM annotation needs an API key in the environment:

```bash
export ANTHROPIC_API_KEY=...     # default provider
export OPENAI_API_KEY=...        # only if LLM_PROVIDER=openai
```

Training RoBERTa at 512 tokens wants a GPU; the full Optuna search (3 encoders, 10 trials) took about 50 minutes on a laptop GPU. `make train_smoke` is a CPU-sized sanity check.

---

## Pipeline

Every stage is a Makefile target, writes its outputs under `data/` or `models/`, and tees its console output to a `.txt` log next to those outputs.

### Run everything, start to finish

There are two scenarios. Activate the venv first in both.

**A. Fresh clone (no data yet).** Run in this order. Steps 5 and 6 call a paid API; everything else is free and local.

| # | command | what it does | needs |
|---|---|---|---|
| 1 | `make create_folders` | creates `data/` and `models/` | |
| 2 | `make data_gen` | pulls raw posts | internet |
| 3 | `make preprocessing` | cleans the corpus | step 2 |
| 4 | `make label_sample human_subset` | draws the 1,500-post sample, then the 300-post test pool | step 3 |
| 5 | `make llm_label` | rater A (Sonnet) labels the sample | step 4, API key |
| 6 | `make llm_label LLM_MODEL=claude-opus-5-5 LLM_TAG=_opus` | rater B (Opus) labels the sample | step 4, API key |
| 7 | `make llm_vs_llm keyword_label agreement` | kappa, keyword comparison, prevalence | steps 5, 6 |
| 8 | `make build_splits` | train / val / test | steps 4 to 6 |
| 9 | `make train_bert` | RoBERTa search and final fit | step 8, GPU |
| 10 | `make train_cat` | CatBoost baseline | step 8 |
| 11 | `make eval_models` | test metrics for all models | steps 9, 10 |
| 12 | `make score_corpus` | scores every cleaned post | step 9, GPU |
| 13 | `make paper_results` | every table and figure | all of the above |

Shortcuts: `make full_pipeline` covers steps 1 to 3 plus `label_sample`, and stops before the paid steps. `make train_eval_pipeline` covers steps 8 to 12.

**B. Data and labels already exist.** Start at step 7:

```bash
make llm_vs_llm keyword_label agreement
make train_eval_pipeline
make paper_results
```

> **Warning:** once posts are labeled, do not rerun `data_gen`, `label_sample`, or `full_pipeline` in the same folder. `data_gen` appends new posts, and `label_sample` overwrites `label_sample.csv` with a draw that may no longer match the paid labels. Back up first: `cp -r data/labels data/labels_backup`.

### 1. Data pull

```bash
make data_gen
```

`data_gen.py` pages the [Arctic Shift](https://arctic-shift.photon-reddit.com) API by `created_utc` for each subreddit in `SUBREDDITS`, retries with exponential backoff on 422/429/5xx, checkpoints every 20 pages, and resumes from the saved Parquet on rerun. It fetches and saves only; no filtering happens here.

Fields kept: `id, subreddit, created_utc, title, selftext, score, num_comments, upvote_ratio, link_flair_text, is_self, over_18, removed_by_category`.

Result (Nov 2026): 26,468 posts from r/Vasectomy (2013 to 2026) and 3,396 from r/postvasectomypain (2018 to 2026).

### 2. Preprocessing

```bash
make preprocessing
```

`core.data.clean_posts` drops link posts, `[removed]`/`[deleted]`/empty bodies, and mod-removed posts; joins title and body into `text`; dedupes on id and on exact text. Writes `data/processed/posts.parquet` and `monthly_counts.csv`.

Result: 23,545 posts (79% of raw): 20,620 r/Vasectomy, 2,925 r/postvasectomypain. Median 98 words, p90 353.

### 3. Annotation sample

```bash
make label_sample
make human_subset     # 300-post pool that becomes the test set
```

Two strata, both labeled:

| stratum | n | how drawn | purpose |
|---|---|---|---|
| random | 800 | uniform from the corpus | unbiased prevalence estimate |
| enriched | 700 | pain word AND duration word; half from r/postvasectomypain | enough positives to train on |

Each row carries `stratum` and `weight` (population / sampled). Posts are shuffled so labeling order carries no signal. Of the corpus, 32.7% matched the pain-plus-duration pattern.

### 4. LLM annotation

```bash
make llm_label                                      # Claude Sonnet, all 1,500
make llm_label LLM_MODEL=claude-opus-5-5 LLM_TAG=_opus   # second rater
```

`llm_label.py` sends each post with the full `CODEBOOK.md` as the system prompt, at the models' default sampling settings, and parses a JSON reply with `stage`, `pvps`, `regret`, `secondhand`, and a one-sentence `reason` citing the deciding words. It appends to the output CSV as it goes, skips already-labeled ids on rerun, and halts on billing or auth errors. `LLM_TAG` gives each rater its own file.

The codebook is frozen; any change after labeling begins is a version bump reported in the paper.

### 5. Agreement and keyword comparison

```bash
make llm_vs_llm        # Sonnet vs Opus: kappa, confusion tables, disagreement list
make keyword_label     # keyword rater on the same sample + prevalence comparison
make agreement         # LLM prevalence by subreddit and stage (and human-vs-LLM if labels exist)
```

Current results (Sonnet vs Opus, 900 posts in common):

| field | kappa (95% CI) | agreement |
|---|---|---|
| pvps | 0.942 (0.914 to 0.965) | 97.8% |
| stage | 0.920 (0.898 to 0.941) | 94.7% |
| regret | 0.802 (0.717 to 0.875) | 97.4% |
| secondhand | 0.711 (0.608 to 0.800) | 96.4% |

Prevalence, r/Vasectomy, random stratum (n = 691):

| definition | prevalence (95% CI) |
|---|---|
| any pain word | 48.6% (44.9 to 52.3) |
| pain word + duration word | 27.5% (24.3 to 30.9) |
| codebook (LLM) | 4.6% (3.3 to 6.5) |

By stage (random stratum): pre-op 0 of 146 positive, early recovery 1 of 419, late (3+ months) 77 of 152 (50.7%), reversal 13 of 20. The late-stage figure is the self-selection effect in one number; the pre/early rows show the codebook's duration rule holding. Stage distribution: 52% early recovery, 19% late, 18% pre-op, 8% other, 2.5% reversal.

Reposted stories (`make check_reposts`): about half of r/postvasectomypain is stories copied from other sites, so the key results are also computed on original posts only.

| result | all posts | original posts only |
|---|---|---|
| r/Vasectomy prevalence | 4.6% (3.3 to 6.5), n = 691 | 4.5% (3.2 to 6.3), n = 690 |
| r/postvasectomypain prevalence | 54.1% (44.8 to 63.2), n = 109 | 50.8% (38.6 to 62.9), n = 61 |
| PVPS kappa, Sonnet vs Opus | 0.942 (0.914 to 0.965), n = 900 | 0.939 (0.904 to 0.972), n = 749 |
| r/postvasectomypain, mean predicted, full archive | 65.1%, n = 2,925 | 48.1%, n = 1,420 |
| test AUC, RoBERTa | 0.981 (0.963 to 0.993), n = 181 | 0.967 (0.935 to 0.990), n = 145 |
| test AUC, CatBoost | 0.976 | 0.969 |
| test AUC, TF-IDF + LR | 0.964 | 0.943 |

### 6. Splits

```bash
make build_splits
```

- **test**: the 300-post gold subset (`human_subset.csv`), restricted to posts where both LLM raters agree on `pvps` (`label_source = consensus`). If human labels are present in `human_subset.csv`, they are used instead (`label_source = human`). If neither exists, LLM labels stand in as a loudly flagged placeholder.
- **train / val**: the remaining 1,200 posts with Sonnet labels, 80/20 stratified on `pvps`.

Current test set: 181 posts (181 of 184 covered subset posts agreed; 3 disagreements dropped).

### 7. Models

```bash
make train_bert        # bertuner: Optuna over distilbert / bert-base / roberta-base
make train_cat         # model_tuner: CatBoost with native text_features
make train_smoke       # CPU sanity check: distilbert, 2 trials, 128 tokens
```

**RoBERTa (bertuner).** `modeling/train.py` wraps `bertuner.BERTuneClassifier` with the fixed splits, searches learning rate, batch size, loss (weighted / focal), label smoothing, dropout, scheduler, and encoder, optimizing validation average precision, then retrains the best configuration and tunes the decision threshold for F1 on validation. Everything is logged to MLflow (`make mlflow_ui`, port 5501). Bio_ClinicalBERT is available as a `MODELS` option for a clinical-vs-general encoder comparison.

Search result (Dec 2026, consensus test): roberta-base, lr 9e-6, batch 8, weighted loss; validation AUC 0.954, AP 0.861, F1 0.843.

**CatBoost (model_tuner).** `modeling/train_cat.py` follows the `cat_text_only` path from `dusc_nuforc`: `model_tuner.Model` with a passthrough pipeline, `text_features=[0]`, randomized search over CatBoost's text-processing options (BoW, BM25, NaiveBayes), early stopping on validation, Platt calibration fitted on validation probabilities, an F1-tuned threshold on the calibrated validation probabilities, and export of the native `.cbm` plus `calibration.json`. Uses `custom_splits` so it scores the same test posts as RoBERTa.

**TF-IDF + logistic regression** is fit inside `evaluation.py` as the linear baseline.

### 8. Evaluation

```bash
make eval_models
```

`modeling/evaluation.py` scores all three models on the test split: AUC, average precision, Brier score, and F1 at the tuned threshold, each with a 2,000-resample bootstrap 95% CI, plus a five-bin calibration table for the BERT model. Writes `models/eval/<outcome>/metrics.json` and `test_predictions.csv`.

Consensus test set (n = 181, 28.2% positive):

| model | AUC (95% CI) | AP | Brier | F1 | recall |
|---|---|---|---|---|---|
| TF-IDF + LR | 0.964 (0.937 to 0.986) | 0.914 | 0.114 | 0.821 | 0.765 |
| RoBERTa-base | 0.981 (0.963 to 0.993) | 0.953 | 0.064 | 0.885 | 0.902 |

RoBERTa improves mainly on recall and Brier score. On r/Vasectomy test posts alone its AUC is 0.951 and its PPV is 0.56, because positives are rare there.

Corpus scores from `score_corpus` are provisional. The model was trained on an enriched sample (about 26% positive) with a weighted loss, so its mean probability is expected to run high on r/Vasectomy, where about 5% of posts are positive. The prevalence estimate to cite is the random-stratum figure (4.6%).

```bash
make score_corpus      # p_pvps for all 23,545 posts -> data/processed/posts_scored.parquet
make paper_results     # executes notebooks/paper_results.ipynb -> outputs/paper/
```

### 9. Optional human review

The repo carries tooling for human annotation that is not currently used:

```bash
make label LABEL_LIMIT=50                           # terminal labeler, resumable
make survey SURVEY_NAME=reviewer SURVEY_RANDOM=50   # single-file HTML survey for a phone
make import_survey SURVEY_CSV=path/to/returned.csv  # merge a reviewer's answers
make agreement                                      # human-vs-LLM kappa
```

If human labels are added to `human_subset.csv`, `build_splits` switches the test set to them automatically and `agreement` reports human-vs-LLM kappa with bootstrap CIs. The survey is blind: no model labels are embedded.

---

## Makefile reference

`make help` prints every documented target. The variables most worth overriding:

| variable | default | used by |
|---|---|---|
| `SUBREDDITS` | `Vasectomy postvasectomypain` | data_gen |
| `N_RANDOM`, `N_ENRICHED` | 800, 700 | label_sample |
| `LLM_PROVIDER`, `LLM_MODEL`, `LLM_TAG`, `LLM_LIMIT` | anthropic, claude-sonnet-5-5, (none), 0 | llm_label |
| `LLM_B_FILE` | `label_sample_llm_opus.csv` | llm_vs_llm |
| `MODELS`, `N_TRIALS`, `MAX_LEN` | `distilbert bert-base roberta-base`, 10, 512 | train_bert |
| `CAT_N_ITER` | 0 (use config) | train_cat |
| `SEED` | 42 | sampling and splits |

`make full_pipeline` runs folders, data pull, preprocessing, and the annotation sample. `make train_eval_pipeline` runs splits, both trainers, evaluation, and corpus scoring. `make paper_results` executes the notebook that builds every table and figure.

---

## Outputs and logs

| stage | outputs | log |
|---|---|---|
| data_gen | `data/raw/<sub>_posts.parquet` | `data/raw/data_gen.txt` |
| preprocessing | `data/processed/posts.parquet`, `monthly_counts.csv` | `data/processed/preprocessing.txt` |
| label_sample | `data/labels/label_sample.csv` | `data/labels/make_label_sample.txt` |
| llm_label | `data/labels/label_sample_llm<TAG>.csv` | `data/labels/llm_label<TAG>.txt` |
| llm_vs_llm | `data/labels/llm_disagreements.csv` | `data/labels/llm_vs_llm.txt` |
| keyword_label | `data/labels/label_sample_keyword.csv` | `data/labels/keyword_label.txt` |
| agreement | `data/labels/disagreements.csv` | `data/labels/agreement.txt` |
| build_splits | `data/processed/splits/{train,val,test}.csv` | `data/processed/build_splits.txt` |
| train_bert | `models/results/pvps/final_model/`, `final_metrics.json`, MLflow | `models/results/pvps/train.txt` |
| train_cat | `models/results/pvps/cat_text_only/*.cbm`, `calibration.json` | `models/results/pvps/train_cat.txt` |
| eval_models | `models/eval/pvps/metrics.json`, `test_predictions.csv` | `models/eval/pvps/eval.txt` |
| score_corpus | `data/processed/posts_scored.parquet` | `data/processed/score_corpus.txt` |
| paper_results | `outputs/paper/*.csv`, `*.png`, `*.svg` | `outputs/paper_results_executed.ipynb` |

---

## Codebook

[`CODEBOOK.md`](CODEBOOK.md) defines five fields per post:

| field | values |
|---|---|
| `stage` | pre, early (<3 mo), late (3+ mo), reversal, other |
| `pvps` | 0/1, the primary target |
| `regret` | 0/1, explicit statements only |
| `secondhand` | 0/1, author describes someone else |
| `notes` | free text |

Key rules: label what the author reports, not what you infer; pain under three months or with no stated duration is 0; a clinician diagnosis of PVPS overrides the duration rule; resolved pain that was present at 3+ months still counts; secondhand posts are labeled for the person described and flagged.

---

## Design decisions

- **Definition over keywords.** The prior Reddit estimate was a word count. The codebook makes "PVPS-positive" an operational definition that two raters can apply independently and that a classifier can learn.
- **Two strata.** A pure random sample would yield too few positives to train on; a keyword-enriched sample would bias prevalence. Both are drawn, both are labeled, and prevalence is reported from the random stratum only.
- **LLM annotation without human adjudication.** This is a stated limitation. Reliability is reported as agreement between two independent models under the same codebook (kappa 0.94 on the primary label). The paper is framed as a measurement-methods contribution, and the pipeline saves every label, reason, and disagreement under `data/labels/` for audit (`data/` is gitignored, so release needs a separate deposit).
- **Consensus test set.** Models are evaluated only on subset posts where both raters agree, so test labels are not one model's opinion.
- **Three classifiers.** A linear baseline, a gradient-boosted text model, and a transformer. The headline prevalence comes from the labeled random stratum and does not depend on any classifier.
- **Keyword replication on the same posts.** The comparison with the prior method is within-sample, not across papers.

---

## Limitations

- No human-annotated gold standard. Inter-model agreement measures consistency, not correctness.
- Reddit users skew young, male, English-speaking, and North American, and men in pain post more than men who are fine. Forum prevalence is an upper bound on a self-selected population, not an incidence estimate.
- The codebook is one operationalization of PVPS; the three-month rule follows the common clinical definition but other cut points exist.
- About half of r/postvasectomypain (1,505 of 2,925 posts, by a text rule) is stories reposted from other sites, some decades old, and 344 carry a metadata block that states the outcome. They are kept; `make check_reposts` reports the results without them.
- The second LLM rater covered 900 of 1,500 posts at the time of writing.

---

## Reproducibility

- Seeds: `SEED=42` for sampling and splits; `rstate=222` in `core/config.py` for model_tuner; bertuner trials are seeded through its own `seed` argument.
- LLM calls use the codebook text as the system prompt and the models' default sampling settings (these models do not accept a temperature), so relabeling can change some labels; model names are recorded in each label file's `llm_model` column.
- Every Makefile target logs its console output next to its artifacts.
- MLflow tracks every Optuna trial and the final model under `mlruns/`.

---

## Ethics

Public, non-interactive forum data. Reddit author names are not kept as a field, but post text is unedited and reposted stories often include the original poster's username. Post text is not distributed with this repository; posts are referred to by Reddit post id. No quotes longer than a short fragment appear in reported output.

---

## Citation

A manuscript is in preparation. Until then:

```
Shpaner L. pvps_reddit: definition-based measurement of post-vasectomy pain in online forums.
GitHub repository, 2026. https://github.com/datasciencedynamics/pvps_reddit
```

Prior work this project responds to:

- Pimbblet KA. Vasectomy, management, and pain: a natural language processing analysis of online communities. *Int J Urol Nurs.* 2025;19(2):e70016.
- Sandler MD, et al. Snip, support, and shared stories: exploring Reddit users' experiences with vasectomy. *Cureus.* 2024;16(10):e71374.
