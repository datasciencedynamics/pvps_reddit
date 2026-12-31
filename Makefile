# Makefile
# ------------------------------------------------------------------------------
# GLOBALS
# ------------------------------------------------------------------------------
PROJECT_NAME = pvps_reddit
PYTHON_VERSION = 3.12
PYTHON_INTERPRETER = python
VENV_DIR = pvps_venv
CONDA_ENV_NAME = conda_312
MAKEFILE_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
PROJECT_DIRECTORY := $(abspath $(MAKEFILE_DIR))

RAW_DIR        ?= $(PROJECT_DIRECTORY)/data/raw
PROCESSED_DATA ?= $(PROJECT_DIRECTORY)/data/processed/posts.parquet
DATA_GEN_SCRIPT = $(PROJECT_DIRECTORY)/data_gen.py
PREPROC_SCRIPT  = $(PROJECT_DIRECTORY)/preprocessing.py
CSV_BACKUP     ?= --csv

############################## Data Gen Globals ################################

# Subreddits pulled from the Arctic Shift API; repeat --subreddit per name
SUBREDDITS = Vasectomy postvasectomypain
SINCE     ?= 2010-01-01

############################## Labeling Globals ################################

# Annotation sample: random stratum for prevalence, enriched stratum for positives
N_RANDOM   ?= 800
N_ENRICHED ?= 700
N_HUMAN    ?= 300
SEED       ?= 42

# LLM annotator; needs ANTHROPIC_API_KEY (or OPENAI_API_KEY) in the env
LLM_PROVIDER ?= anthropic
LLM_MODEL    ?= claude-sonnet-5-5
LLM_LIMIT    ?= 0
# suffix for the output file; a second rater uses e.g. LLM_TAG=_openai
LLM_TAG      ?=

############################## Training Globals ################################

# Label columns the classifier is trained on (defined in CODEBOOK.md)
OUTCOMES = pvps
# bertuner encoder keys to search over (see modeling/train.py MODEL_CHOICES)
MODELS   ?= distilbert bert-base roberta-base
N_TRIALS ?= 10
MAX_LEN  ?= 512

# ------------------------------------------------------------------------------
# COMMANDS
# ------------------------------------------------------------------------------

## Set up python interpreter environment
create_conda_env:
	@echo "Run 'conda create -n $(CONDA_ENV_NAME) python=$(PYTHON_VERSION)' to create conda environment"

# Target to create a virtual environment
create_venv:
	# Create the virtual environment using the specified Python version
	$(PYTHON_INTERPRETER) -m venv $(VENV_DIR)
	@echo "Virtual environment created with $(PYTHON_INTERPRETER)$(PYTHON_VERSION)"

# Target to activate the virtual environment (Unix-based systems)
activate_venv:
	@echo "Run 'conda deactivate' to deactivate the $(CONDA_ENV_NAME) conda environment"
	@echo "Run 'source $(VENV_DIR)/bin/activate' to activate the virtual environment"

# Target to clean the virtual environment
clean_venv:
	rm -rf $(VENV_DIR)
	@echo "Virtual environment removed"

## Install Python Dependencies
.PHONY: requirements
requirements:
	$(PYTHON_INTERPRETER) -m pip install -U pip
	$(PYTHON_INTERPRETER) -m pip install -r requirements.txt

## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete

setup_dir_venv: create_folders create_conda_env create_venv activate_venv

#################################################################################
# PROJECT RULES                                                                 #
#################################################################################

################################################################################
################################ Folder Creation  ##############################
################################################################################

.PHONY: create_folders
create_folders:
# Create data subdirectories
	mkdir -p data/raw data/processed data/labels
	mkdir -p models/results models/eval
	mkdir -p modeling labeling
	mkdir -p notebooks
	mkdir -p core

	touch data/processed/.gitkeep
	touch data/labels/.gitkeep
	touch models/results/.gitkeep
	touch models/eval/.gitkeep

	touch modeling/__init__.py
	touch labeling/__init__.py
	touch core/__init__.py

# Create models subdirectories for each outcome
	@for outcome in $(OUTCOMES); do \
		mkdir -p models/results/$$outcome; \
		mkdir -p models/eval/$$outcome; \
	done

################################################################################
####################### Data Gen (+) Preprocessing Pipeline ####################
################################################################################

## Pull raw posts from the Arctic Shift API into data/raw (resumes if interrupted)
.PHONY: data_gen
data_gen:
	@mkdir -p $(RAW_DIR)
	$(PYTHON_INTERPRETER) $(DATA_GEN_SCRIPT) \
		$(foreach s,$(SUBREDDITS),--subreddit $(s)) \
		--since $(SINCE) \
		$(CSV_BACKUP) \
	2>&1 | tee $(RAW_DIR)/data_gen.txt

## Clean raw posts into data/processed/posts.parquet and monthly counts
.PHONY: preprocessing
preprocessing: $(PROCESSED_DATA)

$(PROCESSED_DATA): $(PREPROC_SCRIPT) $(PROJECT_DIRECTORY)/core/data.py
	@mkdir -p $(dir $(PROCESSED_DATA))
	$(PYTHON_INTERPRETER) $(PREPROC_SCRIPT) $(CSV_BACKUP) \
	2>&1 | tee $(dir $(PROCESSED_DATA))preprocessing.txt

.PHONY: clean_data
clean_data:
	rm -f $(PROCESSED_DATA) $(basename $(PROCESSED_DATA)).csv

preproc_pipeline: data_gen preprocessing

################################################################################
################################# Labeling #####################################
################################################################################

## Draw the stratified annotation sample into data/labels (step 3)
.PHONY: label_sample
label_sample:
	@mkdir -p data/labels
	$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/labeling/make_label_sample.py \
		--input-data-file $(PROCESSED_DATA) \
		--out-dir ./data/labels \
		--n-random $(N_RANDOM) \
		--n-enriched $(N_ENRICHED) \
		--seed $(SEED) \
	2>&1 | tee data/labels/make_label_sample.txt

## Draw the human gold subset (half random, half enriched) into data/labels
.PHONY: human_subset
human_subset:
	$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/labeling/pick_human_subset.py \
		--input-data-file ./data/labels/label_sample.csv \
		--output-data-file ./data/labels/human_subset.csv \
		--n $(N_HUMAN) \
		--seed $(SEED)

## Label human_subset.csv in the terminal, one post at a time (resumable; LABEL_LIMIT=50)
LABEL_LIMIT ?= 0
.PHONY: label
label:
	$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/labeling/label_cli.py \
		--file ./data/labels/human_subset.csv \
		--limit $(LABEL_LIMIT)

## Build a phone-friendly HTML survey for a reviewer (SURVEY_NAME, SURVEY_RANDOM, SURVEY_DISAGREE)
SURVEY_NAME     ?= reviewer
SURVEY_RANDOM   ?= 25
SURVEY_DISAGREE ?= 25
.PHONY: survey
survey:
	$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/labeling/make_survey.py \
		--name $(SURVEY_NAME) \
		--human-file ./data/labels/human_subset.csv \
		--llm-a ./data/labels/label_sample_llm.csv \
		--llm-b ./data/labels/label_sample_llm_opus.csv \
		--n-random $(SURVEY_RANDOM) \
		--n-disagree $(SURVEY_DISAGREE) \
		--out-dir ./data/labels \
		--seed $(SEED)

## Import a returned survey CSV (SURVEY_CSV=path) into human_labels.csv and human_subset.csv
SURVEY_CSV ?=
.PHONY: import_survey
import_survey:
	$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/labeling/import_survey.py \
		--csv "$(SURVEY_CSV)" \
		--labels-file ./data/labels/human_labels.csv \
		--subset-file ./data/labels/human_subset.csv \
		--write-subset

## LLM-label the full sample from CODEBOOK.md (resumable; LLM_LIMIT=50 for a trial)
.PHONY: llm_label
llm_label:
	$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/labeling/llm_label.py \
		--input-data-file ./data/labels/label_sample.csv \
		--output-data-file ./data/labels/label_sample_llm$(LLM_TAG).csv \
		--codebook $(PROJECT_DIRECTORY)/CODEBOOK.md \
		--provider $(LLM_PROVIDER) \
		--model $(LLM_MODEL) \
		--limit $(LLM_LIMIT) \
	2>&1 | tee -a data/labels/llm_label$(LLM_TAG).txt

## Second LLM rater (OpenAI) into its own file; needs OPENAI_API_KEY
.PHONY: llm_label_openai
llm_label_openai:
	$(MAKE) llm_label LLM_PROVIDER=openai LLM_MODEL=gpt-4o-mini LLM_TAG=_openai

## LLM vs LLM agreement on all 1,500 (Sonnet vs Opus by default; LLM_B_FILE overrides)
LLM_B_FILE ?= ./data/labels/label_sample_llm_opus.csv
.PHONY: llm_vs_llm
llm_vs_llm:
	$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/labeling/llm_vs_llm.py \
		--file-a ./data/labels/label_sample_llm.csv \
		--file-b $(LLM_B_FILE) \
		--sample-file ./data/labels/label_sample.csv \
		--out-dir ./data/labels \
	2>&1 | tee data/labels/llm_vs_llm.txt

## Keyword (Pimbblet-style) labels on the same sample, with prevalence comparison
.PHONY: keyword_label
keyword_label:
	$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/labeling/keyword_label.py \
		--sample-file ./data/labels/label_sample.csv \
		--llm-file ./data/labels/label_sample_llm.csv \
		--output-file ./data/labels/label_sample_keyword.csv \
	2>&1 | tee data/labels/keyword_label.txt

## Human vs LLM kappa, confusion tables, disagreement list, LLM prevalence
.PHONY: agreement
agreement:
	$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/labeling/agreement.py \
		--human-file ./data/labels/human_subset.csv \
		--llm-file ./data/labels/label_sample_llm.csv \
		--sample-file ./data/labels/label_sample.csv \
		--out-dir ./data/labels \
	2>&1 | tee data/labels/agreement.txt

## Prevalence, kappa and test AUC without reposted stories (run after eval_models and score_corpus)
.PHONY: check_reposts
check_reposts:
	$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/labeling/check_reposts.py \
		--posts-file ./data/processed/posts.parquet \
		--scored-file ./data/processed/posts_scored.parquet \
		--sample-file ./data/labels/label_sample.csv \
		--file-a ./data/labels/label_sample_llm.csv \
		--file-b $(LLM_B_FILE) \
		--preds-file ./models/eval/pvps/test_predictions.csv \
	2>&1 | tee data/labels/check_reposts.txt

################################################################################
################################# Training #####################################
################################################################################

## Build train/val/test splits (test = human subset; LLM placeholder until labeled)
.PHONY: build_splits
build_splits:
	$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/modeling/build_splits.py \
		--sample-file ./data/labels/label_sample.csv \
		--llm-file ./data/labels/label_sample_llm.csv \
		--human-file ./data/labels/human_subset.csv \
		--llm-b-file ./data/labels/label_sample_llm_opus.csv \
		--out-dir ./data/processed/splits \
		--seed $(SEED) \
	2>&1 | tee data/processed/build_splits.txt

## Optuna search + final bertuner model per outcome (MODELS, N_TRIALS, MAX_LEN)
.PHONY: train_bert
train_bert:
	@for outcome in $(OUTCOMES); do \
		mkdir -p models/results/$$outcome; \
		$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/modeling/train.py \
			--outcome $$outcome \
			--splits-dir ./data/processed/splits \
			--models-dir ./models/results \
			$(foreach m,$(MODELS),--models $(m)) \
			--n-trials $(N_TRIALS) \
			--max-length $(MAX_LEN) \
			--seed $(SEED) \
			2>&1 | tee models/results/$$outcome/train.txt; \
	done

## Text-only CatBoost via model_tuner on the same splits (CAT_N_ITER overrides config)
CAT_N_ITER ?= 0
.PHONY: train_cat
train_cat:
	@for outcome in $(OUTCOMES); do \
		mkdir -p models/results/$$outcome; \
		$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/modeling/train_cat.py \
			--outcome $$outcome \
			--splits-dir ./data/processed/splits \
			--results-dir ./models/results \
			--n-iter $(CAT_N_ITER) \
			2>&1 | tee models/results/$$outcome/train_cat.txt; \
	done

## CPU smoke test: distilbert only, 2 trials, short inputs
.PHONY: train_smoke
train_smoke:
	$(MAKE) train_bert MODELS=distilbert N_TRIALS=2 MAX_LEN=128

## Baseline + CatBoost + BERT test metrics with bootstrap CIs and calibration
.PHONY: eval_models
eval_models:
	@for outcome in $(OUTCOMES); do \
		mkdir -p models/eval/$$outcome; \
		$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/modeling/evaluation.py \
			--outcome $$outcome \
			--splits-dir ./data/processed/splits \
			--models-dir ./models/results \
			--eval-dir ./models/eval \
			2>&1 | tee models/eval/$$outcome/eval.txt; \
	done

## Score every cleaned post with the final BERT model (for the trend figure)
.PHONY: score_corpus
score_corpus:
	@for outcome in $(OUTCOMES); do \
		$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/modeling/score_corpus.py \
			--outcome $$outcome \
			--posts-file ./data/processed/posts.parquet \
			--models-dir ./models/results \
			--output-file ./data/processed/posts_scored.parquet \
			2>&1 | tee data/processed/score_corpus.txt; \
	done

## Execute the paper-results notebook headless (tables + figures -> outputs/paper/)
.PHONY: paper_results
paper_results:
	mkdir -p outputs/paper
	jupyter nbconvert --to notebook --execute notebooks/paper_results.ipynb \
		--output paper_results_executed.ipynb --output-dir outputs \
		--ExecutePreprocessor.timeout=1800

train_eval_pipeline: build_splits train_bert train_cat eval_models score_corpus corpus_prevalence

.PHONY: mlflow_ui
mlflow_ui:
	mlflow ui --backend-store-uri mlruns --host 0.0.0.0 --port 5501

################################################################################
############################## Master Pipeline #################################
################################################################################

## Everything from API pull to annotation sample, in order
.PHONY: full_pipeline
full_pipeline:
	$(MAKE) create_folders
	$(MAKE) preproc_pipeline
	$(MAKE) label_sample

## Delete all results (models, data/processed); keeps data/raw and data/labels
.PHONY: clean_results
clean_results:
	rm -rf models data/processed

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)

## Calibration check and corrected corpus prevalence (epitext)
.PHONY: corpus_prevalence
corpus_prevalence:
	$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/modeling/corpus_prevalence.py --outcome pvps 2>&1 | tee data/processed/corpus_prevalence.txt
