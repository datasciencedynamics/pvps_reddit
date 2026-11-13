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
SEED       ?= 42

############################## Training Globals ################################

# Label columns the classifier is trained on (defined in CODEBOOK.md)
OUTCOMES = pvps
# Hugging Face model names to fine-tune and compare
MODELS   = bert-base-uncased roberta-base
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