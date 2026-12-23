"""
core/config.py

Model definitions for the classical text baseline, following the
model_tuner + CatBoost `cat_text_only` pattern from dusc_nuforc.
CatBoost consumes the raw text column directly (text_features=[0]) and
builds its own bag-of-words / BM25 / naive-Bayes features, so no
vectorizer sits in front of it.
"""

from catboost import CatBoostClassifier

rstate = 222
TEXT_COL = "text"

# CatBoost text-processing options to search over
_text_processing_options = [
    {
        "tokenizers": [{"tokenizer_id": "Space", "separator_type": "ByDelimiter",
                        "delimiter": " ", "lowercasing": "true"}],
        "dictionaries": [{"dictionary_id": "Word", "max_dictionary_size": "50000",
                          "occurrence_lower_bound": "3", "gram_order": "1"},
                         {"dictionary_id": "BiGram", "max_dictionary_size": "50000",
                          "occurrence_lower_bound": "3", "gram_order": "2"}],
        "feature_processing": {"default": [
            {"dictionaries_names": ["Word", "BiGram"],
             "feature_calcers": ["BoW"], "tokenizers_names": ["Space"]}]},
    },
    {
        "tokenizers": [{"tokenizer_id": "Space", "separator_type": "ByDelimiter",
                        "delimiter": " ", "lowercasing": "true"}],
        "dictionaries": [{"dictionary_id": "Word", "max_dictionary_size": "50000",
                          "occurrence_lower_bound": "3", "gram_order": "1"}],
        "feature_processing": {"default": [
            {"dictionaries_names": ["Word"],
             "feature_calcers": ["BoW", "BM25"], "tokenizers_names": ["Space"]}]},
    },
    {
        "tokenizers": [{"tokenizer_id": "Space", "separator_type": "ByDelimiter",
                        "delimiter": " ", "lowercasing": "true"}],
        "dictionaries": [{"dictionary_id": "Word", "max_dictionary_size": "50000",
                          "occurrence_lower_bound": "3", "gram_order": "1"},
                         {"dictionary_id": "BiGram", "max_dictionary_size": "50000",
                          "occurrence_lower_bound": "3", "gram_order": "2"}],
        "feature_processing": {"default": [
            {"dictionaries_names": ["Word", "BiGram"],
             "feature_calcers": ["BoW", "NaiveBayes"], "tokenizers_names": ["Space"]}]},
    },
]

cat_text_only = CatBoostClassifier(
    task_type="CPU",
    random_state=rstate,
    loss_function="Logloss",
    eval_metric="AUC",
    bootstrap_type="Bernoulli",
    text_features=[0],
    verbose=0,
)

cat_text_only_parameters = [{
    "cat_text_only__text_processing": _text_processing_options,
    "cat_text_only__depth": [4, 6, 8],
    "cat_text_only__learning_rate": [0.02, 0.03, 0.05],
    "cat_text_only__l2_leaf_reg": [3, 10, 30],
    "cat_text_only__n_estimators": [3000, 6000],
    "cat_text_only__early_stopping_rounds": [75, 150],
    "cat_text_only__subsample": [0.7, 0.8, 1.0],
    "cat_text_only__min_data_in_leaf": [5, 10],
    "cat_text_only__leaf_estimation_method": ["Newton"],
    "cat_text_only__verbose": [0],
}]

model_definitions = {
    "cat_text_only": {
        "clc": cat_text_only,
        "estimator_name": "cat_text_only",
        "tuned_parameters": cat_text_only_parameters,
        "randomized_grid": True,
        "n_iter": 5,
        "early": True,
    },
}
