
import os
import sys
import gc

import numpy as np
import pandas as pd

from scipy.stats import t, wilcoxon

from sklearn.base import clone
from sklearn.preprocessing import FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.linear_model import (
    LogisticRegression,
    SGDClassifier,
    PassiveAggressiveClassifier
)
from sklearn.naive_bayes import MultinomialNB

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE


# ==========================================
# PROJECT PATHS AND IMPORTS
# ==========================================

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from preprocessing.preprocess import (
    clean_texts,
    clean_texts_without_source_cues
)


# ==========================================
# CONFIGURATION
# ==========================================

DATA_DIR = os.path.join(PROJECT_DIR, "data")

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "outputs",
    "ml_evaluation"
)

RANDOM_STATE = 42

N_SPLITS = 5
N_REPEATS = 3
TOTAL_FOLDS = N_SPLITS * N_REPEATS

# For 5-fold CV, test/train ratio = 1/4.
TEST_TRAIN_RATIO = 1 / (N_SPLITS - 1)

TFIDF_CONFIG = {
    "max_features": 8000,
    "ngram_range": (1, 2),
    "min_df": 3,
    "max_df": 0.9
}

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1"
]

BASELINE_MODEL = "LogisticRegression"

# This script is currently configured for the
# source-cue-removal ablation experiment.
SOURCE_CUE_REMOVAL = True

DATASETS = {
    "Fake_True": [
        "cleaned_Fake.csv",
        "cleaned_True.csv"
    ],
    "Onion": [
        "cleaned_the_onion.csv",
        "cleaned_not_onion.csv"
    ],
    "WELFake_Dataset": [
        "cleaned_WELFake_Dataset.csv"
    ]
}


# ==========================================
# OUTPUT DIRECTORY
# ==========================================

def get_output_dir(source_cue_removal):

    if source_cue_removal:
        output_dir = os.path.join(
            OUTPUT_DIR,
            "source_cue_removed"
        )
    else:
        output_dir = OUTPUT_DIR

    os.makedirs(output_dir, exist_ok=True)

    return output_dir


# ==========================================
# LOAD AND VALIDATE DATASET
# ==========================================

def load_dataset(dataset_name):

    if dataset_name not in DATASETS:
        raise ValueError(
            f"Unknown dataset: {dataset_name}"
        )

    frames = []

    print(f"\nLoading {dataset_name}...")

    for filename in DATASETS[dataset_name]:

        file_path = os.path.join(
            DATA_DIR,
            filename
        )

        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"Dataset file not found: {file_path}"
            )

        print("Reading:", filename)

        frame = pd.read_csv(
            file_path,
            usecols=[
                "content",
                "clean_text",
                "label"
            ]
        )

        frames.append(frame)

    df = pd.concat(
        frames,
        ignore_index=True
    )

    del frames
    gc.collect()

    # Validate article text.
    df["content"] = (
        df["content"]
        .fillna("")
        .astype(str)
    )

    df["clean_text"] = (
        df["clean_text"]
        .fillna("")
        .astype(str)
    )

    # Validate labels.
    df["label"] = pd.to_numeric(
        df["label"],
        errors="coerce"
    )

    df = df[
        df["label"].isin([0, 1])
        & (df["content"].str.strip() != "")
        & (df["clean_text"].str.len() > 20)
    ].copy()

    df["label"] = df["label"].astype(int)

    # Remove duplicate cleaned text within the same class.
    df.drop_duplicates(
        subset=["clean_text", "label"],
        inplace=True
    )

    df.reset_index(drop=True, inplace=True)

    label_counts = df["label"].value_counts()

    if len(label_counts) != 2:
        raise ValueError(
            f"{dataset_name} does not contain both classes."
        )

    if label_counts.min() < N_SPLITS:
        raise ValueError(
            f"{dataset_name} has too few samples in one class."
        )

    print("\nDataset rows:", len(df))

    print("\nLabel counts:")
    print(label_counts.sort_index())

    print("\nLabel convention: 0 = FAKE, 1 = REAL")

    return df


# ==========================================
# CLASSIFIERS
# ==========================================

def get_classifiers():

    return {
        "LogisticRegression": LogisticRegression(
            max_iter=500,
            random_state=RANDOM_STATE
        ),

        "MultinomialNB": MultinomialNB(),

        "SGDClassifier": SGDClassifier(
            loss="log_loss",
            max_iter=500,
            random_state=RANDOM_STATE
        ),

        "PassiveAggressive": PassiveAggressiveClassifier(
            max_iter=500,
            random_state=RANDOM_STATE
        )
    }


# ==========================================
# COMPLETE ML PIPELINE
# ==========================================

def build_pipeline(
    classifier,
    source_cue_removal=False
):

    cleaner_function = (
        clean_texts_without_source_cues
        if source_cue_removal
        else clean_texts
    )

    return Pipeline([
        (
            "cleaner",
            FunctionTransformer(
                cleaner_function,
                validate=False
            )
        ),

        (
            "tfidf",
            TfidfVectorizer(**TFIDF_CONFIG)
        ),

        (
            "smote",
            SMOTE(
                random_state=RANDOM_STATE
            )
        ),

        (
            "classifier",
            clone(classifier)
        )
    ])


# ==========================================
# REPEATED STRATIFIED CROSS-VALIDATION
# ==========================================

def run_evaluation(
    dataset_name,
    source_cue_removal=False
):

    output_dir = get_output_dir(
        source_cue_removal
    )

    df = load_dataset(dataset_name)

    X = df["content"].to_numpy()
    y = df["label"].to_numpy()

    del df
    gc.collect()

    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE
    )

    classifiers = get_classifiers()

    fold_results = []

    experiment_name = (
        "SOURCE-CUE-REMOVAL ABLATION"
        if source_cue_removal
        else "BASELINE EVALUATION"
    )

    print("\nExperiment:", experiment_name)
    print("Dataset:", dataset_name)
    print("Total folds:", TOTAL_FOLDS)
    print("Class 1 is treated as REAL.")
    print("Processing one classifier at a time.")

    for fold_number, (train_idx, test_idx) in enumerate(
        cv.split(X, y),
        start=1
    ):

        X_train = X[train_idx]
        X_test = X[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        print(
            f"\n{dataset_name} - "
            f"Fold {fold_number}/{TOTAL_FOLDS}"
        )

        for model_name, classifier in classifiers.items():

            pipeline = build_pipeline(
                classifier,
                source_cue_removal=source_cue_removal
            )

            pipeline.fit(
                X_train,
                y_train
            )

            predictions = pipeline.predict(X_test)

            result = {
                "fold": fold_number,
                "model": model_name,

                "accuracy": accuracy_score(
                    y_test,
                    predictions
                ),

                "precision": precision_score(
                    y_test,
                    predictions,
                    pos_label=1,
                    zero_division=0
                ),

                "recall": recall_score(
                    y_test,
                    predictions,
                    pos_label=1,
                    zero_division=0
                ),

                "f1": f1_score(
                    y_test,
                    predictions,
                    pos_label=1,
                    zero_division=0
                )
            }

            fold_results.append(result)

            print(
                f"{model_name}: "
                f"Accuracy={result['accuracy']:.4f}, "
                f"F1={result['f1']:.4f}"
            )

            del pipeline
            del predictions

        del X_train, X_test
        del y_train, y_test

    # ======================================
    # SAVE FOLD-LEVEL RESULTS
    # ======================================

    results_df = pd.DataFrame(fold_results)

    scores_path = os.path.join(
        output_dir,
        f"fold_scores_{dataset_name}.csv"
    )

    results_df.to_csv(
        scores_path,
        index=False
    )

    print("\nFold scores saved:", scores_path)

    # ======================================
    # CALCULATE STATISTICS
    # ======================================

    calculate_statistics(
        results_df,
        dataset_name,
        output_dir
    )

    print(
        f"\n{dataset_name} evaluation completed."
    )

    del X, y
    del results_df, fold_results

    gc.collect()


# ==========================================
# MEAN, SD AND CORRECTED 95% CI
# ==========================================

def calculate_statistics(
    results_df,
    dataset_name,
    output_dir
):

    summary = []

    for model_name in results_df["model"].unique():

        model_data = results_df[
            results_df["model"] == model_name
        ]

        for metric in METRICS:

            values = model_data[metric].to_numpy()

            n = len(values)

            if n < 2:
                raise ValueError(
                    f"Insufficient fold results for "
                    f"{model_name}, {metric}."
                )

            mean_value = np.mean(values)

            sd_value = np.std(
                values,
                ddof=1
            )

            # Nadeau-Bengio corrected variance factor.
            correction_factor = (
                (1 / n) + TEST_TRAIN_RATIO
            )

            corrected_se = np.sqrt(
                correction_factor * (sd_value ** 2)
            )

            margin = (
                t.ppf(
                    0.975,
                    df=n - 1
                )
                * corrected_se
            )

            summary.append({
                "model": model_name,
                "metric": metric,
                "mean": mean_value,
                "standard_deviation": sd_value,
                "corrected_standard_error": corrected_se,
                "ci_95_lower": mean_value - margin,
                "ci_95_upper": mean_value + margin
            })

    summary_df = pd.DataFrame(summary)

    summary_path = os.path.join(
        output_dir,
        f"summary_{dataset_name}.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    print("\nMean, SD and corrected 95% CI:")

    print(
        summary_df.to_string(index=False)
    )

    print("\nSummary saved:", summary_path)

    run_statistical_tests(
        results_df,
        dataset_name,
        output_dir
    )


# ==========================================
# CORRECTED RESAMPLED T-TEST
# AND WILCOXON SIGNED-RANK TEST
# ==========================================

def run_statistical_tests(
    results_df,
    dataset_name,
    output_dir
):

    baseline = BASELINE_MODEL

    tests = []

    baseline_data = (
        results_df[
            results_df["model"] == baseline
        ]
        .sort_values("fold")
        .reset_index(drop=True)
    )

    if len(baseline_data) != TOTAL_FOLDS:
        raise ValueError(
            "Logistic Regression fold results are incomplete."
        )

    expected_folds = np.arange(
        1,
        TOTAL_FOLDS + 1
    )

    if not np.array_equal(
        baseline_data["fold"].to_numpy(),
        expected_folds
    ):
        raise ValueError(
            "Logistic Regression fold numbering is invalid."
        )

    for model_name in results_df["model"].unique():

        if model_name == baseline:
            continue

        comparison_data = (
            results_df[
                results_df["model"] == model_name
            ]
            .sort_values("fold")
            .reset_index(drop=True)
        )

        if len(comparison_data) != TOTAL_FOLDS:
            raise ValueError(
                f"Incomplete fold results for {model_name}."
            )

        if not np.array_equal(
            comparison_data["fold"].to_numpy(),
            expected_folds
        ):
            raise ValueError(
                f"Fold alignment error for {model_name}."
            )

        for metric in METRICS:

            differences = (
                comparison_data[metric].to_numpy()
                - baseline_data[metric].to_numpy()
            )

            n = len(differences)

            mean_difference = np.mean(differences)

            variance = np.var(
                differences,
                ddof=1
            )

            correction = (
                (1 / n) + TEST_TRAIN_RATIO
            )

            # Corrected resampled t-test.
            if np.isclose(variance, 0):

                if np.isclose(mean_difference, 0):
                    t_statistic = 0.0
                    t_p_value = 1.0
                else:
                    t_statistic = np.inf
                    t_p_value = 0.0

            else:

                corrected_se = np.sqrt(
                    correction * variance
                )

                t_statistic = (
                    mean_difference / corrected_se
                )

                t_p_value = 2 * t.sf(
                    abs(t_statistic),
                    df=n - 1
                )

            # Wilcoxon signed-rank test.
            if np.allclose(differences, 0):

                wilcoxon_statistic = 0.0
                wilcoxon_p_value = 1.0

            else:

                try:

                    (
                        wilcoxon_statistic,
                        wilcoxon_p_value
                    ) = wilcoxon(
                        differences,
                        alternative="two-sided",
                        zero_method="wilcox"
                    )

                except ValueError:

                    wilcoxon_statistic = np.nan
                    wilcoxon_p_value = np.nan

            tests.append({
                "comparison": (
                    f"{model_name} vs {baseline}"
                ),

                "metric": metric,

                "mean_difference": mean_difference,

                "corrected_t_statistic": t_statistic,

                "corrected_t_p_value": t_p_value,

                "wilcoxon_statistic": wilcoxon_statistic,

                "wilcoxon_p_value": wilcoxon_p_value
            })

    tests_df = pd.DataFrame(tests)

    tests_path = os.path.join(
        output_dir,
        f"statistical_tests_{dataset_name}.csv"
    )

    tests_df.to_csv(
        tests_path,
        index=False
    )

    print("\nStatistical tests:")

    print(
        tests_df.to_string(index=False)
    )

    print("\nStatistical tests saved:", tests_path)


# ==========================================
# RUN SOURCE-CUE-REMOVAL ABLATION
# ==========================================

if __name__ == "__main__":

    print("\n" + "=" * 65)
    print("TRUSTTRACE SOURCE-CUE-REMOVAL ABLATION")
    print("=" * 65)

    print(
        "\nSource-cue removal:",
        SOURCE_CUE_REMOVAL
    )

    print(
        "\nResults directory:",
        get_output_dir(SOURCE_CUE_REMOVAL)
    )

    for dataset_name in DATASETS:

        print("\n" + "=" * 65)
        print("STARTING DATASET:", dataset_name)
        print("=" * 65)

        try:

            run_evaluation(
                dataset_name,
                source_cue_removal=SOURCE_CUE_REMOVAL
            )

        except Exception as error:

            print(
                f"\nERROR while evaluating {dataset_name}: "
                f"{type(error).__name__}: {error}"
            )

            raise

        finally:
            gc.collect()

    print("\n" + "=" * 65)
    print("ALL THREE ABLATION DATASETS COMPLETED.")
    print("=" * 65)
