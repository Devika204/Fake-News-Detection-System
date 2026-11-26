
import os
import sys
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------
# PROJECT PATHS
# --------------------------------

PROJECT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

DATA_FOLDER = os.path.join(PROJECT_DIR, "data")
MODEL_FOLDER = os.path.join(PROJECT_DIR, "models")
RESULT_FOLDER = os.path.join(PROJECT_DIR, "results")

os.makedirs(MODEL_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)


# --------------------------------
# IMPORTS
# --------------------------------

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import (
    LogisticRegression,
    SGDClassifier,
    PassiveAggressiveClassifier
)

from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from sklearn.preprocessing import FunctionTransformer

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

# Shared cleaning function used during training and deployment
from preprocessing.preprocess import clean_texts


# --------------------------------
# CONFIGURATION
# --------------------------------

RANDOM_STATE = 42
TEST_SIZE = 0.20

TFIDF_CONFIG = {
    "max_features": 8000,
    "ngram_range": (1, 2),
    "min_df": 3,
    "max_df": 0.9
}


# --------------------------------
# LOAD CLEANED DATASETS
# --------------------------------

def load_datasets():

    datasets = {}

    # Fake + True dataset
    fake_path = os.path.join(
        DATA_FOLDER, "cleaned_Fake.csv"
    )

    true_path = os.path.join(
        DATA_FOLDER, "cleaned_True.csv"
    )

    if os.path.exists(fake_path) and os.path.exists(true_path):

        fake_df = pd.read_csv(fake_path)
        true_df = pd.read_csv(true_path)

        datasets["Fake_True"] = pd.concat(
            [fake_df, true_df],
            ignore_index=True
        )

    # Onion dataset
    onion_fake_path = os.path.join(
        DATA_FOLDER, "cleaned_the_onion.csv"
    )

    onion_real_path = os.path.join(
        DATA_FOLDER, "cleaned_not_onion.csv"
    )

    if (
        os.path.exists(onion_fake_path)
        and os.path.exists(onion_real_path)
    ):

        fake_df = pd.read_csv(onion_fake_path)
        real_df = pd.read_csv(onion_real_path)

        datasets["Onion"] = pd.concat(
            [fake_df, real_df],
            ignore_index=True
        )

    # WELFake dataset
    welfake_path = os.path.join(
        DATA_FOLDER, "cleaned_WELFake_Dataset.csv"
    )

    if os.path.exists(welfake_path):

        datasets["WELFake_Dataset"] = pd.read_csv(
            welfake_path
        )

    return datasets


# --------------------------------
# VALIDATE DATASET
# --------------------------------

def validate_dataset(df, dataset_name):

    required_columns = {
        "content",
        "clean_text",
        "label"
    }

    if not required_columns.issubset(df.columns):

        raise ValueError(
            f"{dataset_name}: Missing required columns. "
            f"Expected {required_columns}"
        )

    df = df[
        ["content", "clean_text", "label"]
    ].copy()

    df["content"] = (
        df["content"].fillna("").astype(str)
    )

    df["clean_text"] = (
        df["clean_text"].fillna("").astype(str)
    )

    df["label"] = pd.to_numeric(
        df["label"],
        errors="coerce"
    )

    df = df.dropna(subset=["label"])

    df = df[df["label"].isin([0, 1])]

    df["label"] = df["label"].astype(int)

    df = df[
        (df["content"].str.strip() != "") &
        (df["clean_text"].str.len() > 20)
    ]

    df = df.drop_duplicates(
        subset=["clean_text", "label"]
    )

    if df["label"].nunique() != 2:

        raise ValueError(
            f"{dataset_name}: Both classes are required."
        )

    return df.reset_index(drop=True)


# --------------------------------
# FINAL DEPLOYMENT PIPELINE
# --------------------------------

def train_final_pipeline(
    X_train,
    X_test,
    y_train,
    y_test,
    dataset_name
):

    print("\nTraining final deployment pipeline:", dataset_name)

    pipeline = Pipeline([

        (
            "cleaner",
            FunctionTransformer(
                clean_texts,
                validate=False
            )
        ),

        (
            "tfidf",
            TfidfVectorizer(**TFIDF_CONFIG)
        ),

        (
            "smote",
            SMOTE(random_state=RANDOM_STATE)
        ),

        (
            "classifier",
            LogisticRegression(max_iter=500)
        )

    ])

    # Raw text enters the pipeline.
    # Cleaning and TF-IDF are performed internally.
    # SMOTE is applied only during training.

    pipeline.fit(X_train, y_train)

    # Evaluate using raw, uncleaned test articles.

    y_pred = pipeline.predict(X_test)

    y_prob = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(y_test, y_prob)

    print("\nFINAL PIPELINE RESULTS")
    print("Dataset:", dataset_name)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-score:", f1)
    print("ROC-AUC:", roc_auc)

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Fake", "Real"],
            zero_division=0
        )
    )

    # Save complete pipeline

    model_path = os.path.join(
        MODEL_FOLDER,
        f"trusttrace_{dataset_name}.joblib"
    )

    joblib.dump(pipeline, model_path)

    print("\nSaved final pipeline:", model_path)

    return {
        "Dataset": dataset_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "ROC-AUC": roc_auc
    }


# --------------------------------
# EVALUATE TRADITIONAL ML MODELS
# --------------------------------

def evaluate_model(
    name,
    model,
    X_test_vec,
    y_test,
    dataset_name
):

    y_pred = model.predict(X_test_vec)

    print(f"\n{dataset_name} - {name}")

    print(
        "Accuracy:",
        accuracy_score(y_test, y_pred)
    )

    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Fake", "Real"],
            zero_division=0
        )
    )

    # Confusion matrix

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    plt.figure(figsize=(5, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fake", "Real"],
        yticklabels=["Fake", "Real"]
    )

    plt.title(
        f"{dataset_name} - {name} Confusion Matrix"
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULT_FOLDER,
            f"{dataset_name}_{name}_confusion.png"
        )
    )

    plt.close()

    # ROC curve

    if hasattr(model, "predict_proba"):

        y_prob = model.predict_proba(
            X_test_vec
        )[:, 1]

    else:

        y_prob = model.decision_function(
            X_test_vec
        )

    fpr, tpr, _ = roc_curve(
        y_test,
        y_prob,
        pos_label=1
    )

    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(5, 4))

    plt.plot(
        fpr,
        tpr,
        label=f"AUC = {roc_auc:.2f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.legend()

    plt.title(
        f"{dataset_name} - {name} ROC Curve"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULT_FOLDER,
            f"{dataset_name}_{name}_roc.png"
        )
    )

    plt.close()


# --------------------------------
# TRAIN FOUR ML COMPARISON MODELS
# --------------------------------

def train_comparison_models(
    X_train_clean,
    X_test_clean,
    y_train,
    y_test,
    dataset_name
):

    print(
        f"\nTraining comparison models for {dataset_name}"
    )

    vectorizer = TfidfVectorizer(**TFIDF_CONFIG)

    X_train_vec = vectorizer.fit_transform(
        X_train_clean
    )

    X_test_vec = vectorizer.transform(
        X_test_clean
    )

    # SMOTE is applied only to training data.

    smote = SMOTE(
        random_state=RANDOM_STATE
    )

    X_train_res, y_train_res = smote.fit_resample(
        X_train_vec,
        y_train
    )

    models = {

        "LogisticRegression": LogisticRegression(
            max_iter=500
        ),

        "NaiveBayes": MultinomialNB(),

        "SGD": SGDClassifier(
            loss="log_loss",
            max_iter=500,
            random_state=RANDOM_STATE
        ),

        "PassiveAggressive": PassiveAggressiveClassifier(
            max_iter=500,
            random_state=RANDOM_STATE
        )

    }

    for name, model in models.items():

        print(
            f"\nTraining {name} for {dataset_name}"
        )

        model.fit(
            X_train_res,
            y_train_res
        )

        evaluate_model(
            name,
            model,
            X_test_vec,
            y_test,
            dataset_name
        )


# --------------------------------
# MAIN TRAINING PROCESS
# --------------------------------

def main():

    datasets = load_datasets()

    if not datasets:

        print(
            "No cleaned datasets found in the data folder."
        )

        return

    final_results = []

    for dataset_name, original_df in datasets.items():

        print("\n" + "=" * 55)
        print("PROCESSING:", dataset_name)
        print("=" * 55)

        df = validate_dataset(
            original_df,
            dataset_name
        )

        print("\nDataset shape:", df.shape)

        print("\nLabel distribution:")

        print(
            df["label"].value_counts().sort_index()
        )

        # Stratified 80:20 train-test split

        train_df, test_df = train_test_split(
            df,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=df["label"]
        )

        # Raw text for the final deployment pipeline

        X_train_raw = train_df["content"].tolist()
        X_test_raw = test_df["content"].tolist()

        # Already-cleaned text for comparison experiments

        X_train_clean = train_df["clean_text"].tolist()
        X_test_clean = test_df["clean_text"].tolist()

        y_train = train_df["label"]
        y_test = test_df["label"]

        # 1. Final Logistic Regression deployment pipeline

        result = train_final_pipeline(
            X_train_raw,
            X_test_raw,
            y_train,
            y_test,
            dataset_name
        )

        final_results.append(result)

        # 2. Four traditional ML comparison algorithms

        train_comparison_models(
            X_train_clean,
            X_test_clean,
            y_train,
            y_test,
            dataset_name
        )

    # --------------------------------
    # SAVE FINAL PIPELINE RESULTS
    # --------------------------------

    results_df = pd.DataFrame(final_results)

    results_path = os.path.join(
        RESULT_FOLDER,
        "exp1_holdout.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    print("\n" + "=" * 55)
    print("FINAL PIPELINE RESULTS")
    print("=" * 55)

    print(
        results_df.to_string(index=False)
    )

    print("\nSaved results:", results_path)

    print("\nALL DATASETS TRAINED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
