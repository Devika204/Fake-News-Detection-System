
import os
import sys
import gc
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

PROJECT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from preprocessing.preprocess import clean_texts

INPUT_PATH = os.path.join(
    PROJECT_DIR, "dataset", "WELFake_Dataset.csv"
)

MODEL_PATH = os.path.join(
    PROJECT_DIR, "models",
    "trusttrace_WELFake_title_body.joblib"
)

CHUNK_SIZE = 2000
RANDOM_STATE = 42
TEST_SIZE = 0.20

TFIDF_CONFIG = {
    "max_features": 8000,
    "ngram_range": (1, 2),
    "min_df": 3,
    "max_df": 0.9
}


def load_welfake():

    chunks = []

    for chunk in pd.read_csv(
        INPUT_PATH,
        usecols=["title", "text", "label"],
        chunksize=CHUNK_SIZE
    ):

        chunk["content"] = (
            chunk["title"].fillna("").astype(str)
            + " "
            + chunk["text"].fillna("").astype(str)
        )

        chunk["label"] = pd.to_numeric(
            chunk["label"], errors="coerce"
        )

        chunk = chunk.dropna(subset=["label"])
        chunk = chunk[chunk["label"].isin([0, 1])].copy()
        chunk["label"] = chunk["label"].astype(int)

        chunk = chunk[["content", "label"]]

        chunk["clean_text"] = clean_texts(
            chunk["content"].tolist()
        )

        chunk = chunk[
            (chunk["content"].str.strip() != "")
            & (chunk["clean_text"].str.len() > 20)
        ].copy()

        chunks.append(chunk)

        del chunk
        gc.collect()

    df = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()

    df = df.drop_duplicates(
        subset=["clean_text", "label"]
    ).reset_index(drop=True)

    return df


def main():

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(INPUT_PATH)

    if os.path.exists(MODEL_PATH):
        raise FileExistsError(
            f"Model already exists: {MODEL_PATH}"
        )

    print("Loading WELFake with title + body...")

    df = load_welfake()

    print("\nDataset shape:", df.shape)
    print("\nLabel distribution:")
    print(df["label"].value_counts().sort_index())

    X_train, X_test, y_train, y_test = train_test_split(
        df["content"].tolist(),
        df["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"]
    )

    del df
    gc.collect()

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

    print("\nTraining title + body pipeline...")

    pipeline.fit(X_train, y_train)

    print("\nEvaluating model...")

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    print("\nAccuracy:",
          accuracy_score(y_test, predictions))
    print("Precision:",
          precision_score(y_test, predictions, zero_division=0))
    print("Recall:",
          recall_score(y_test, predictions, zero_division=0))
    print("F1-score:",
          f1_score(y_test, predictions, zero_division=0))
    print("ROC-AUC:",
          roc_auc_score(y_test, probabilities))

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["FAKE", "REAL"],
        zero_division=0
    ))

    joblib.dump(pipeline, MODEL_PATH, compress=3)

    print("\nNew model saved:", MODEL_PATH)
    print("Original models were not modified.")


if __name__ == "__main__":
    main()
