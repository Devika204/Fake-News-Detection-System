import os
import sys
import gc
import hashlib
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
OUTPUT_DIR = os.path.join(
    PROJECT_DIR, "outputs", "ml_evaluation", "cross_dataset"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

CHUNK_SIZE = 2000
PREDICTION_BATCH_SIZE = 256


def evaluate_cross_dataset(model_path, target_files, experiment_name):
    print("\n" + "=" * 65)
    print("EXPERIMENT:", experiment_name)
    print("=" * 65)

    model = joblib.load(model_path)

    if list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected model classes. Expected [0, 1].")

    seen = set()
    y_true = []
    y_pred = []
    prediction_batch = []
    label_batch = []

    total_valid = 0
    total_duplicates = 0

    for file_path in target_files:
        print("\nReading:", os.path.basename(file_path))

        for chunk in pd.read_csv(
            file_path,
            usecols=["content", "clean_text", "label"],
            chunksize=CHUNK_SIZE
        ):
            chunk["content"] = chunk["content"].fillna("").astype(str)
            chunk["clean_text"] = chunk["clean_text"].fillna("").astype(str)
            chunk["label"] = pd.to_numeric(
                chunk["label"], errors="coerce"
            )

            valid = (
                chunk["label"].isin([0, 1])
                & chunk["content"].str.strip().ne("")
                & chunk["clean_text"].str.len().gt(20)
            )

            rows = chunk.loc[
                valid, ["content", "clean_text", "label"]
            ]

            for content, clean_text, label in rows.itertuples(
                index=False, name=None
            ):
                label = int(label)

                # Match the original dataset duplicate rule:
                # duplicate clean_text + label pairs are excluded.
                key = hashlib.sha256(
                    (str(label) + "\0" + clean_text).encode("utf-8")
                ).digest()

                if key in seen:
                    total_duplicates += 1
                    continue

                seen.add(key)
                prediction_batch.append(content)
                label_batch.append(label)

                if len(prediction_batch) >= PREDICTION_BATCH_SIZE:
                    batch_predictions = model.predict(prediction_batch)

                    y_true.extend(label_batch)
                    y_pred.extend(batch_predictions.tolist())

                    total_valid += len(label_batch)
                    prediction_batch.clear()
                    label_batch.clear()

        print("Finished:", os.path.basename(file_path))

    if prediction_batch:
        batch_predictions = model.predict(prediction_batch)

        y_true.extend(label_batch)
        y_pred.extend(batch_predictions.tolist())

        total_valid += len(label_batch)

    if not y_true:
        raise ValueError("No valid target records were available.")

    results = {
        "experiment": experiment_name,
        "model": "LogisticRegression",
        "valid_articles": total_valid,
        "duplicates_removed": total_duplicates,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_true, y_pred, zero_division=0
        )
    }

    print("\nRESULTS")
    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nConfusion matrix (rows=actual, columns=predicted):")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["FAKE", "REAL"],
            zero_division=0
        )
    )

    del model
    gc.collect()

    return results


def main():
    fake_file = os.path.join(DATA_DIR, "cleaned_Fake.csv")
    true_file = os.path.join(DATA_DIR, "cleaned_True.csv")
    wel_file = os.path.join(DATA_DIR, "cleaned_WELFake_Dataset.csv")

    fake_true_model = os.path.join(
        MODEL_DIR, "trusttrace_Fake_True.joblib"
    )
    wel_model = os.path.join(
        MODEL_DIR, "trusttrace_WELFake_Dataset.joblib"
    )

    results = []

    # Experiment 1: Train on Fake_True, test on WELFake.
    results.append(
        evaluate_cross_dataset(
            fake_true_model,
            [wel_file],
            "Fake_True_to_WELFake"
        )
    )

    # Experiment 2: Train on WELFake, test on Fake_True.
    results.append(
        evaluate_cross_dataset(
            wel_model,
            [fake_file, true_file],
            "WELFake_to_Fake_True"
        )
    )

    results_df = pd.DataFrame(results)

    output_file = os.path.join(
        OUTPUT_DIR, "cross_dataset_results.csv"
    )

    results_df.to_csv(output_file, index=False)

    print("\n" + "=" * 65)
    print("FINAL CROSS-DATASET RESULTS")
    print("=" * 65)
    print(results_df.to_string(index=False))
    print("\nResults saved to:", output_file)


if __name__ == "__main__":
    main()
