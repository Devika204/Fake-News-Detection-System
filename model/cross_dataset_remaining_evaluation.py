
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

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from preprocessing.preprocess import clean_texts

DATA_DIR = os.path.join(PROJECT_DIR, "data")
DATASET_DIR = os.path.join(PROJECT_DIR, "dataset")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "outputs",
    "ml_evaluation",
    "cross_dataset_remaining"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

CHUNK_SIZE = 2000
PREDICTION_BATCH_SIZE = 256


def get_target_files(target_type):

    if target_type == "Fake_True":
        return [
            os.path.join(DATA_DIR, "cleaned_Fake.csv"),
            os.path.join(DATA_DIR, "cleaned_True.csv")
        ]

    if target_type == "Onion":
        return [
            os.path.join(DATA_DIR, "cleaned_the_onion.csv"),
            os.path.join(DATA_DIR, "cleaned_not_onion.csv")
        ]

    if target_type == "WELFake":
        return [
            os.path.join(DATASET_DIR, "WELFake_Dataset.csv")
        ]

    raise ValueError("Unknown target dataset.")


def read_target_chunks(file_path, target_type):

    if target_type == "WELFake":

        reader = pd.read_csv(
            file_path,
            usecols=["title", "text", "label"],
            chunksize=CHUNK_SIZE
        )

        for chunk in reader:

            chunk["content"] = (
                chunk["title"].fillna("").astype(str)
                + " "
                + chunk["text"].fillna("").astype(str)
            )

            yield chunk[["content", "label"]]

    else:

        reader = pd.read_csv(
            file_path,
            usecols=["content", "label"],
            chunksize=CHUNK_SIZE
        )

        for chunk in reader:
            yield chunk


def evaluate_cross_dataset(
    model_path,
    target_type,
    experiment_name
):

    print("\n" + "=" * 65)
    print("EXPERIMENT:", experiment_name)
    print("=" * 65)

    model = joblib.load(model_path)

    if list(model.classes_) != [0, 1]:
        raise ValueError("Expected model classes [0, 1].")

    seen = set()

    y_true = []
    y_pred = []

    prediction_batch = []
    label_batch = []

    total_valid = 0
    total_duplicates = 0

    target_files = get_target_files(target_type)

    for file_path in target_files:

        if not os.path.exists(file_path):
            raise FileNotFoundError(file_path)

        print("\nReading:", os.path.basename(file_path))

        for chunk in read_target_chunks(
            file_path, target_type
        ):

            chunk["label"] = pd.to_numeric(
                chunk["label"],
                errors="coerce"
            )

            chunk = chunk[
                chunk["label"].isin([0, 1])
            ].copy()

            chunk["content"] = (
                chunk["content"].fillna("").astype(str)
            )

            chunk = chunk[
                chunk["content"].str.strip().ne("")
            ].copy()

            if chunk.empty:
                continue

            chunk["label"] = chunk["label"].astype(int)

            # Recalculate cleaned text from the exact
            # content supplied to the model.
            cleaned = clean_texts(
                chunk["content"].tolist()
            )

            chunk["clean_text"] = cleaned

            chunk = chunk[
                chunk["clean_text"].str.len().gt(20)
            ]

            for content, clean_text, label in chunk[
                ["content", "clean_text", "label"]
            ].itertuples(index=False, name=None):

                label = int(label)

                key = hashlib.sha256(
                    (
                        str(label) + "\0" + clean_text
                    ).encode("utf-8")
                ).digest()

                if key in seen:
                    total_duplicates += 1
                    continue

                seen.add(key)

                prediction_batch.append(content)
                label_batch.append(label)

                if len(prediction_batch) >= PREDICTION_BATCH_SIZE:

                    predictions = model.predict(
                        prediction_batch
                    )

                    y_true.extend(label_batch)
                    y_pred.extend(predictions.tolist())

                    total_valid += len(label_batch)

                    prediction_batch.clear()
                    label_batch.clear()

            del cleaned, chunk

        print("Finished:", os.path.basename(file_path))

    if prediction_batch:

        predictions = model.predict(prediction_batch)

        y_true.extend(label_batch)
        y_pred.extend(predictions.tolist())

        total_valid += len(label_batch)

    if not y_true:
        raise ValueError("No valid target records found.")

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

    print(
        confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        )
    )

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

    del model, prediction_batch, label_batch
    gc.collect()

    return results


def main():

    fake_true_model = os.path.join(
        MODEL_DIR, "trusttrace_Fake_True.joblib"
    )

    wel_model = os.path.join(
        MODEL_DIR, "trusttrace_WELFake_title_body.joblib"
    )

    onion_model = os.path.join(
        MODEL_DIR, "trusttrace_Onion.joblib"
    )

    for path in [
        fake_true_model,
        wel_model,
        onion_model
    ]:
        if not os.path.exists(path):
            raise FileNotFoundError(path)

    experiments = [
        (
            fake_true_model,
            "Onion",
            "Fake_True_to_Onion"
        ),
        (
            onion_model,
            "Fake_True",
            "Onion_to_Fake_True"
        ),
        (
            wel_model,
            "Onion",
            "WELFake_to_Onion"
        ),
        (
            onion_model,
            "WELFake",
            "Onion_to_WELFake"
        )
    ]

    results = []

    for model_path, target_type, name in experiments:

        results.append(
            evaluate_cross_dataset(
                model_path,
                target_type,
                name
            )
        )

    results_df = pd.DataFrame(results)

    output_file = os.path.join(
        OUTPUT_DIR,
        "cross_dataset_remaining_results.csv"
    )

    results_df.to_csv(output_file, index=False)

    print("\n" + "=" * 65)
    print("REMAINING CROSS-DATASET RESULTS")
    print("=" * 65)

    print(results_df.to_string(index=False))

    print("\nResults saved to:", output_file)


if __name__ == "__main__":
    main()
