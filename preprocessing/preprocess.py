
import os
import re

import pandas as pd
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# --------------------------------
# PROJECT PATHS
# --------------------------------

PROJECT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

INPUT_FOLDER = os.path.join(PROJECT_DIR, "dataset")
OUTPUT_FOLDER = os.path.join(PROJECT_DIR, "data")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

RANDOM_STATE = 42


# --------------------------------
# NLP INITIALIZATION
# --------------------------------

stop_words = None
lemmatizer = None


def initialize_nltk():

    global stop_words, lemmatizer

    if stop_words is not None and lemmatizer is not None:
        return

    try:
        stop_words = set(stopwords.words("english"))
    except LookupError:
        if not nltk.download("stopwords", quiet=True):
            raise RuntimeError("Could not download NLTK stopwords.")

        stop_words = set(stopwords.words("english"))

    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        if not nltk.download("wordnet", quiet=True):
            raise RuntimeError("Could not download NLTK WordNet.")

    lemmatizer = WordNetLemmatizer()


# --------------------------------
# SHARED TEXT CLEANING FUNCTION
# --------------------------------

def clean_text(text):

    initialize_nltk()

    if text is None or pd.isna(text):
        return ""

    text = str(text).lower()

    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = [
        word for word in text.split()
        if word not in stop_words
    ]

    words = [
        lemmatizer.lemmatize(word)
        for word in words
    ]

    return " ".join(words)


# --------------------------------
# CLEAN MULTIPLE TEXTS
# --------------------------------

def clean_texts(texts):
    return [clean_text(text) for text in texts]


# --------------------------------
# SOURCE-CUE REMOVAL FOR ABLATION
# --------------------------------

SOURCE_CUE_PATTERNS = [
    r"\b21st\s+century\s+wire\b",
    r"\bgetty\s+images?\b",
    r"\bfeatured\s+image\b",
    r"\breuters\b",
    r"(?<!\w)@[A-Za-z0-9_]+",
    r"https?://\S+|www\.\S+"
]


def remove_source_cues(text):

    if text is None or pd.isna(text):
        return ""

    text = str(text)

    for pattern in SOURCE_CUE_PATTERNS:
        text = re.sub(
            pattern,
            " ",
            text,
            flags=re.IGNORECASE
        )

    return re.sub(r"\s+", " ", text).strip()


def clean_texts_without_source_cues(texts):

    cleaned = [
        remove_source_cues(text)
        for text in texts
    ]

    return clean_texts(cleaned)


# --------------------------------
# FAKE / TRUE DATASET
# --------------------------------

def process_fake_true(file, df):

    required_columns = {"title", "text"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"{file}: Required columns missing: "
            f"{required_columns - set(df.columns)}"
        )

    df = df.copy()

    df["content"] = (
        df["title"].fillna("").astype(str)
        + " "
        + df["text"].fillna("").astype(str)
    )

    filename = file.lower()

    if filename == "fake.csv":
        df["label"] = 0

    elif filename == "true.csv":
        df["label"] = 1

    else:
        raise ValueError(f"Unsupported Fake/True file: {file}")

    return df[["content", "label"]].copy()


# --------------------------------
# WELFAKE DATASET
# --------------------------------

def process_welfake(df):

    required_columns = {"title", "text", "label"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "WELFake: Required columns missing: "
            f"{required_columns - set(df.columns)}"
        )

    df = df.copy()

    # Combine title and article body.
    # Missing titles or bodies are treated as empty strings.
    df["content"] = (
        df["title"].fillna("").astype(str)
        + " "
        + df["text"].fillna("").astype(str)
    )

    df["label"] = pd.to_numeric(
        df["label"],
        errors="coerce"
    )

    df = df.dropna(subset=["label"])
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)

    # 0 = FAKE, 1 = REAL
    return df[["content", "label"]].copy()


# --------------------------------
# ONION DATASET
# --------------------------------

def process_onion(file, df):

    if "title" not in df.columns:
        raise ValueError(
            f"{file}: Required title column is missing."
        )

    df = df.copy()

    df["content"] = df["title"].fillna("").astype(str)

    filename = file.lower()

    if filename == "the_onion.csv":
        df["label"] = 0

    elif filename == "not_onion.csv":
        df["label"] = 1

    else:
        raise ValueError(f"Unsupported Onion file: {file}")

    return df[["content", "label"]].copy()


# --------------------------------
# LABEL DISTRIBUTION REPORT
# --------------------------------

def print_label_distribution(title, df):

    print(f"\n{title}")

    if df.empty:
        print("No rows remaining.")
        return

    counts = (
        df["label"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
        .astype(int)
    )

    print(f"FAKE (0): {counts[0]:,}")
    print(f"REAL (1): {counts[1]:,}")
    print(f"Total:    {len(df):,}")


# --------------------------------
# DATASET PROCESSING
# --------------------------------

def process_datasets():

    if not os.path.isdir(INPUT_FOLDER):
        raise FileNotFoundError(
            f"Dataset folder not found: {INPUT_FOLDER}"
        )

    supported_files = {
        "fake.csv",
        "true.csv",
        "welfake_dataset.csv",
        "the_onion.csv",
        "not_onion.csv"
    }

    files = sorted(
        file for file in os.listdir(INPUT_FOLDER)
        if file.lower() in supported_files
    )

    if not files:
        raise FileNotFoundError(
            "No supported dataset CSV files found."
        )

    for file in files:

        print("\n" + "=" * 55)
        print(f"Processing: {file}")
        print("=" * 55)

        file_path = os.path.join(INPUT_FOLDER, file)

        # Read original dataset.
        df = pd.read_csv(file_path)

        print("Original rows:", f"{len(df):,}")

        filename = file.lower()

        # ----------------------------
        # SELECT DATASET PROCESSOR
        # ----------------------------

        if filename in ["fake.csv", "true.csv"]:

            processed_df = process_fake_true(file, df)

        elif filename == "welfake_dataset.csv":

            processed_df = process_welfake(df)

        elif filename in ["the_onion.csv", "not_onion.csv"]:

            processed_df = process_onion(file, df)

        else:
            continue

        print_label_distribution(
            "After dataset processing:",
            processed_df
        )

        # ----------------------------
        # TEXT CLEANING
        # ----------------------------

        processed_df["clean_text"] = (
            processed_df["content"].apply(clean_text)
        )

        print_label_distribution(
            "Before empty-text removal:",
            processed_df
        )

        # ----------------------------
        # REMOVE EMPTY CLEANED TEXT
        # ----------------------------

        empty_mask = (
            processed_df["clean_text"].str.strip().eq("")
        )

        empty_rows = processed_df[empty_mask]

        print_label_distribution(
            "Rows removed due to empty cleaned text:",
            empty_rows
        )

        processed_df = processed_df.loc[~empty_mask].copy()

        # ----------------------------
        # REMOVE EXACT DUPLICATES
        # ----------------------------

        before_duplicates = len(processed_df)

        duplicate_mask = processed_df.duplicated(
            keep="first"
        )

        duplicate_rows = processed_df.loc[duplicate_mask]

        print_label_distribution(
            "Duplicate rows removed:",
            duplicate_rows
        )

        processed_df = processed_df.drop_duplicates().copy()

        duplicates_removed = before_duplicates - len(processed_df)

        print("Total exact duplicates removed:", duplicates_removed)

        # ----------------------------
        # SHUFFLE
        # ----------------------------

        processed_df = processed_df.sample(
            frac=1,
            random_state=RANDOM_STATE
        ).reset_index(drop=True)

        # ----------------------------
        # FINAL REPORT
        # ----------------------------

        print_label_distribution(
            "Final dataset distribution:",
            processed_df
        )

        # ----------------------------
        # SAVE CLEANED DATASET
        # ----------------------------

        output_path = os.path.join(
            OUTPUT_FOLDER,
            f"cleaned_{file}"
        )

        processed_df.to_csv(
            output_path,
            index=False
        )

        print("\nSaved:", output_path)

        del df, processed_df

    print("\nAll supported datasets processed successfully!")


# --------------------------------
# MAIN
# --------------------------------

if __name__ == "__main__":
    process_datasets()
