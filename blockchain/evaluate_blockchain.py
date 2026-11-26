
import sys
import csv
import time
import hashlib
import unicodedata
from pathlib import Path
from datetime import datetime

import pandas as pd
import joblib
import numpy as np

from web3 import Web3
from solcx import compile_source


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "models"
CONTRACT_FILE = PROJECT_DIR / "blockchain" / "contract.sol"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "blockchain"

GANACHE_URL = "http://127.0.0.1:7545"

CONTRACT_ADDRESS = (
    "0xF2A5221f8301e1ba5D59578361ED52Bd006CCf9A"
)

TOTAL_ARTICLES = 100
ARTICLES_PER_FILE = 20

MODEL_CONFIG = {
    "Fake_True": {
        "file": "trusttrace_Fake_True.joblib",
        "labels": {0: "FAKE", 1: "REAL"}
    },
    "Onion": {
        "file": "trusttrace_Onion.joblib",
        "labels": {0: "FAKE", 1: "REAL"}
    },
    "WELFake_Dataset": {
        "file": "trusttrace_WELFake_Dataset.joblib",
        "labels": {0: "REAL", 1: "FAKE"}
    }
}

DATA_FILES = [
    "cleaned_Fake.csv",
    "cleaned_True.csv",
    "cleaned_the_onion.csv",
    "cleaned_not_onion.csv",
    "cleaned_WELFake_Dataset.csv"
]


# ==================================================
# ARTICLE HASHING
# ==================================================

def normalize_article(text):
    text = unicodedata.normalize("NFC", str(text))
    text = " ".join(text.split())

    if not text:
        raise ValueError("Empty article")

    return text


def generate_article_hash(text):
    normalized = normalize_article(text)

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).digest()


def generate_prediction_hash(label):
    label = str(label).strip().upper()

    if label not in ("FAKE", "REAL"):
        raise ValueError("Invalid prediction label")

    return Web3.keccak(text=label)


# ==================================================
# CONNECT TO GANACHE AND CONTRACT
# ==================================================

web3 = Web3(Web3.HTTPProvider(GANACHE_URL))

if not web3.is_connected():
    raise ConnectionError("Cannot connect to Ganache.")

account = web3.eth.accounts[0]

contract_source = CONTRACT_FILE.read_text(
    encoding="utf-8"
)

compiled = compile_source(
    contract_source,
    solc_version="0.8.0"
)

contract_abi = next(iter(compiled.values()))["abi"]

contract_address = Web3.to_checksum_address(
    CONTRACT_ADDRESS
)

if web3.eth.get_code(contract_address) == b"":
    raise RuntimeError("Contract not found.")

contract = web3.eth.contract(
    address=contract_address,
    abi=contract_abi
)

owner = contract.functions.owner().call()

if owner.lower() != account.lower():
    raise PermissionError("Account is not contract owner.")

if not contract.functions.authorizedRecorders(account).call():
    raise PermissionError("Account is not an authorized recorder.")

print("Ganache connected.")
print("Contract verified:", contract_address)
print("Authorized account:", account)


# ==================================================
# LOAD EXISTING MODELS
# ==================================================

models = {}

for model_name, config in MODEL_CONFIG.items():

    model_path = MODEL_DIR / config["file"]

    if not model_path.exists():
        raise FileNotFoundError(str(model_path))

    models[model_name] = joblib.load(model_path)

print("\nThree existing models loaded successfully.")


# ==================================================
# ENSEMBLE PREDICTION
# Same probability averaging as dashboard
# ==================================================

def predict_ensemble(article):

    fake_probabilities = []
    real_probabilities = []

    for model_name, pipeline in models.items():

        probabilities = pipeline.predict_proba([article])[0]

        label_mapping = MODEL_CONFIG[model_name]["labels"]

        model_fake = 0.0
        model_real = 0.0

        for index, class_value in enumerate(pipeline.classes_):

            label = label_mapping[int(class_value)]

            if label == "FAKE":
                model_fake = float(probabilities[index])

            elif label == "REAL":
                model_real = float(probabilities[index])

        fake_probabilities.append(model_fake)
        real_probabilities.append(model_real)

    average_fake = float(np.mean(fake_probabilities))
    average_real = float(np.mean(real_probabilities))

    final_label = (
        "FAKE" if average_fake >= average_real else "REAL"
    )

    return final_label, average_fake, average_real


# ==================================================
# SELECT 100 UNIQUE, NEW ARTICLES
# 20 from each existing cleaned dataset
# ==================================================

def select_articles():

    selected = []
    seen_hashes = set()

    for filename in DATA_FILES:

        file_path = DATA_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(str(file_path))

        count = 0

        print(f"\nReading: {filename}")

        for chunk in pd.read_csv(
            file_path,
            usecols=["content"],
            chunksize=500
        ):

            for article in chunk["content"]:

                if pd.isna(article):
                    continue

                article = str(article).strip()

                if len(article) < 20:
                    continue

                news_hash = generate_article_hash(article)

                if news_hash in seen_hashes:
                    continue

                seen_hashes.add(news_hash)

                # Skip previously recorded evidence.
                if contract.functions.verifyHash(news_hash).call():
                    continue

                selected.append({
                    "article": article,
                    "source": filename,
                    "news_hash": news_hash
                })

                count += 1

                if count >= ARTICLES_PER_FILE:
                    break

            if count >= ARTICLES_PER_FILE:
                break

        print("New articles selected:", count)

    if len(selected) != TOTAL_ARTICLES:
        raise RuntimeError(
            f"Only {len(selected)} new unique articles found. "
            "No benchmark transactions were submitted."
        )

    return selected


# ==================================================
# RUN 100-ARTICLE BLOCKCHAIN BENCHMARK
# ==================================================

def run_benchmark():

    print("\nSelecting articles...")

    articles = select_articles()

    print("\nExactly 100 new articles selected.")
    print("Starting benchmark transactions...\n")

    results = []

    total_start = time.perf_counter()

    for index, item in enumerate(articles, start=1):

        article = item["article"]

        # ------------------------------------------
        # 1. Measure ensemble prediction time
        # ------------------------------------------

        prediction_start = time.perf_counter()

        label, fake_probability, real_probability = (
            predict_ensemble(article)
        )

        prediction_time = (
            time.perf_counter() - prediction_start
        )

        # ------------------------------------------
        # 2. Measure article and prediction hashing
        # ------------------------------------------

        hashing_start = time.perf_counter()

        news_hash = generate_article_hash(article)
        prediction_hash = generate_prediction_hash(label)

        hashing_time = time.perf_counter() - hashing_start

        # ------------------------------------------
        # 3. Prevent duplicate storage
        # ------------------------------------------

        if contract.functions.verifyHash(news_hash).call():
            raise RuntimeError(
                f"Article {index} was already recorded. "
                "Stopping to prevent duplicate storage."
            )

        # ------------------------------------------
        # 4. Store evidence on blockchain
        # ------------------------------------------

        transaction_start = time.perf_counter()

        tx_hash = contract.functions.storeEvidence(
            news_hash,
            prediction_hash
        ).transact({
            "from": account
        })

        receipt = web3.eth.wait_for_transaction_receipt(
            tx_hash
        )

        transaction_latency = (
            time.perf_counter() - transaction_start
        )

        if receipt.status != 1:
            raise RuntimeError(
                f"Transaction failed for article {index}"
            )

        gas_used = receipt.gasUsed

        gas_price = receipt.get(
            "effectiveGasPrice",
            web3.eth.gas_price
        )

        transaction_cost = gas_used * gas_price

        # ------------------------------------------
        # 5. Verify evidence and prediction
        # ------------------------------------------

        verification_start = time.perf_counter()

        verified = contract.functions.verifyHash(
            news_hash
        ).call()

        stored_prediction = contract.functions.getPrediction(
            news_hash
        ).call()

        verification_time = (
            time.perf_counter() - verification_start
        )

        # Compare actual 32-byte hashes.
        prediction_matches = (
            bytes(stored_prediction) == bytes(prediction_hash)
        )

        if not verified or not prediction_matches:
            raise RuntimeError(
                f"Verification failed for article {index}"
            )

        # ------------------------------------------
        # 6. Save measurements
        # ------------------------------------------

        results.append({
            "article_number": index,
            "dataset": item["source"],
            "news_hash": news_hash.hex(),
            "prediction": label,
            "fake_probability": fake_probability,
            "real_probability": real_probability,
            "prediction_time_seconds": prediction_time,
            "hashing_time_seconds": hashing_time,
            "transaction_hash": tx_hash.hex(),
            "transaction_latency_seconds": transaction_latency,
            "gas_used": gas_used,
            "gas_price_wei": gas_price,
            "transaction_cost_wei": transaction_cost,
            "transaction_cost_eth": float(
                Web3.from_wei(transaction_cost, "ether")
            ),
            "verification_time_seconds": verification_time,
            "verified": verified,
            "prediction_matches": prediction_matches
        })

        print(
            f"{index}/100 | {label} | "
            f"Gas: {gas_used} | "
            f"Verified: {verified}"
        )

    total_time = time.perf_counter() - total_start

    # ==================================================
    # SAVE RESULTS CSV
    # ==================================================

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / (
        "gas_benchmark_100_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".csv"
    )

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    # ==================================================
    # SUMMARY
    # ==================================================

    df = pd.DataFrame(results)

    print("\n" + "=" * 55)
    print("100-ARTICLE BLOCKCHAIN BENCHMARK")
    print("=" * 55)

    print("Articles stored:", len(df))

    print("All verified:", bool(df["verified"].all()))

    print(
        "All predictions match:",
        bool(df["prediction_matches"].all())
    )

    print(
        "\nAverage prediction time:",
        df["prediction_time_seconds"].mean(),
        "seconds"
    )

    print(
        "Average article and prediction hashing time:",
        df["hashing_time_seconds"].mean(),
        "seconds"
    )

    print(
        "Average transaction latency:",
        df["transaction_latency_seconds"].mean(),
        "seconds"
    )

    print(
        "Average verification time:",
        df["verification_time_seconds"].mean(),
        "seconds"
    )

    print("Average gas used:", df["gas_used"].mean())

    print("Total gas used:", df["gas_used"].sum())

    print(
        "Average transaction cost (ETH):",
        df["transaction_cost_eth"].mean()
    )

    print(
        "Total transaction cost (ETH):",
        df["transaction_cost_eth"].sum()
    )

    print("Total benchmark time:", total_time, "seconds")

    print("\nResults saved to:")
    print(output_file)


if __name__ == "__main__":
    run_benchmark()
