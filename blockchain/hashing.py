
import hashlib
import unicodedata

from web3 import Web3


def normalize_article(text):
    """
    Apply Unicode NFC normalization and whitespace normalization.
    Preserve punctuation, digits and letter case.
    """
    if not isinstance(text, str):
        raise TypeError("Article must be a string.")

    normalized = unicodedata.normalize("NFC", text)
    normalized = " ".join(normalized.split())

    if not normalized:
        raise ValueError("Article cannot be empty.")

    return normalized


def generate_article_hash(text):
    """
    SHA-256 hash of the normalized original article.
    Returns exactly 32 bytes for Solidity bytes32.
    """
    normalized = normalize_article(text)
    return hashlib.sha256(
        normalized.encode("utf-8")
    ).digest()


def generate_prediction_hash(label):
    """
    Keccak-256 hash of the FAKE or REAL prediction label.
    Returns exactly 32 bytes.
    """
    label = str(label).strip().upper()

    if label not in ("FAKE", "REAL"):
        raise ValueError("Prediction must be FAKE or REAL.")

    return Web3.keccak(text=label)
