
from pathlib import Path
from web3 import Web3

try:
    from .hashing import generate_article_hash, generate_prediction_hash
except ImportError:
    from hashing import generate_article_hash, generate_prediction_hash


# --------------------------------
# GANACHE CONNECTION
# --------------------------------

GANACHE_URL = "http://127.0.0.1:7545"

web3 = Web3(Web3.HTTPProvider(GANACHE_URL))

if not web3.is_connected():
    raise ConnectionError("Web3 is not connected to Ganache.")


# --------------------------------
# CONTRACT DETAILS
# --------------------------------

CONTRACT_ADDRESS = Web3.to_checksum_address(
    "0x9853c16214e45339bb1dcbe64Cf6Bb257acBf122"
)

CONTRACT_ABI = [
    {
        "inputs": [
            {"internalType": "bytes32", "name": "_newsHash", "type": "bytes32"},
            {"internalType": "bytes32", "name": "_prediction", "type": "bytes32"}
        ],
        "name": "storeEvidence",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function"
    },
    {
        "inputs": [
            {"internalType": "bytes32", "name": "_newsHash", "type": "bytes32"}
        ],
        "name": "verifyHash",
        "outputs": [{"internalType": "bool", "name": "", "type": "bool"}],
        "stateMutability": "view",
        "type": "function"
    },
    {
        "inputs": [
            {"internalType": "bytes32", "name": "_newsHash", "type": "bytes32"}
        ],
        "name": "getPrediction",
        "outputs": [{"internalType": "bytes32", "name": "", "type": "bytes32"}],
        "stateMutability": "view",
        "type": "function"
    },
    {
        "inputs": [],
        "name": "owner",
        "outputs": [{"internalType": "address", "name": "", "type": "address"}],
        "stateMutability": "view",
        "type": "function"
    }
]

contract = web3.eth.contract(
    address=CONTRACT_ADDRESS,
    abi=CONTRACT_ABI
)


# --------------------------------
# AUTHORIZED ACCOUNT
# --------------------------------

account = Web3.to_checksum_address(web3.eth.accounts[0])

contract_owner = contract.functions.owner().call()

if account.lower() != contract_owner.lower():
    raise PermissionError(
        "Ganache account 0 is not the contract owner. "
        "Use an authorized recorder account."
    )


# --------------------------------
# HASH FUNCTIONS
# --------------------------------

def generate_hash(text):
    """Generate SHA-256 article hash after NFC and whitespace normalization."""
    return generate_article_hash(text)


def generate_label_hash(label):
    """Generate Keccak-256 hash of FAKE or REAL."""
    return generate_prediction_hash(label)


# --------------------------------
# STORE EVIDENCE
# --------------------------------

def store_hash_on_chain(news_hash, label):
    try:
        if not isinstance(news_hash, bytes) or len(news_hash) != 32:
            raise ValueError("Article hash must contain exactly 32 bytes.")

        prediction_hash = generate_label_hash(label)

        if contract.functions.verifyHash(news_hash).call():
            raise ValueError("This article hash already exists on the blockchain.")

        tx_hash = contract.functions.storeEvidence(
            news_hash,
            prediction_hash
        ).transact({"from": account})

        receipt = web3.eth.wait_for_transaction_receipt(tx_hash)

        if receipt.status != 1:
            raise RuntimeError("Blockchain transaction failed.")

        return receipt.transactionHash.hex()

    except Exception as e:
        raise RuntimeError(f"Evidence storage failed: {e}") from e


def store_article_on_chain(article_text, label):
    """Normalize, hash and store an original article."""
    article_hash = generate_hash(article_text)
    transaction_hash = store_hash_on_chain(article_hash, label)

    return article_hash, transaction_hash


# --------------------------------
# VERIFY ARTICLE HASH
# --------------------------------

def verify_hash(news_hash):
    try:
        if not isinstance(news_hash, bytes) or len(news_hash) != 32:
            raise ValueError("Article hash must contain exactly 32 bytes.")

        return contract.functions.verifyHash(news_hash).call()

    except Exception as e:
        raise RuntimeError(f"Verification failed: {e}") from e


# --------------------------------
# GET STORED PREDICTION HASH
# --------------------------------

def get_prediction(news_hash):
    try:
        if not isinstance(news_hash, bytes) or len(news_hash) != 32:
            raise ValueError("Article hash must contain exactly 32 bytes.")

        result = contract.functions.getPrediction(news_hash).call()

        return Web3.to_hex(result)

    except Exception as e:
        raise RuntimeError(f"Prediction retrieval failed: {e}") from e
