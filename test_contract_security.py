
from pathlib import Path
from solcx import compile_source
from web3 import Web3

from blockchain.hashing import (
    generate_article_hash,
    generate_prediction_hash
)

GANACHE_URL = "http://127.0.0.1:7545"
CONTRACT_ADDRESS = "0xF2A5221f8301e1ba5D59578361ED52Bd006CCf9A"

web3 = Web3(Web3.HTTPProvider(GANACHE_URL))
assert web3.is_connected(), "Ganache is not connected"

accounts = web3.eth.accounts
owner = accounts[0]
other_account = accounts[1]

source = Path("blockchain/contract.sol").read_text(encoding="utf-8")
compiled = compile_source(source, solc_version="0.8.0")
contract_abi = next(iter(compiled.values()))["abi"]

contract = web3.eth.contract(
    address=Web3.to_checksum_address(CONTRACT_ADDRESS),
    abi=contract_abi
)

def send_store(news_hash, prediction_hash, sender):
    tx_hash = contract.functions.storeEvidence(
        news_hash,
        prediction_hash
    ).transact({"from": sender})

    return web3.eth.wait_for_transaction_receipt(tx_hash)

def expect_revert(function):
    try:
        function()
        return False
    except Exception:
        return True

# 1. Authorized owner can store evidence
article1 = "Security test article number 101."
hash1 = generate_article_hash(article1)
prediction = generate_prediction_hash("FAKE")

send_store(hash1, prediction, owner)
print("1. Authorized storage:", contract.functions.verifyHash(hash1).call())

# 2. Duplicate evidence must be rejected
duplicate_rejected = expect_revert(
    lambda: send_store(hash1, prediction, owner)
)
print("2. Duplicate rejected:", duplicate_rejected)

# 3. Unauthorized account must not store evidence
article2 = "Security test article number 102."
hash2 = generate_article_hash(article2)

unauthorized_rejected = expect_revert(
    lambda: send_store(hash2, prediction, other_account)
)
print("3. Unauthorized write rejected:", unauthorized_rejected)

# 4. Owner authorizes another account
tx = contract.functions.authorizeRecorder(
    other_account
).transact({"from": owner})
web3.eth.wait_for_transaction_receipt(tx)

send_store(hash2, prediction, other_account)

new_recorder_success = contract.functions.verifyHash(hash2).call()
print("4. Newly authorized recorder:", new_recorder_success)

# 5. Verification and prediction retrieval
verified = contract.functions.verifyHash(hash1).call()
stored_prediction = contract.functions.getPrediction(hash1).call()

print("5. Prediction verification:", verified)
print("   Prediction matches:", stored_prediction == prediction)

# 6. Changing one digit must produce a different hash
changed_article = "Security test article number 100."
changed_hash = generate_article_hash(changed_article)

changed_detected = (
    changed_hash != hash1
    and not contract.functions.verifyHash(changed_hash).call()
)

print("6. One-digit change detected:", changed_detected)

print("\nSecurity tests completed.")
