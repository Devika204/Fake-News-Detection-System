
from blockchain.store_hash import (
    generate_hash,
    store_hash_on_chain,
    verify_hash,
    get_prediction,
    generate_label_hash
)

# Test article
article = "The News 2026! Blockchain verification test."

# Generate hashes
news_hash = generate_hash(article)
expected_prediction = generate_label_hash("FAKE")

print("Article hash:", news_hash.hex())

# Store evidence
tx_hash = store_hash_on_chain(news_hash, "FAKE")
print("Transaction hash:", tx_hash)

# Verify evidence
verified = verify_hash(news_hash)
print("Evidence verified:", verified)

# Retrieve prediction
stored_prediction = get_prediction(news_hash)
print("Prediction hash:", stored_prediction)

# Compare retrieved prediction
print(
    "Prediction matches:",
    stored_prediction.lower() == ("0x" + expected_prediction.hex()).lower()
)
