
from web3 import Web3

w3 = Web3(
    Web3.HTTPProvider("http://127.0.0.1:7545")
)

target = "0xf2a5221f8301e1ba5d59578361ed52bd006ccf9a"

found = False

for block_number in range(w3.eth.block_number + 1):

    block = w3.eth.get_block(
        block_number,
        full_transactions=True
    )

    for tx in block.transactions:

        if tx.to is None:

            receipt = w3.eth.get_transaction_receipt(
                tx.hash
            )

            if (
                receipt.contractAddress
                and receipt.contractAddress.lower() == target
            ):

                print("Deployment block:", block_number)
                print("Deployment transaction:", tx.hash.hex())
                print("Deployment gas used:", receipt.gasUsed)
                print("Deployment successful:", receipt.status == 1)

                found = True

if not found:
    print("Deployment transaction not found.")
