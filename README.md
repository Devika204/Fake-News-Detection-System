# TrustTrace – Fake News Detection Using Machine Learning, Explainable AI and Blockchain

# Overview

TrustTrace is a fake news detection system integrating Machine Learning, Explainable AI (XAI), and Blockchain technology. It classifies news articles as FAKE or REAL, explains model predictions, and stores article and prediction hashes on a blockchain for tamper-evident verification.

# Key Features

Fake news classification using Machine Learning.

Text preprocessing and TF-IDF feature extraction.

LIME and SHAP for prediction explainability.

Blockchain-based article and prediction hash storage.

Smart contract access control and duplicate prevention.

Evidence verification through blockchain.

Interactive Streamlit dashboard.

# Technologies Used

Python, Pandas, NumPy, Scikit-learn, TF-IDF, LIME, SHAP, Solidity, Ganache, Web3.py and Streamlit.

# Datasets

Fake_True

WELFake

The Onion (evaluated separately using dataset-specific source-category labels).

# Machine Learning Models

Logistic Regression

Multinomial Naive Bayes

Stochastic Gradient Descent

Passive Aggressive Classifier

# Running the Project

Install dependencies using pip install -r requirements.txt.

Start Ganache.

Deploy the smart contract using python blockchain/deploy_contract.py.

Update the deployed contract address in blockchain/store_hash.py.

Launch the dashboard:

```bash
streamlit run model/dashboard.py
```

<img width="1840" height="817" alt="image" src="https://github.com/user-attachments/assets/fbe93266-dfbe-496f-932d-a250d254cff9" />
<img width="1105" height="480" alt="image" src="https://github.com/user-attachments/assets/9c0933bc-e16d-4d20-a35c-ea7045e9313b" />
<img width="1317" height="365" alt="image" src="https://github.com/user-attachments/assets/01e15c67-c9f2-4bef-9eff-456f199120a4" />
<img width="1760" height="827" alt="image" src="https://github.com/user-attachments/assets/1fd552f4-b73b-4a7a-b551-cf7ac7a0eade" />



