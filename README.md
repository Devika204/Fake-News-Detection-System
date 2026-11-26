# Fake-News-Detection-System

Overview

TrustTrace is a fake news detection system that combines Machine Learning, Explainable Artificial Intelligence (XAI), and Blockchain technology.

The system uses multiple machine learning models to classify news articles as FAKE or REAL. Explainability techniques help interpret model predictions, while blockchain technology provides tamper-evident storage and verification of article hashes and their associated predictions.

The project also evaluates classification performance, source-related feature dependence, blockchain security, and transaction efficiency.

Key Features

Fake News Detection: Machine learning-based classification of news articles.

Multiple Datasets: Model development and evaluation using Fake_True, WELFake, and The Onion datasets.

Explainable AI: LIME and SHAP for interpreting model predictions.

Blockchain Evidence Storage: Stores article hashes and prediction hashes on a smart contract.

Evidence Verification: Verifies whether an article's hash has previously been stored.

Smart Contract Access Control: Owner-based authorization and recorder management.

Duplicate Prevention: Prevents repeated storage of the same article hash.

Performance Evaluation: Classification metrics, repeated cross-validation, ablation experiments, and blockchain benchmarking.

Technologies Used

Python

Pandas and NumPy

Scikit-learn

TF-IDF

Logistic Regression

Machine Learning and Natural Language Processing

LIME

SHAP

Solidity

Ethereum-compatible Ganache blockchain

Web3.py

Streamlit

Datasets

The project uses three datasets:

Dataset

Description

Fake_True

Fake and real news articles

WELFake

Fake and real news articles

The Onion

Satirical and non-Onion source-category articles

The Onion dataset is treated separately because its labels represent dataset-specific source categories, not independently verified fake and real news.

The models are evaluated using their respective dataset labels and evaluation protocols.

<img width="1840" height="817" alt="image" src="https://github.com/user-attachments/assets/fbe93266-dfbe-496f-932d-a250d254cff9" />
<img width="1105" height="480" alt="image" src="https://github.com/user-attachments/assets/9c0933bc-e16d-4d20-a35c-ea7045e9313b" />
<img width="1317" height="365" alt="image" src="https://github.com/user-attachments/assets/01e15c67-c9f2-4bef-9eff-456f199120a4" />
<img width="1760" height="827" alt="image" src="https://github.com/user-attachments/assets/1fd552f4-b73b-4a7a-b551-cf7ac7a0eade" />



