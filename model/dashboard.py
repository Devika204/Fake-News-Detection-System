
import os
import sys
import hashlib
import warnings

import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt

from lime.lime_text import LimeTextExplainer

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    shap = None
    SHAP_AVAILABLE = False


# ==================================================
# PROJECT PATHS
# ==================================================

PROJECT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

MODEL_DIR = os.path.join(PROJECT_DIR, "models")

from blockchain import store_hash


# ==================================================
# MODEL CONFIGURATION
# ==================================================

MODEL_CONFIG = {
    "Fake_True": {
        "file": "trusttrace_Fake_True.joblib",
        "labels": {
            0: "FAKE",
            1: "REAL"
        }
    },

    "Onion": {
        "file": "trusttrace_Onion.joblib",
        "labels": {
            0: "FAKE",
            1: "REAL"
        }
    },

    "WELFake_Dataset": {
        "file": "trusttrace_WELFake_title_body.joblib",
        "labels": {
            0: "FAKE",
            1: "REAL"
        }
    }
}

FINAL_CLASSES = ["FAKE", "REAL"]

CLASS_INDEX = {
    "FAKE": 0,
    "REAL": 1
}


# ==================================================
# STREAMLIT CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="TrustTrace - Fake News Detection",
    layout="wide"
)

st.title("TrustTrace: Fake News Detection")

st.markdown(
    "Ensemble Machine Learning + Blockchain + Explainable AI"
)

st.markdown("---")


# ==================================================
# LOAD TRAINED MODELS
# ==================================================

@st.cache_resource
def load_models():

    loaded_models = {}

    for model_name, config in MODEL_CONFIG.items():

        model_path = os.path.join(
            MODEL_DIR,
            config["file"]
        )

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        loaded_models[model_name] = joblib.load(
            model_path
        )

    return loaded_models


try:

    pipelines = load_models()

except Exception as e:

    st.error(f"Model loading error: {e}")
    st.stop()


# ==================================================
# INDIVIDUAL MODEL PROBABILITIES
# ==================================================

def get_model_probabilities(text, model_name):

    pipeline = pipelines[model_name]

    config = MODEL_CONFIG[model_name]

    # Raw text is passed directly.
    # Preprocessing is already part of the saved pipeline.

    probabilities = pipeline.predict_proba([text])[0]

    classes = list(pipeline.classes_)

    result = {
        "FAKE": 0.0,
        "REAL": 0.0
    }

    for class_value, probability in zip(
        classes,
        probabilities
    ):

        class_value = int(class_value)

        if class_value not in config["labels"]:
            raise ValueError(
                f"Unexpected class {class_value} "
                f"in {model_name}"
            )

        label = config["labels"][class_value]

        result[label] = float(probability)

    if not np.isclose(
        sum(result.values()),
        1.0,
        atol=1e-5
    ):
        raise ValueError(
            f"Invalid probabilities from {model_name}: {result}"
        )

    return result


# ==================================================
# ENSEMBLE PROBABILITY FUNCTION
# Used by LIME and SHAP
# ==================================================

def ensemble_predict_proba(texts):

    ensemble_results = []

    for text in texts:

        model_probabilities = []

        for model_name in MODEL_CONFIG:

            probabilities = get_model_probabilities(
                text,
                model_name
            )

            model_probabilities.append([
                probabilities["FAKE"],
                probabilities["REAL"]
            ])

        average_probabilities = np.mean(
            model_probabilities,
            axis=0
        )

        ensemble_results.append(
            average_probabilities
        )

    return np.asarray(
        ensemble_results,
        dtype=float
    )


# ==================================================
# FINAL PREDICTION - SOFT VOTING
# Each model runs once for the initial prediction.
# ==================================================

def predict_news(text):

    individual_results = {}

    all_probabilities = []

    for model_name in MODEL_CONFIG:

        probabilities = get_model_probabilities(
            text,
            model_name
        )

        fake_probability = probabilities["FAKE"]
        real_probability = probabilities["REAL"]

        individual_prediction = (
            "FAKE"
            if fake_probability >= real_probability
            else "REAL"
        )

        individual_results[model_name] = {
            "prediction": individual_prediction,
            "fake_probability": fake_probability,
            "real_probability": real_probability
        }

        all_probabilities.append([
            fake_probability,
            real_probability
        ])

    # Equal-weight soft voting

    average_probabilities = np.mean(
        all_probabilities,
        axis=0
    )

    fake_probability = float(
        average_probabilities[0]
    )

    real_probability = float(
        average_probabilities[1]
    )

    final_label = (
        "FAKE"
        if fake_probability >= real_probability
        else "REAL"
    )

    confidence = (
        fake_probability
        if final_label == "FAKE"
        else real_probability
    )

    return {
        "label": final_label,
        "confidence": confidence,
        "fake_probability": fake_probability,
        "real_probability": real_probability,
        "individual_results": individual_results
    }


# ==================================================
# LIME EXPLANATION
# ==================================================

def explain_lime(text, predicted_label):

    explainer = LimeTextExplainer(
        class_names=FINAL_CLASSES,
        random_state=42
    )

    predicted_index = CLASS_INDEX[predicted_label]

    explanation = explainer.explain_instance(
        text_instance=text,
        classifier_fn=ensemble_predict_proba,
        labels=(predicted_index,),
        num_features=10,
        num_samples=500
    )

    return explanation


# ==================================================
# SHAP EXPLANATION
# ==================================================

def explain_shap(text, predicted_label, max_evals=200):

    if not SHAP_AVAILABLE:
        raise RuntimeError(
            "SHAP is unavailable in this environment."
        )

    target_index = CLASS_INDEX[predicted_label]

    # Return the probability of the selected class.

    def target_probability(texts):

        probabilities = ensemble_predict_proba(texts)

        return probabilities[:, target_index]

    # Regex-based tokenizer.
    # This avoids the previous custom split() tokenizer issue.

    masker = shap.maskers.Text(
        r"\W+",
        mask_token="..."
    )

    explainer = shap.Explainer(
        target_probability,
        masker
    )

    with warnings.catch_warnings():

        warnings.simplefilter("ignore")

        shap_values = explainer(
            [text],
            max_evals=max_evals
        )

    # Extract SHAP tokens.

    raw_tokens = shap_values.data

    if isinstance(raw_tokens, np.ndarray):

        if raw_tokens.ndim > 1:
            tokens = raw_tokens[0]
        else:
            tokens = raw_tokens

    elif isinstance(raw_tokens, (list, tuple)):

        tokens = raw_tokens[0]

    else:

        raise RuntimeError(
            "Unexpected SHAP token format: "
            f"{type(raw_tokens)}"
        )

    # Extract SHAP values.

    raw_values = np.asarray(
        shap_values.values,
        dtype=float
    )

    if raw_values.ndim > 1:
        values = raw_values[0]
    else:
        values = raw_values

    values = values.reshape(-1)

    tokens = [
        str(token).strip()
        for token in tokens
    ]

    if len(tokens) != len(values):

        raise RuntimeError(
            "SHAP token/value mismatch: "
            f"{len(tokens)} tokens and "
            f"{len(values)} values."
        )

    features = []

    for token, value in zip(tokens, values):

        if token and any(
            character.isalnum()
            for character in token
        ):

            features.append(
                (token, float(value))
            )

    features.sort(
        key=lambda item: abs(item[1]),
        reverse=True
    )

    return features[:10]


# ==================================================
# CLEAR PREVIOUS ANALYSIS
# ==================================================

def clear_analysis():

    st.session_state.pop(
        "analysis_results",
        None
    )


# ==================================================
# NEWS INPUT
# ==================================================

st.text_area(
    "Enter News Text:",
    height=180,
    placeholder="Paste the news article here...",
    key="news_input",
    on_change=clear_analysis
)

analyze_clicked = st.button(
    "Analyze News",
    type="primary"
)


# ==================================================
# ANALYZE NEWS
# ==================================================

if analyze_clicked:

    user_input = st.session_state.get(
        "news_input",
        ""
    )

    if not user_input.strip():

        st.warning("Please enter news text.")

        clear_analysis()

    else:

        try:

            with st.spinner(
                "Analyzing news using all three models..."
            ):

                raw_text = user_input.strip()

                result = predict_news(raw_text)

                news_hash = hashlib.sha256(
                    raw_text.encode("utf-8")
                ).hexdigest()

                st.session_state["analysis_results"] = {
                    "raw_text": raw_text,
                    "result": result,
                    "news_hash": news_hash
                }

        except Exception as e:

            st.error(
                f"Prediction error: {e}"
            )

            clear_analysis()


# ==================================================
# DISPLAY RESULTS
# ==================================================

analysis = st.session_state.get(
    "analysis_results"
)

if analysis:

    raw_text = analysis["raw_text"]

    result = analysis["result"]

    label = result["label"]

    news_hash = analysis["news_hash"]

    st.markdown("---")

    st.header("Final Ensemble Prediction")

    st.metric(
        "News Classification",
        label
    )

    st.metric(
        "Average Probability for Selected Class",
        f"{result['confidence'] * 100:.2f}%"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.write(
            f"FAKE: {result['fake_probability'] * 100:.2f}%"
        )

        st.progress(
            result["fake_probability"]
        )

    with col2:

        st.write(
            f"REAL: {result['real_probability'] * 100:.2f}%"
        )

        st.progress(
            result["real_probability"]
        )

    st.caption(
        "Final classification uses equal-weight soft voting. "
        "The probabilities are averages of the three model outputs."
    )


    # ==================================================
    # INDIVIDUAL MODEL RESULTS
    # ==================================================

    with st.expander(
        "View individual model contributions"
    ):

        for model_name, model_result in (
            result["individual_results"].items()
        ):

            st.subheader(model_name)

            st.write(
                f"Individual prediction: "
                f"{model_result['prediction']}"
            )

            st.write(
                f"FAKE probability: "
                f"{model_result['fake_probability'] * 100:.2f}%"
            )

            st.write(
                f"REAL probability: "
                f"{model_result['real_probability'] * 100:.2f}%"
            )


    # ==================================================
    # LIME
    # ==================================================

    st.markdown("---")

    st.header("LIME Explanation")

    st.write(
        "LIME explains the ensemble's selected-class probability "
        "by examining changes to the input text."
    )

    if st.button("Generate LIME Explanation"):

        try:

            with st.spinner(
                "Generating LIME explanation..."
            ):

                lime_explanation = explain_lime(
                    raw_text,
                    label
                )

                st.components.v1.html(
                    lime_explanation.as_html(),
                    height=450,
                    scrolling=True
                )

        except Exception as e:

            st.error(
                f"LIME explanation error: {e}"
            )


    # ==================================================
    # SHAP
    # ==================================================

    st.markdown("---")

    st.header("SHAP Explanation")

    st.write(
        "SHAP identifies words that increase or decrease "
        "the ensemble's selected-class probability."
    )

    if not SHAP_AVAILABLE:

        st.warning(
            "SHAP is unavailable. Other dashboard features "
            "can still be used."
        )

    elif st.button("Generate SHAP Explanation"):

        try:

            with st.spinner(
                "Generating SHAP explanation..."
            ):

                shap_features = explain_shap(
                    raw_text,
                    label
                )

                positive_features = [
                    feature
                    for feature in shap_features
                    if feature[1] > 0
                ]

                negative_features = [
                    feature
                    for feature in shap_features
                    if feature[1] < 0
                ]

                col1, col2 = st.columns(2)

                with col1:

                    st.subheader(
                        "Words supporting the final prediction"
                    )

                    if positive_features:

                        for word, value in positive_features:

                            st.write(
                                f"**{word}**: +{value:.5f}"
                            )

                    else:

                        st.write(
                            "No positive contributions found."
                        )

                with col2:

                    st.subheader(
                        "Words opposing the final prediction"
                    )

                    if negative_features:

                        for word, value in negative_features:

                            st.write(
                                f"**{word}**: {value:.5f}"
                            )

                    else:

                        st.write(
                            "No negative contributions found."
                        )

                if shap_features:

                    words = [
                        feature[0]
                        for feature in shap_features
                    ]

                    scores = [
                        feature[1]
                        for feature in shap_features
                    ]

                    fig, ax = plt.subplots(
                        figsize=(8, 4)
                    )

                    ax.barh(
                        words,
                        scores,
                        color=[
                            "green" if value > 0 else "red"
                            for value in scores
                        ]
                    )

                    ax.axvline(
                        0,
                        color="black",
                        linewidth=0.8
                    )

                    ax.set_xlabel(
                        f"Contribution to {label} probability"
                    )

                    ax.set_title(
                        "Ensemble SHAP Explanation"
                    )

                    ax.invert_yaxis()

                    plt.tight_layout()

                    st.pyplot(fig)

                    plt.close(fig)

        except Exception as e:

            st.error(
                f"SHAP explanation error: {e}"
            )


    # ==================================================
    # BLOCKCHAIN
    # ==================================================

    st.markdown("---")

    st.header("Blockchain Verification")

    st.write("News Hash:")

    st.code(
        news_hash,
        language="text"
    )

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "Store Final Prediction on Blockchain"
        ):

            try:

                with st.spinner(
                    "Submitting blockchain transaction..."
                ):

                    transaction_result = (
                        store_hash.store_hash_on_chain(
                            news_hash,
                            label
                        )
                    )

                st.success(
                    "Blockchain storage function executed."
                )

                st.write(
                    "Transaction result:",
                    transaction_result
                )

            except Exception as e:

                st.error(
                    f"Blockchain storage error: {e}"
                )

    with col2:

        if st.button(
            "Verify Blockchain Record"
        ):

            try:

                with st.spinner(
                    "Verifying blockchain record..."
                ):

                    verification_result = (
                        store_hash.verify_hash(
                            news_hash
                        )
                    )

                if verification_result:

                    stored_prediction = (
                        store_hash.get_prediction(
                            news_hash
                        )
                    )

                    st.success(
                        "Blockchain record verified."
                    )

                    st.write(
                        "Stored prediction:",
                        stored_prediction
                    )

                else:

                    st.warning(
                        "No matching blockchain record was found."
                    )

            except Exception as e:

                st.error(
                    f"Blockchain verification error: {e}"
                )
