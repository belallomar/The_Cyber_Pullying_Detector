import os
import re

import joblib
import nltk
import streamlit as st
import torch
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from transformers import BertForSequenceClassification, BertTokenizer

st.set_page_config(
    page_title="Cyberbullying Detection Suite",
    page_icon="🛡️",
    layout="centered",
)


@st.cache_resource
def ensure_nltk_resources() -> set[str]:
    for resource in ("stopwords", "wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)
    return set(stopwords.words("english"))


STOP_WORDS = ensure_nltk_resources()
LEMMATIZER = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """Lowercase text, strip URLs/mentions/hashtags, and keep alphabetic characters."""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[@#]\w+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_text(text: str) -> str:
    """Remove English stopwords and lemmatize alphabetic tokens."""
    cleaned = clean_text(text)
    tokens = [
        LEMMATIZER.lemmatize(word)
        for word in cleaned.split()
        if word not in STOP_WORDS
    ]
    return " ".join(tokens)


@st.cache_resource
def load_baseline_svm():
    model_path = "svm_model.pkl"
    vec_path = "tfidf_vectorizer.pkl"
    if not (os.path.exists(model_path) and os.path.exists(vec_path)):
        return None, None
    return joblib.load(model_path), joblib.load(vec_path)


@st.cache_resource
def load_tuned_svm():
    model_path = "svm_cyberbullying_model.joblib"
    vec_path = "tfidf_vectorizer.joblib"
    svd_path = "svd_transformer.joblib"
    if not (
        os.path.exists(model_path)
        and os.path.exists(vec_path)
        and os.path.exists(svd_path)
    ):
        return None, None, None
    return joblib.load(model_path), joblib.load(vec_path), joblib.load(svd_path)


@st.cache_resource
def load_bert_model(model_dir: str = "bert_finetuned_model"):
    if not os.path.isdir(model_dir):
        return None, None, None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(model_dir)
    model = BertForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    return model, tokenizer, device


def predict_message(text: str, model_choice: str) -> tuple[int, str]:
    if model_choice == "Baseline SVM (TF-IDF)":
        model, vectorizer = load_baseline_svm()
        if model is None:
            raise FileNotFoundError("Missing `svm_model.pkl` or `tfidf_vectorizer.pkl`.")
        processed = preprocess_text(text)
        features = vectorizer.transform([processed])
        pred = int(model.predict(features)[0])
        return pred, processed

    if model_choice == "Tuned SVM + SMOTE + SVD":
        model, vectorizer, svd = load_tuned_svm()
        if model is None:
            raise FileNotFoundError(
                "Missing `svm_cyberbullying_model.joblib`, `tfidf_vectorizer.joblib`, or `svd_transformer.joblib`."
            )
        processed = preprocess_text(text)
        features = vectorizer.transform([processed])
        reduced = svd.transform(features)
        pred = int(model.predict(reduced)[0])
        return pred, processed

    if model_choice == "Fine-Tuned BERT (`bert-base-uncased`)":
        model, tokenizer, device = load_bert_model()
        if model is None:
            raise FileNotFoundError("Missing `bert_finetuned_model/` directory.")
        cleaned = clean_text(text)
        encoded = tokenizer(
            cleaned,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=128,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            logits = model(**encoded).logits
            pred = int(torch.argmax(logits, dim=1).item())
        return pred, cleaned

    raise ValueError(f"Unsupported model selection: {model_choice}")


st.title("🛡️ Cyberbullying Detection")
st.caption("Multi-model NLP classifier comparing classical TF-IDF + SVM pipelines and fine-tuned BERT.")

with st.sidebar:
    st.header("Model Selection")
    model_choice = st.selectbox(
        "Choose a trained model",
        [
            "Fine-Tuned BERT (`bert-base-uncased`)",
            "Tuned SVM + SMOTE + SVD",
            "Baseline SVM (TF-IDF)",
        ],
    )
    show_preprocessed = st.checkbox("Show preprocessed text", value=False)

user_input = st.text_area(
    "Enter a message to analyze",
    height=130,
    placeholder="Type or paste a social media post or comment...",
)

if st.button("Detect", type="primary"):
    if not user_input.strip():
        st.warning("Please enter a valid message before running detection.")
    else:
        try:
            prediction, processed_text = predict_message(user_input, model_choice)
            if prediction == 1:
                st.error("Cyberbullying content detected (Class 1).")
            else:
                st.success("No cyberbullying content detected (Class 0).")

            if show_preprocessed:
                st.markdown("**Preprocessed Input:**")
                st.code(processed_text or "(empty after cleaning)", language="text")
        except FileNotFoundError as exc:
            st.error(f"Model artifact not found: {exc}")
