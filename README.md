# Cyberbullying Detection (NLP Classification Suite)

An end-to-end NLP text classification project built for **Bootbox**, comparing classical machine learning pipelines (TF-IDF + Support Vector Machines with SMOTE and TruncatedSVD) against a fine-tuned transformer (`bert-base-uncased`) on social media text.

## Dataset
- **Source:** `cyberbullying_tweets.csv` (**47,692** rows, **2** columns: `tweet_text`, `cyberbullying_type`, **0** missing values).
- **Raw Class Distribution:**
  - `religion`: 7,998
  - `age`: 7,992
  - `gender`: 7,973
  - `ethnicity`: 7,961
  - `not_cyberbullying`: 7,945
  - `other_cyberbullying`: 7,823
- **Target Formulation:** Binary classification mapping all five cyberbullying categories to `1` and `not_cyberbullying` to `0`.

## Models & Evaluation Results

| Model Pipeline | Setup Highlights | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline SVM** | Undersampled bullying classes (1,565 each vs. 7,945 non-bullying), TF-IDF (`max_features=5000`), RBF `SVC` | `0.8469` | `0.8529` (weighted) | `0.8469` (weighted) | `0.8459` (weighted) |
| **Tuned SVM + SMOTE + SVD** | Full dataset (stratified split), TF-IDF (`1–3` n-grams, `10,000` features), SMOTE, `GridSearchCV` (`C=10, gamma='scale', kernel='rbf'`), `TruncatedSVD(300)` | `0.8378` (pre-SVD)<br>`0.8480` (post-SVD) | `0.8929` (pre-SVD) | `0.9152` (pre-SVD) | `0.9039` (pre-SVD) |
| **Fine-Tuned BERT** | `bert-base-uncased`, 3 epochs, `lr=2e-5`, batch size `8`, `max_length=128` | `0.8827` | `0.8753` (weighted) | `0.8827` (weighted) | `0.8774` (weighted) |

### Key Takeaways
- **Accuracy vs. Latency Trade-off:** Fine-tuned BERT achieved the highest overall accuracy (`0.8827`), while TF-IDF + SVM models offer lightweight inference without GPU overhead.
- **Overfitting Observation:** During BERT fine-tuning, evaluation loss increased across epochs (`0.2644` at epoch 1 $\rightarrow$ `0.3285` at epoch 2 $\rightarrow$ `0.4186` at epoch 3), indicating early-stopping or 2 epochs is worth testing for cleaner generalization.

## Project Structure
```text
├── cyber.ipynb          # Exploratory analysis, preprocessing, SVM & BERT experiments
├── app.py               # Unified Streamlit inference app with model selector
└── cyberbullying_tweets.csv

## Quick start
  pip install streamlit scikit-learn imbalanced-learn nltk transformers torch joblib pandas numpy
  streamlit run app.py


