# TED Talk Views Prediction 🎤

A regression pipeline predicting TED Talk view counts from metadata, transcripts, and audience engagement signals — combining classical feature engineering, NLP, and sentence embeddings with gradient-boosted tree models. Built as a Holberton School project.

*This project can be run either locally via Jupyter Notebook or on Google Colab.*

### 🏫 Academic Context
* **Program:** Holberton School — Machine Learning
### 🎯 The Problem
Predicting how many views a TED Talk will receive is a noisy, high-variance regression problem: view counts range from thousands to tens of millions. This project frames it as a log-transformed regression task and explores how far structured metadata, text signals, and transcript embeddings can go in explaining that variance.

### 🛠️ Tech Stack
* **Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **NLP:** NLTK (tokenization, lemmatization, stopword removal, VADER sentiment), Sentence-Transformers (`all-MiniLM-L6-v2`)
* **Modeling:** CatBoost, LightGBM, Scikit-learn (RidgeCV, TruncatedSVD, KFold, StandardScaler)
* **Methodology:** Feature Engineering, Leakage-Safe Target Encoding, 10-Fold Cross-Validation (averaged across 3 seeds), Model Blending

### 🧠 Approach
1. **Feature engineering** — 51 features spanning temporal signals, speaker history, all 14 TED audience rating categories (with polarity scoring), title/text signals, and VADER sentiment on transcripts.
2. **Transcript embeddings** — encoded title + description + transcript with a Sentence-Transformer (MiniLM), then reduced to 50 dimensions via TruncatedSVD.
3. **Leakage-safe target encoding** — tag and related-talk influence scores computed strictly per cross-validation fold, never on the full dataset.
4. **Model training & blending** — CatBoost, CatBoost(MAE), LightGBM, and Ridge trained with 10-Fold CV across 3 random seeds to reduce variance. Final predictions use an equal-weight blend of the tree models.
5. **A deliberate trade-off** — a Ridge stacker scored slightly better offline (0.142 OOF MSLE) than the simple equal-weight blend (0.147), but was rejected in favor of the more robust blend after recognizing the stacker was fitting to validation noise rather than generalizing.

### 📊 Dataset
Includes `train.csv`, `test.csv`, and `transcripts.csv` (TED Talk metadata, audience ratings, and full transcripts) in the `data/` folder.

### 📁 Project Structure
```
Ted_Talks_Prediction/
├── README.md
├── requirements.txt
├── ted_talk_prediction.ipynb
└── data/
    ├── train.csv
    ├── test.csv
    └── transcripts.csv
```

### ⚙️ How to Run Locally
This project can be run either locally via Jupyter Notebook or on Google Colab — just open `ted_talk_prediction.ipynb` in either environment.
1. Clone the repository (or upload `ted_talk_prediction.ipynb` to Colab).
2. Install dependencies: `pip install -r requirements.txt`
3. Run the notebook against the files in `data/`.
