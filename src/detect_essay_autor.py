import re
import os
from datetime import datetime

import joblib
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

np.random.seed(42)

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab")

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

# Adjust to your work environment
HUMAN_PATH = "/home/matheus/Tcc/database/extended_essay-br.csv"
AI_PATH = "/home/matheus/Tcc/database/ai_essays.csv"

# Adicione os diferentes parâmetros para treinar utilizando diferentes algoritmos
# O modelo definido aqui também será o utilizado na execução do script analysis_results.py
# As opções são: "random_forest", "naive_bayes", "logistic", "knn", "svm"
ALGORITHM = "naive_bayes"

OUTPUT_PATH = f"/home/matheus/Tcc/output/{ALGORITHM}"


def load_data(human_path, ai_path):
    human_df = pd.read_csv(human_path)
    ai_df = pd.read_csv(ai_path)

    human_df["label"] = 0
    ai_df["label"] = 1

    combined_df = pd.concat([human_df, ai_df], ignore_index=True)
    return combined_df


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text).strip()

    tokens = word_tokenize(text, language="portuguese")
    stop_words = set(stopwords.words("portuguese"))

    valid_tokens = []
    for token in tokens:
        if token not in stop_words:
            valid_tokens.append(token)

    return " ".join(valid_tokens)


def create_pipeline(classifier_type="random_forest"):
    classifiers = {
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=20,
            random_state=42,
            class_weight="balanced",
        ),
        "naive_bayes": MultinomialNB(alpha=1.0, fit_prior=True),
        "logistic": LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42,
            class_weight="balanced",
            solver="lbfgs",
        ),
        "knn": KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            n_jobs=-1,
        ),
        "svm": SVC(
            C=1.0,
            kernel="linear",
            probability=True,
            random_state=42,
            class_weight="balanced",
        ),
    }

    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=2000,
                    min_df=5,
                    max_df=0.7,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            ("classifier", classifiers[classifier_type]),
        ]
    )


def analyze_features(pipeline):
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]

    feature_names = vectorizer.get_feature_names_out()

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_

        indices = np.argsort(importances)[::-1][:20]

        top_features = [
            (feature_names[idx], float(importances[idx])) for idx in indices
        ]

        return {"top_features": top_features}

    elif hasattr(classifier, "coef_"):
        coefficients = classifier.coef_

        if hasattr(coefficients, "toarray"):
            coefficients = coefficients.toarray()

        coefficients = np.asarray(coefficients).flatten()

        ai_indices = np.argsort(coefficients)[::-1][:20]
        human_indices = np.argsort(coefficients)[:20]

        top_ai_features = [
            (feature_names[idx], float(coefficients[idx])) for idx in ai_indices
        ]

        top_human_features = [
            (feature_names[idx], float(coefficients[idx])) for idx in human_indices
        ]

        return {
            "top_ai_features": top_ai_features,
            "top_human_features": top_human_features,
        }

    return {}


def save_results(y_pred, y_test, feature_analysis):
    results = {
        "y_pred": y_pred.tolist(),
        "y_test": y_test.tolist(),
        "feature_analysis": feature_analysis,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    joblib.dump(
        results,
        f"{OUTPUT_PATH}/all_results.pkl",
    )

    print("Results saved successfully!")
    return True


def main():
    print("Start process..")

    os.makedirs(OUTPUT_PATH, exist_ok=True)

    df = load_data(HUMAN_PATH, AI_PATH)

    texts = df["essay"].apply(preprocess_text)
    labels = df["label"]

    pipeline = create_pipeline(ALGORITHM)

    train_indices, test_indices = train_test_split(
        df.index,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    X_train = texts.iloc[train_indices]
    X_test = texts.iloc[test_indices]

    y_train = labels.iloc[train_indices]
    y_test = labels.iloc[test_indices]

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    joblib.dump(
        pipeline,
        f"{OUTPUT_PATH}/model.pkl",
    )

    feature_analysis = analyze_features(pipeline)

    save_results(y_pred, y_test, feature_analysis)

    print(f"Test accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Human", "AI"],
        )
    )


if __name__ == "__main__":
    main()
