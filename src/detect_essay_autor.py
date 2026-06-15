import pandas as pd
import numpy as np
import joblib
import re
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
from datetime import datetime
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab")
    nltk.download("stopwords")

# Adjust to your work environment
HUMAN_PATH = "/home/matheus/Tcc/database/extended_essay-br.csv"
AI_PATH = "/home/matheus/Tcc/database/ai_essays.csv"
OUTPUT_PATH = "/home/matheus/Tcc/output"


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


def create_pipeline():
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
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=15,
                    min_samples_split=20,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def analyze_features(pipeline):
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]

    feature_names = vectorizer.get_feature_names_out()
    importances = classifier.feature_importances_

    indices = np.argsort(importances)[::-1][:20]
    top_features = [(feature_names[idx], importances[idx]) for idx in indices]

    return top_features


def save_results(y_pred, y_test, top_features, output_path):
    results = {
        "y_pred": y_pred.tolist(),
        "y_test": y_test.tolist(),
        "top_features": top_features,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    joblib.dump(results, f"{output_path}/all_results.json")

    print("Results saved successfully!")
    return True


def main():
    print("Start process..")
    df = load_data(HUMAN_PATH, AI_PATH)

    texts = df["essay"].apply(preprocess_text)
    labels = df["label"]

    pipeline = create_pipeline()

    # Divide os dados mantendo os índices originais
    train_indices, test_indices = train_test_split(
        df.index, test_size=0.2, random_state=42, stratify=labels
    )

    X_train, X_test = texts.iloc[train_indices], texts.iloc[test_indices]
    y_train, y_test = labels.iloc[train_indices], labels.iloc[test_indices]

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    joblib.dump(pipeline, f"{OUTPUT_PATH}/model.pkl")

    top_features = analyze_features(pipeline)

    save_results(y_pred, y_test, top_features, OUTPUT_PATH)

    print(f"Test accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Human", "AI"]))


if __name__ == "__main__":
    main()
