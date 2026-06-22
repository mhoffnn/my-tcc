import os
import re

import joblib
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.metrics import confusion_matrix

from detect_essay_autor import AI_PATH, HUMAN_PATH, OUTPUT_PATH

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab")

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")


def load_data(human_path, ai_path):
    human_df = pd.read_csv(human_path)
    ai_df = pd.read_csv(ai_path)

    human_df["label"] = 0  # Humano
    ai_df["label"] = 1  # IA

    return pd.concat([human_df, ai_df], ignore_index=True)


def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"[^\w\s]", "", text).strip()

    tokens = word_tokenize(text, language="portuguese")
    stop_words = set(stopwords.words("portuguese"))

    valid_tokens = []
    for token in tokens:
        if token not in stop_words:
            valid_tokens.append(token)

    return " ".join(valid_tokens)


def load_results(output_path):
    return joblib.load(f"{output_path}/all_results.pkl")


def calculate_feature_frequencies(df, top_features):

    if isinstance(top_features, dict):
        top_features = top_features.get("top_ai_features", [])

    top_10_words = [feature[0] for feature in top_features[:10]]

    human_texts = df[df["label"] == 0]["essay"].astype(str)
    ai_texts = df[df["label"] == 1]["essay"].astype(str)

    results = []

    for word in top_10_words:
        human_count = human_texts.str.contains(
            rf"\b{re.escape(word)}\b",
            case=False,
            regex=True,
            na=False,
        ).sum()

        ai_count = ai_texts.str.contains(
            rf"\b{re.escape(word)}\b",
            case=False,
            regex=True,
            na=False,
        ).sum()

        human_pct = (human_count / len(human_texts)) * 100
        ai_pct = (ai_count / len(ai_texts)) * 100

        results.append(
            {
                "palavra": word,
                "freq_humano_%": round(human_pct, 2),
                "freq_ia_%": round(ai_pct, 2),
                "diferenca_%": round(ai_pct - human_pct, 2),
            }
        )

    return pd.DataFrame(results)


def save_top_features_csv(top_features, output_path):
    if isinstance(top_features, dict):
        ai_features = top_features.get("top_ai_features", [])[:10]

        importances = [f[1] for f in ai_features]

        total_importance = sum(importances)

        importance_percent = [
            (imp / total_importance) * 100 if total_importance != 0 else 0
            for imp in importances
        ]

        df_features = pd.DataFrame(
            {
                "palavra": [f[0] for f in ai_features],
                "importancia_absoluta": [round(imp, 4) for imp in importances],
                "importancia_porcentagem": [
                    round(pct, 2) for pct in importance_percent
                ],
            }
        )

    else:
        importances = [f[1] for f in top_features[:10]]

        total_importance = sum(importances)

        importance_percent = [(imp / total_importance) * 100 for imp in importances]

        df_features = pd.DataFrame(
            {
                "palavra": [f[0] for f in top_features[:10]],
                "importancia_absoluta": [round(imp, 4) for imp in importances],
                "importancia_porcentagem": [
                    round(pct, 2) for pct in importance_percent
                ],
            }
        )

    df_features = df_features.sort_values(
        "importancia_porcentagem",
        ascending=False,
    )

    df_features.to_csv(f"{output_path}/top_10_features.csv", index=False)

    return df_features


def save_confusion_matrix_csv(y_test, y_pred, output_path):
    cm = confusion_matrix(y_test, y_pred)

    cm_df = pd.DataFrame(
        cm,
        columns=["Predito_Humano", "Predito_IA"],
        index=["Real_Humano", "Real_IA"],
    )

    tn, fp, fn, tp = cm.ravel()

    accuracy = (tp + tn) / (tp + tn + fp + fn)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    f1 = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    metrics_df = pd.DataFrame(
        {
            "metrica": [
                "Acurácia",
                "Precisão",
                "Recall",
                "F1-Score",
            ],
            "valor": [
                round(accuracy, 4),
                round(precision, 4),
                round(recall, 4),
                round(f1, 4),
            ],
        }
    )

    cm_df.to_csv(f"{output_path}/confusion_matrix.csv")

    metrics_df.to_csv(
        f"{output_path}/classification_metrics.csv",
        index=False,
    )

    return cm_df, metrics_df


def save_misclassified_texts(df, y_test, y_pred, output_path):
    df_eval = df.iloc[: len(y_test)].copy()

    df_eval["real"] = y_test.values
    df_eval["predito"] = y_pred

    errors = df_eval[df_eval["real"] != df_eval["predito"]].copy()

    errors["real"] = errors["real"].map({0: "Human", 1: "AI"})
    errors["predito"] = errors["predito"].map({0: "Human", 1: "AI"})

    if "essay" in errors.columns:
        output = errors[["essay", "real", "predito"]]
    else:
        output = errors.copy()

    output.to_csv(f"{output_path}/misclassified_texts.csv", index=False)

    print(f"Misclassified texts saved: {len(output)} errors")

    return output


def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    df = load_data(HUMAN_PATH, AI_PATH)

    results = load_results(OUTPUT_PATH)

    y_pred = results["y_pred"]
    y_test = results["y_test"]
    feature_analysis = results["feature_analysis"]

    save_misclassified_texts(
        df=df, y_test=pd.Series(y_test), y_pred=y_pred, output_path=OUTPUT_PATH
    )

    if not feature_analysis:
        print("\nO algoritmo utilizado não fornece importância de atributos.")

        cm_df, metrics_df = save_confusion_matrix_csv(
            y_test,
            y_pred,
            OUTPUT_PATH,
        )

        print("\n   Matriz de confusão:")
        print(cm_df)

        print("\n   Métricas:")
        print(metrics_df)

        return

    df_features = save_top_features_csv(
        feature_analysis,
        OUTPUT_PATH,
    )

    print("\n   Top 10 features com importância relativa:")
    print(df_features.to_string(index=False))

    df_freq = calculate_feature_frequencies(
        df,
        feature_analysis,
    )

    df_freq.to_csv(
        f"{OUTPUT_PATH}/feature_frequencies.csv",
        index=False,
    )

    print("\n   Frequência de ocorrência:")
    print(df_freq.to_string(index=False))

    cm_df, metrics_df = save_confusion_matrix_csv(
        y_test,
        y_pred,
        OUTPUT_PATH,
    )

    print("\n   Matriz de confusão:")
    print(cm_df)

    print("\n   Métricas:")
    print(metrics_df)


if __name__ == "__main__":
    main()
