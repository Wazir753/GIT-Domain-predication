from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TEXT_COLUMNS = ["Description", "Topics", "Primary Language"]
NUMERIC_COLUMNS = ["Stars Count", "Forks Count", "Open Issues Count", "Size (KB)"]
TARGET_COLUMN = "Domain"


def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required_cols = TEXT_COLUMNS + NUMERIC_COLUMNS + [TARGET_COLUMN]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    for col in TEXT_COLUMNS:
        df[col] = df[col].fillna("")

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df = df.dropna(subset=[TARGET_COLUMN]).copy()
    return df


def build_pipeline() -> Pipeline:
    text_union = ColumnTransformer(
        transformers=[
            ("desc_tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2)), "Description"),
            ("topics_tfidf", TfidfVectorizer(max_features=4000, ngram_range=(1, 2)), "Topics"),
            ("lang_tfidf", TfidfVectorizer(max_features=1000), "Primary Language"),
            ("num", StandardScaler(with_mean=False), NUMERIC_COLUMNS),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("features", text_union),
            ("clf", LogisticRegression(max_iter=300, n_jobs=-1)),
        ]
    )


def train_and_evaluate(df: pd.DataFrame, model_out: Path) -> None:
    x = df[TEXT_COLUMNS + NUMERIC_COLUMNS]
    y = df[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    preds = pipeline.predict(x_test)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, zero_division=0)

    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_out)

    print(f"Saved model to: {model_out}")
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification report:\n")
    print(report)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train domain prediction model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("github_top_repositories_V2.csv"),
        help="Path to input CSV file.",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("artifacts/domain_model.joblib"),
        help="Path to save trained model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_data(args.data)
    train_and_evaluate(df, args.model_out)


if __name__ == "__main__":
    main()
