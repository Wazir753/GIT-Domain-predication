from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path("artifacts/domain_model.joblib")
NUMERIC_COLUMNS = ["Stars Count", "Forks Count", "Open Issues Count", "Size (KB)"]


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def build_input_df(
    description: str,
    topics: str,
    primary_language: str,
    stars: int,
    forks: int,
    open_issues: int,
    size_kb: int,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Description": description,
                "Topics": topics,
                "Primary Language": primary_language,
                "Stars Count": stars,
                "Forks Count": forks,
                "Open Issues Count": open_issues,
                "Size (KB)": size_kb,
            }
        ]
    )


def main() -> None:
    st.set_page_config(page_title="GitHub Repo Domain Predictor", page_icon="🤖")
    st.title("GitHub Repo Domain Predictor")
    st.write("Predict the repository domain from metadata.")

    model = load_model()
    if model is None:
        st.error("Model not found. Run `python train.py` first.")
        st.stop()

    description = st.text_area(
        "Repository Description",
        value="An open-source deep learning framework for image classification.",
    )
    topics = st.text_input("Topics (comma-separated)", value="deep-learning, computer-vision, pytorch")
    primary_language = st.text_input("Primary Language", value="Python")

    col1, col2 = st.columns(2)
    with col1:
        stars = st.number_input("Stars Count", min_value=0, value=1000, step=10)
        forks = st.number_input("Forks Count", min_value=0, value=150, step=5)
    with col2:
        open_issues = st.number_input("Open Issues Count", min_value=0, value=10, step=1)
        size_kb = st.number_input("Size (KB)", min_value=0, value=50000, step=100)

    if st.button("Predict Domain"):
        input_df = build_input_df(
            description=description,
            topics=topics,
            primary_language=primary_language,
            stars=int(stars),
            forks=int(forks),
            open_issues=int(open_issues),
            size_kb=int(size_kb),
        )

        prediction = model.predict(input_df)[0]
        st.success(f"Predicted Domain: {prediction}")

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(input_df)[0]
            labels = model.classes_
            probs_df = pd.DataFrame({"Domain": labels, "Probability": probs}).sort_values(
                by="Probability", ascending=False
            )
            st.subheader("Top Probabilities")
            st.dataframe(probs_df.head(5), use_container_width=True)


if __name__ == "__main__":
    main()
