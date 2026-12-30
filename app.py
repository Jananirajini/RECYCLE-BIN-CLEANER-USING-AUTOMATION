"""AI-Based Sign Language Recognition — Streamlit Application.

Trains open-source scikit-learn classifiers on 21-landmark hand sign data,
evaluates performance, supports interactive single-sign & sentence-builder
inference, and allows CSV upload or synthetic dataset generation.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

from src.features import FEATURE_COLS
from src.model import (
    SIGN_DESCRIPTIONS,
    generate_synthetic_dataset,
    predict_sample,
    train_and_evaluate,
)
from src.visualization import plot_confusion_matrix, plot_hand_skeleton, plot_probabilities

DATA_PATH = Path(__file__).parent / "data" / "sign_landmarks_sample.csv"

st.set_page_config(
    page_title="AI Sign Language Recognition",
    page_icon="🤟",
    layout="wide",
)


@st.cache_data
def load_default_data() -> pd.DataFrame:
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return generate_synthetic_dataset(samples_per_class=120)


def main() -> None:
    st.title("🤟 AI-Based Sign Language Recognition")
    st.caption("100% open-source ML pipeline using 21-landmark hand geometry, scikit-learn, and Streamlit.")

    # Sidebar configuration
    st.sidebar.header("Dataset & Training")
    uploaded_file = st.sidebar.file_uploader("Upload landmark CSV", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success(f"Loaded {len(df)} rows from upload.")
    else:
        samples_per_class = st.sidebar.slider("Synthetic samples per sign", 50, 250, 120, step=10)
        if st.sidebar.button("Regenerate Synthetic Data"):
            df = generate_synthetic_dataset(samples_per_class=samples_per_class)
            st.session_state["dataset"] = df
        df = st.session_state.get("dataset", load_default_data())

    missing_cols = [c for c in FEATURE_COLS + ["label"] if c not in df.columns]
    if missing_cols:
        st.error(f"Dataset is missing required columns: {missing_cols[:6]}...")
        st.stop()

    model_name = st.sidebar.selectbox("Classifier", ["Random Forest", "Gradient Boosting", "KNN"])
    test_size = st.sidebar.slider("Test split ratio", 0.1, 0.4, 0.2, step=0.05)

    with st.spinner(f"Training {model_name}..."):
        result = train_and_evaluate(df, model_name=model_name, test_size=test_size)

    # Top KPIs
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Test Accuracy", f"{result.accuracy * 100:.2f}%")
    col2.metric("Macro F1-Score", f"{result.macro_f1:.3f}")
    col3.metric("Sign Classes", str(len(result.labels)))
    col4.metric("Total Samples", str(len(df)))

    tab_infer, tab_eval, tab_data = st.tabs(["Interactive Recognition", "Model Evaluation", "Dataset Explorer"])

    with tab_infer:
        st.subheader("Single-Sign Inference & Sentence Builder")
        if "sentence" not in st.session_state:
            st.session_state["sentence"] = []

        left, right = st.columns([1.1, 1.0])
        with left:
            selected_label = st.selectbox("Pick a sample sign from dataset", result.labels)
            class_rows = df[df["label"] == selected_label].reset_index(drop=True)
            row_idx = st.slider("Sample index", 0, max(len(class_rows) - 1, 0), 0)
            jitter = st.slider("Add simulated landmark noise (std)", 0.0, 0.08, 0.01, step=0.005)

            sample_row = class_rows.iloc[[row_idx]].copy()
            if jitter > 0:
                rng = np.random.default_rng(int(row_idx * 100 + jitter * 1000))
                sample_row[FEATURE_COLS] = sample_row[FEATURE_COLS].to_numpy() + rng.normal(
                    0.0, jitter, size=(1, len(FEATURE_COLS))
                )

            st.pyplot(plot_hand_skeleton(sample_row.iloc[0], title=f"Input Skeleton (True: {selected_label})"))

        with right:
            pred_label, probs, classes = predict_sample(result.model, sample_row)
            st.markdown(f"### Predicted Sign: `{pred_label}`")
            st.write(SIGN_DESCRIPTIONS.get(pred_label, "Custom uploaded sign class"))
            st.pyplot(plot_probabilities(classes, probs))

            b1, b2, b3 = st.columns(3)
            if b1.button("Append to Sentence"):
                st.session_state["sentence"].append(pred_label)
            if b2.button("Add Space"):
                st.session_state["sentence"].append(" ")
            if b3.button("Clear"):
                st.session_state["sentence"] = []

            sentence_text = "".join(
                " " if tok == " " else f"{tok} " for tok in st.session_state["sentence"]
            ).strip()
            st.text_area("Translated Sequence", value=sentence_text, height=90)

    with tab_eval:
        st.subheader("Classification Metrics & Confusion Matrix")
        c_left, c_right = st.columns([1.15, 1.0])
        with c_left:
            st.pyplot(plot_confusion_matrix(result.confusion, result.labels))
        with c_right:
            st.dataframe(result.report_df.round(3), use_container_width=True)

        if result.feature_importances is not None:
            st.subheader("Top 15 Most Informative Features")
            feat_names = FEATURE_COLS + [f"tip_dist_{i}" for i in range(len(result.feature_importances) - len(FEATURE_COLS))]
            top_idx = np.argsort(result.feature_importances)[-15:][::-1]
            imp_df = pd.DataFrame({
                "Feature": [feat_names[i] for i in top_idx],
                "Importance": result.feature_importances[top_idx],
            })
            st.bar_chart(imp_df.set_index("Feature"))

    with tab_data:
        st.subheader("Landmark Dataset Preview")
        st.dataframe(df.head(50), use_container_width=True)
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download Current Dataset (CSV)", data=csv_bytes, file_name="sign_landmarks.csv", mime="text/csv")


if __name__ == "__main__":
    main()
