import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

try:
    import tensorflow as tf
except ImportError:
    tf = None

# Paths aligned with your repository structure
CNN_MODEL_PATH = Path("saved_models/flower_cnn_model.h5")
CLASS_LABELS_PATH = Path("saved_models/class_labels.json")
YIELD_MODEL_PATH = Path("saved_models/yield_regressor.joblib")
TABULAR_DATA_PATH = Path("data/tabular/floral_extract_data.csv")


@st.cache_resource
def load_classifier_artifacts():
    if tf is None:
        raise ImportError("TensorFlow is not installed. Run: pip install -r requirements.txt")
    if not CNN_MODEL_PATH.exists() or not CLASS_LABELS_PATH.exists():
        raise FileNotFoundError(
            "Missing classifier artifacts in 'saved_models/'. "
            "Ensure 'flower_cnn_model.h5' and 'class_labels.json' exist."
        )
    model = tf.keras.models.load_model(CNN_MODEL_PATH)
    with CLASS_LABELS_PATH.open("r", encoding="utf-8") as f:
        raw_labels = json.load(f)

    # Support both {"0": "hibiscus", ...} and {"hibiscus": 0, ...} formats
    if all(str(k).isdigit() for k in raw_labels.keys()):
        idx_to_label = {int(k): v for k, v in raw_labels.items()}
    else:
        idx_to_label = {int(v): k for k, v in raw_labels.items()}

    return model, idx_to_label


@st.cache_resource
def load_regressor_model():
    if not YIELD_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing '{YIELD_MODEL_PATH}'. Run project2_regressor/regression_train.py first."
        )
    return joblib.load(YIELD_MODEL_PATH)


def lookup_medicinal_info(flower_name: str):
    """Attempt to fetch medicinal info from project1_classifier/medical_database.py."""
    try:
        from project1_classifier import medical_database

        for attr in ("MEDICINAL_DATABASE", "FLOWER_DATABASE", "DATABASE", "FLOWERS"):
            db = getattr(medical_database, attr, None)
            if isinstance(db, dict):
                for key, val in db.items():
                    if key.lower() == flower_name.lower():
                        return val

        for fn_name in ("get_medicinal_info", "get_flower_info", "lookup_flower"):
            fn = getattr(medical_database, fn_name, None)
            if callable(fn):
                return fn(flower_name)
    except Exception:
        return None
    return None


def get_regressor_features(model) -> list[str]:
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    if TABULAR_DATA_PATH.exists():
        df = pd.read_csv(TABULAR_DATA_PATH, nrows=1)
        cols = [c for c in df.columns if c.lower() not in {"yield", "extract_yield", "target"}]
        if cols:
            return cols
    n_features = getattr(model, "n_features_in_", 4)
    return [f"feature_{i + 1}" for i in range(n_features)]


def preprocess_image(image: Image.Image, target_size: tuple[int, int]) -> np.ndarray:
    img = image.convert("RGB").resize(target_size)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def render_classifier_tab() -> None:
    st.subheader("Medicinal Flower Identifier")
    st.write("Upload a flower image to classify it and view its medicinal profile.")

    uploaded_file = st.file_uploader(
        "Choose a flower image (JPG/PNG)", type=["jpg", "jpeg", "png"]
    )
    if uploaded_file is None:
        return

    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", width=300)

    if st.button("Identify Flower", type="primary"):
        try:
            model, idx_to_label = load_classifier_artifacts()
            input_shape = model.input_shape
            height = input_shape[1] or 224
            width = input_shape[2] or 224

            batch = preprocess_image(image, (width, height))
            preds = model.predict(batch, verbose=0)[0]
            pred_idx = int(np.argmax(preds))
            confidence = float(preds[pred_idx]) * 100.0
            flower_name = idx_to_label.get(pred_idx, f"Class {pred_idx}")

            st.success(f"Predicted Flower: **{flower_name.title()}** ({confidence:.2f}% confidence)")

            med_info = lookup_medicinal_info(flower_name)
            if med_info:
                st.markdown("### Medicinal Information")
                if isinstance(med_info, dict):
                    for k, v in med_info.items():
                        st.markdown(f"- **{k.replace('_', ' ').title()}:** {v}")
                else:
                    st.write(med_info)
        except Exception as exc:
            st.error(f"Classification error: {exc}")


def render_regressor_tab() -> None:
    st.subheader("Floral Extract Yield Predictor")
    st.write("Enter extraction parameters to predict yield using `yield_regressor.joblib`.")

    try:
        model = load_regressor_model()
    except Exception as exc:
        st.error(str(exc))
        return

    feature_names = get_regressor_features(model)
    inputs: dict[str, float] = {}
    cols = st.columns(2)
    for idx, feat in enumerate(feature_names):
        with cols[idx % 2]:
            inputs[feat] = st.number_input(
                label=feat.replace("_", " ").title(),
                value=1.0,
                step=0.1,
                format="%.4f",
            )

    if st.button("Predict Extract Yield", type="primary"):
        input_df = pd.DataFrame([inputs])
        pred = model.predict(input_df)
        yield_val = float(np.asarray(pred).reshape(-1)[0])
        st.success(f"Predicted Extract Yield: **{yield_val:.4f}**")


def main() -> None:
    st.set_page_config(
        page_title="Traditional Medicinal Flower Identifier",
        layout="centered",
    )
    st.title("Traditional Medicinal Flower Identifier & Yield Predictor")

    tab1, tab2 = st.tabs(["1. Flower Classifier", "2. Extract Yield Predictor"])
    with tab1:
        render_classifier_tab()
    with tab2:
        render_regressor_tab()


if __name__ == "__main__":
    main()