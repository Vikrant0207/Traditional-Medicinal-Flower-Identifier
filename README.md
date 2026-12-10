# Traditional Medicinal Flower Identifier & Extract Yield Predictor

An end-to-end Applied Machine Learning web application built with **TensorFlow/Keras**, **Scikit-Learn / XGBoost**, and **Streamlit**. The repository combines two complementary pipelines for herbal and botanical informatics:

1. **Medicinal Flower Classifier (`project1_classifier`):** A Convolutional Neural Network (CNN) that classifies medicinal flower images (`hibiscus` and `marigold`) and retrieves traditional medicinal properties from a structured botanical database.
2. **Floral Extract Yield Predictor (`project2_regressor`):** A tabular regression pipeline that estimates floral extract yield percentage (`yield_pct`) based on key extraction process parameters.

---

## Repository Structure

```text
Traditional-Medicinal-Flower-Identifier/
├── assets/
│   └── accuracy_loss_curve.png       # CNN training & validation accuracy/loss plot
├── data/
│   ├── flower_images/
│   │   ├── train/
│   │   │   ├── hibiscus/
│   │   │   └── marigold/
│   │   └── validation/
│   │       ├── hibiscus/
│   │       └── marigold/
│   └── tabular/
│       └── floral_extract_data.csv   # Tabular dataset for extract yield modeling
├── project1_classifier/
│   ├── __init__.py
│   ├── medical_database.py           # Medicinal profiles & therapeutic properties
│   ├── model_train.py                # CNN training, evaluation & artifact export
│   ├── predict_flower.py             # Single-image inference helper
│   └── preprocessing.py              # Image validation, splitting & augmentation
├── project2_regressor/
│   ├── __init__.py
│   ├── eda_analysis.ipynb            # Exploratory data analysis notebook
│   ├── generate_data.py              # Synthetic tabular dataset generator
│   ├── predict_yield.py              # Tabular inference helper
│   └── regression_train.py           # Regression model training & evaluation
├── saved_models/
│   ├── class_labels.json             # Class index-to-label mapping
│   ├── flower_cnn_model.h5           # Trained Keras CNN classifier
│   └── yield_regressor.joblib        # Serialized regression model
├── app.py                            # Two-tab Streamlit web interface
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Pipelines Overview

### 1. Medicinal Flower Classifier (`project1_classifier`)
* **Architecture:** Sequential CNN (`Conv2D` + `MaxPooling2D` blocks, `Dense(128)`, `Dropout(0.5)`, `Softmax` output) trained on $150 \times 150$ RGB images with real-time data augmentation (`rotation`, `width/height shift`, `shear`, `zoom`, `horizontal flip`).
* **Outputs:** Saves `saved_models/flower_cnn_model.h5`, `saved_models/class_labels.json`, and `assets/accuracy_loss_curve.png`.
* **Knowledge Lookup:** Pairs the predicted flower species with medicinal metadata defined in `project1_classifier/medical_database.py`.

### 2. Floral Extract Yield Predictor (`project2_regressor`)
* **Features:**
  * `extraction_temp_c` (°C)
  * `solvent_concentration_pct` (%)
  * `steeping_time_mins` (minutes)
  * `raw_flower_mass_g` (grams)
* **Target:** `yield_pct` (predicted floral extract yield percentage).
* **Model:** Random Forest Regressor (with optional XGBoost support via `--model xgb`) serialized to `saved_models/yield_regressor.joblib`.

---

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Vikrant0207/Traditional-Medicinal-Flower-Identifier.git
   cd Traditional-Medicinal-Flower-Identifier
   ```

2. **Install dependencies:**
   ```bash
   python -m pip install -r requirements.txt
   ```

---

## Usage

### Train the Flower Classifier (Optional — Pre-trained artifacts included)
Place class images inside `data/flower_images/train/<class>/` and `data/flower_images/validation/<class>/` (or split a raw dataset using `preprocessing.py`), then run:
```bash
python project1_classifier/preprocessing.py --raw-dir path/to/raw_flowers
python project1_classifier/model_train.py --epochs 15 --batch-size 32
```

### Generate Data & Train the Yield Regressor (Optional — Pre-trained artifacts included)
```bash
python project2_regressor/generate_data.py
python project2_regressor/regression_train.py
```

### Launch the Streamlit Web App
```bash
python -m streamlit run app.py
```
* **Tab 1 (`1. Flower Classifier`):** Upload a `.jpg`, `.jpeg`, or `.png` flower photo to identify the species, inspect prediction confidence, and view its medicinal profile.
* **Tab 2 (`2. Extract Yield Predictor`):** Input extraction temperature, solvent concentration, steeping time, and raw flower mass to predict expected extract yield.

---

## License

This project is licensed under the terms of the `LICENSE` file in this repository.

---

# 👨‍💻 Authors

- [@Vikrant0207](https://github.com/Vikrant0207)
- [@Bhumi-24](https://github.com/Bhumi-24)
- [@MerinaSonowal](https://github.com/MerinaSonowal)
- [@prabhakarhijam](https://github.com/prabhakarhijam)
