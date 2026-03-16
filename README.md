# 💳 Credit Card Fraud Detection using Random Forest

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3%2B-orange?style=flat-square&logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)

A production-ready machine learning project for detecting fraudulent credit card transactions using **Random Forest** classifier with advanced techniques like SMOTE oversampling, hyperparameter tuning, and comprehensive model evaluation.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Pipeline](#model-pipeline)
- [Results](#results)
- [Key Features](#key-features)
- [Contributing](#contributing)
- [License](#license)

---

## 🔍 Overview

Credit card fraud is a major problem costing billions of dollars annually. This project builds a robust fraud detection system using:

- **Random Forest Classifier** as the primary model
- **SMOTE** (Synthetic Minority Oversampling Technique) to handle class imbalance
- **Hyperparameter Tuning** via GridSearchCV
- **Threshold Optimization** for best precision-recall tradeoff
- **Comprehensive Evaluation** including ROC-AUC, Confusion Matrix, and Classification Report

---

## 📊 Dataset

This project uses the [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

- **284,807** transactions over two days in September 2013
- **492 frauds** (~0.172% — highly imbalanced)
- Features `V1`–`V28`: PCA-transformed (anonymized)
- `Time`: Seconds elapsed since first transaction
- `Amount`: Transaction amount
- `Class`: Target — `1` = Fraud, `0` = Legitimate

> 📥 Download `creditcard.csv` from Kaggle and place it in the `data/raw/` directory.

---

## 🗂️ Project Structure

```
credit-card-fraud-detection/
├── data/
│   ├── raw/                    # Raw dataset (creditcard.csv)
│   └── processed/              # Processed datasets
├── notebooks/
│   └── exploratory_analysis.ipynb  # EDA notebook
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py   # Data loading & preprocessing
│   ├── feature_engineering.py  # Feature creation & selection
│   ├── model.py                # Random Forest model
│   ├── evaluate.py             # Evaluation metrics & plots
│   └── predict.py              # Inference on new data
├── models/
│   └── random_forest_model.pkl # Saved trained model
├── reports/
│   └── figures/                # Generated plots
├── tests/
│   └── test_pipeline.py        # Unit tests
├── train.py                    # Main training script
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/credit-card-fraud-detection.git
cd credit-card-fraud-detection

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download dataset from Kaggle
# Place creditcard.csv in data/raw/
```

---

## 🚀 Usage

### Train the Model

```bash
python train.py
```

### Run Predictions on New Data

```bash
python src/predict.py --input data/new_transactions.csv
```

### Run Tests

```bash
pytest tests/
```

### Jupyter Notebook (EDA)

```bash
jupyter notebook notebooks/exploratory_analysis.ipynb
```

---

## 🔄 Model Pipeline

```
Raw Data
   ↓
Data Loading & Validation
   ↓
Exploratory Data Analysis
   ↓
Feature Engineering (scaling Amount & Time)
   ↓
Train/Test Split (stratified)
   ↓
SMOTE Oversampling (on train set only)
   ↓
Random Forest Training
   ↓
Hyperparameter Tuning (GridSearchCV)
   ↓
Threshold Optimization
   ↓
Model Evaluation (ROC-AUC, F1, Precision, Recall)
   ↓
Model Persistence (.pkl)
```

---

## 📈 Results

| Metric             | Score  |
|--------------------|--------|
| ROC-AUC            | ~0.98  |
| Precision (Fraud)  | ~0.93  |
| Recall (Fraud)     | ~0.85  |
| F1-Score (Fraud)   | ~0.89  |
| Accuracy           | ~0.999 |

> ⚠️ Note: Accuracy is misleading for imbalanced datasets. Focus on **ROC-AUC** and **F1-Score**.

---

## ✨ Key Features

- ✅ End-to-end ML pipeline
- ✅ Handles severe class imbalance with SMOTE
- ✅ Hyperparameter tuning with cross-validation
- ✅ Threshold optimization for business use cases
- ✅ Feature importance visualization
- ✅ Full model persistence and reloading
- ✅ Unit tests for pipeline components
- ✅ Clean, modular, production-ready code

---

## 🤝 Contributing

Contributions are welcome! Please open an issue or submit a pull request.

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
