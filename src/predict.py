"""
predict.py
----------
Inference script: load a trained model and predict on new transaction data.
"""

import os
import sys
import logging
import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import load_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def preprocess_new_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess new (unseen) transaction data for inference.
    Applies the same transformations used during training.

    Args:
        df (pd.DataFrame): Raw transaction dataframe.

    Returns:
        pd.DataFrame: Preprocessed features ready for prediction.
    """
    df = df.copy()

    # Scale Amount and Time if present
    scaler = StandardScaler()
    if "Amount" in df.columns:
        df["scaled_amount"] = scaler.fit_transform(df[["Amount"]])
        df = df.drop(columns=["Amount"])
    if "Time" in df.columns:
        df["scaled_time"] = scaler.fit_transform(df[["Time"]])
        df = df.drop(columns=["Time"])

    # Drop target if present
    if "Class" in df.columns:
        df = df.drop(columns=["Class"])

    return df


def predict(
    input_path: str,
    model_path: str = "models/random_forest_model.pkl",
    threshold: float = 0.5,
    output_path: str = None,
) -> pd.DataFrame:
    """
    Run fraud predictions on a new CSV file.

    Args:
        input_path (str): Path to the input CSV file.
        model_path (str): Path to the trained model file.
        threshold (float): Decision threshold for fraud classification.
        output_path (str): Optional path to save predictions CSV.

    Returns:
        pd.DataFrame: Original data with added 'fraud_probability' and 'prediction' columns.
    """
    # Load data
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: '{input_path}'")

    logger.info(f"Loading input data from: {input_path}")
    df_raw = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df_raw):,} transactions.")

    # Preprocess
    df_features = preprocess_new_data(df_raw)

    # Load model
    model = load_model(model_path)

    # Predict
    y_proba = model.predict_proba(df_features)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    # Attach results to original data
    df_raw["fraud_probability"] = np.round(y_proba, 4)
    df_raw["prediction"] = y_pred
    df_raw["prediction_label"] = df_raw["prediction"].map({0: "LEGITIMATE", 1: "FRAUD"})

    # Summary
    n_fraud = y_pred.sum()
    logger.info(f"Predictions complete: {n_fraud:,} fraud detected out of {len(df_raw):,} transactions.")
    logger.info(f"Fraud rate: {n_fraud / len(df_raw) * 100:.3f}%")

    # Save if output path provided
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df_raw.to_csv(output_path, index=False)
        logger.info(f"✓ Predictions saved to '{output_path}'")

    # Show top fraud cases
    if n_fraud > 0:
        top_frauds = (
            df_raw[df_raw["prediction"] == 1]
            .sort_values("fraud_probability", ascending=False)
            .head(10)
        )
        logger.info(f"\nTop predicted fraud cases (by probability):\n{top_frauds[['fraud_probability', 'prediction_label']].to_string()}")

    return df_raw


def predict_single(
    transaction: dict,
    model_path: str = "models/random_forest_model.pkl",
    threshold: float = 0.5,
) -> dict:
    """
    Predict fraud for a single transaction dictionary.

    Args:
        transaction (dict): Transaction feature values.
        model_path (str): Path to the trained model.
        threshold (float): Decision threshold.

    Returns:
        dict: Prediction result with probability and label.
    """
    model = load_model(model_path)
    df = pd.DataFrame([transaction])
    df_features = preprocess_new_data(df)

    proba = model.predict_proba(df_features)[0, 1]
    prediction = int(proba >= threshold)

    result = {
        "fraud_probability": round(float(proba), 4),
        "prediction": prediction,
        "label": "FRAUD" if prediction == 1 else "LEGITIMATE",
        "threshold_used": threshold,
    }

    logger.info(f"Single transaction result: {result}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Credit Card Fraud Detection — Inference")
    parser.add_argument("--input", type=str, required=True, help="Path to input CSV file")
    parser.add_argument("--model", type=str, default="models/random_forest_model.pkl",
                        help="Path to trained model file")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Decision threshold (default: 0.5)")
    parser.add_argument("--output", type=str, default=None,
                        help="Optional path to save predictions CSV")

    args = parser.parse_args()

    results = predict(
        input_path=args.input,
        model_path=args.model,
        threshold=args.threshold,
        output_path=args.output,
    )
    print(f"\n✅ Done. {(results['prediction'] == 1).sum()} fraud transactions detected.")
