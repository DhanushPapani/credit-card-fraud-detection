"""
data_preprocessing.py
---------------------
Handles loading, validation, and preprocessing of the credit card fraud dataset.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the credit card dataset from a CSV file.

    Args:
        filepath (str): Path to the creditcard.csv file.

    Returns:
        pd.DataFrame: Loaded dataset.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If required columns are missing.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'.\n"
            "Please download creditcard.csv from:\n"
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            "and place it in the data/raw/ directory."
        )

    logger.info(f"Loading dataset from: {filepath}")
    df = pd.read_csv(filepath)

    required_columns = {"Time", "Amount", "Class"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    logger.info(f"Dataset loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")
    return df


def validate_data(df: pd.DataFrame) -> None:
    """
    Validate the dataset for nulls, duplicates, and class distribution.

    Args:
        df (pd.DataFrame): The input dataframe.
    """
    logger.info("--- Data Validation ---")

    # Check for nulls
    null_counts = df.isnull().sum()
    if null_counts.any():
        logger.warning(f"Null values detected:\n{null_counts[null_counts > 0]}")
    else:
        logger.info("✓ No null values found.")

    # Check for duplicates
    n_dups = df.duplicated().sum()
    if n_dups > 0:
        logger.warning(f"Found {n_dups:,} duplicate rows.")
    else:
        logger.info("✓ No duplicate rows found.")

    # Class distribution
    class_counts = df["Class"].value_counts()
    fraud_pct = class_counts[1] / len(df) * 100
    logger.info(
        f"Class Distribution → Legit: {class_counts[0]:,} | "
        f"Fraud: {class_counts[1]:,} ({fraud_pct:.3f}%)"
    )


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess the dataset:
    - Drop duplicates
    - Scale 'Amount' and 'Time' features
    - Drop original unscaled columns

    Args:
        df (pd.DataFrame): Raw dataframe.

    Returns:
        pd.DataFrame: Preprocessed dataframe.
    """
    logger.info("Preprocessing data...")

    # Drop duplicate rows
    original_len = len(df)
    df = df.drop_duplicates()
    logger.info(f"Dropped {original_len - len(df):,} duplicate rows.")

    # Scale 'Amount' and 'Time'
    scaler = StandardScaler()
    df["scaled_amount"] = scaler.fit_transform(df[["Amount"]])
    df["scaled_time"] = scaler.fit_transform(df[["Time"]])

    # Drop original columns
    df = df.drop(columns=["Amount", "Time"])

    logger.info("✓ Scaled 'Amount' and 'Time' features.")
    return df


def split_data(
    df: pd.DataFrame,
    target_col: str = "Class",
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Split data into training and test sets (stratified).

    Args:
        df (pd.DataFrame): Preprocessed dataframe.
        target_col (str): Name of the target column.
        test_size (float): Proportion of test set.
        random_state (int): Random seed.

    Returns:
        Tuple: X_train, X_test, y_train, y_test
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    logger.info(
        f"Train set: {X_train.shape[0]:,} samples | "
        f"Test set: {X_test.shape[0]:,} samples"
    )
    logger.info(
        f"Train fraud rate: {y_train.mean()*100:.3f}% | "
        f"Test fraud rate: {y_test.mean()*100:.3f}%"
    )

    return X_train, X_test, y_train, y_test


def save_processed_data(
    X_train, X_test, y_train, y_test, output_dir: str = "data/processed"
) -> None:
    """
    Save processed splits to CSV files.

    Args:
        X_train, X_test, y_train, y_test: Data splits.
        output_dir (str): Directory to save processed files.
    """
    os.makedirs(output_dir, exist_ok=True)

    X_train.to_csv(f"{output_dir}/X_train.csv", index=False)
    X_test.to_csv(f"{output_dir}/X_test.csv", index=False)
    y_train.to_csv(f"{output_dir}/y_train.csv", index=False)
    y_test.to_csv(f"{output_dir}/y_test.csv", index=False)

    logger.info(f"✓ Processed data saved to '{output_dir}/'")
