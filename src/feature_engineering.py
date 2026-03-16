"""
feature_engineering.py
-----------------------
Handles class imbalance using SMOTE and provides feature importance utilities.
"""

import numpy as np
import pandas as pd
import logging
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sampling_strategy: float = 0.5,
    random_state: int = 42,
):
    """
    Apply SMOTE to oversample the minority (fraud) class.

    SMOTE generates synthetic samples for the minority class by interpolating
    between existing minority samples, rather than simple duplication.

    Args:
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training labels.
        sampling_strategy (float): Ratio of minority to majority after resampling.
                                   0.5 means fraud will be 50% of legit count.
        random_state (int): Random seed for reproducibility.

    Returns:
        Tuple: X_resampled, y_resampled
    """
    logger.info(f"Applying SMOTE (strategy={sampling_strategy})...")
    logger.info(
        f"Before SMOTE → Legit: {(y_train == 0).sum():,} | "
        f"Fraud: {(y_train == 1).sum():,}"
    )

    smote = SMOTE(sampling_strategy=sampling_strategy, random_state=random_state, n_jobs=-1)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    logger.info(
        f"After SMOTE  → Legit: {(y_resampled == 0).sum():,} | "
        f"Fraud: {(y_resampled == 1).sum():,}"
    )

    return X_resampled, y_resampled


def get_feature_importance(
    model: RandomForestClassifier,
    feature_names: list,
    top_n: int = 20,
) -> pd.DataFrame:
    """
    Extract and rank feature importances from a trained Random Forest model.

    Args:
        model (RandomForestClassifier): Trained model.
        feature_names (list): List of feature names.
        top_n (int): Number of top features to return.

    Returns:
        pd.DataFrame: DataFrame with feature names and importance scores (sorted).
    """
    importances = model.feature_importances_
    std = np.std(
        [tree.feature_importances_ for tree in model.estimators_], axis=0
    )

    feature_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
            "std": std,
        }
    ).sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)

    logger.info(f"Top {top_n} features by importance:")
    logger.info(f"\n{feature_df[['feature', 'importance']].to_string(index=False)}")

    return feature_df


def select_top_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    model: RandomForestClassifier,
    threshold: float = 0.005,
) -> tuple:
    """
    Filter features below an importance threshold.

    Args:
        X_train, X_test (pd.DataFrame): Feature sets.
        model (RandomForestClassifier): Trained model with feature importances.
        threshold (float): Minimum importance score to keep a feature.

    Returns:
        Tuple: (X_train_filtered, X_test_filtered, selected_features)
    """
    importances = model.feature_importances_
    selected = [
        col for col, imp in zip(X_train.columns, importances) if imp >= threshold
    ]

    logger.info(
        f"Feature selection: {len(X_train.columns)} → {len(selected)} features "
        f"(threshold={threshold})"
    )

    return X_train[selected], X_test[selected], selected
