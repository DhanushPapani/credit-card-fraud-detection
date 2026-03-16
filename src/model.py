"""
model.py
--------
Defines, trains, and tunes the Random Forest classifier for fraud detection.
"""

import os
import logging
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_model(
    n_estimators: int = 100,
    max_depth: int = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    class_weight: str = "balanced",
    random_state: int = 42,
    n_jobs: int = -1,
) -> RandomForestClassifier:
    """
    Build a Random Forest classifier with sensible defaults.

    Random Forest is well-suited for fraud detection because:
    - Handles imbalanced data well (especially with class_weight='balanced')
    - Robust to outliers (common in transaction data)
    - Provides feature importances
    - Naturally handles non-linear decision boundaries
    - Low variance due to averaging across many trees

    Args:
        n_estimators (int): Number of trees in the forest.
        max_depth (int): Maximum depth of each tree. None = unlimited.
        min_samples_split (int): Minimum samples to split an internal node.
        min_samples_leaf (int): Minimum samples at a leaf node.
        class_weight (str): Weight classes to handle imbalance.
        random_state (int): Seed for reproducibility.
        n_jobs (int): Number of parallel jobs. -1 = all cores.

    Returns:
        RandomForestClassifier: Untrained model.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    logger.info(f"Built RandomForestClassifier with {n_estimators} trees.")
    return model


def train_model(
    model: RandomForestClassifier,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> RandomForestClassifier:
    """
    Train the Random Forest model.

    Args:
        model (RandomForestClassifier): Untrained model.
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training labels.

    Returns:
        RandomForestClassifier: Trained model.
    """
    logger.info(f"Training model on {X_train.shape[0]:,} samples...")
    model.fit(X_train, y_train)
    logger.info("✓ Training complete.")
    return model


def tune_hyperparameters(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_grid: dict = None,
    cv: int = 5,
    scoring: str = "roc_auc",
    random_state: int = 42,
) -> tuple:
    """
    Tune Random Forest hyperparameters using GridSearchCV.

    Uses StratifiedKFold to maintain class ratio in each fold,
    which is critical for imbalanced datasets.

    Args:
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training labels.
        param_grid (dict): Parameter grid to search. Defaults to a standard grid.
        cv (int): Number of cross-validation folds.
        scoring (str): Metric to optimize. Default: 'roc_auc'.
        random_state (int): Seed for reproducibility.

    Returns:
        Tuple: (best_model, best_params, cv_results_df)
    """
    if param_grid is None:
        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
        }

    logger.info(f"Starting GridSearchCV with {cv}-fold CV, scoring='{scoring}'...")
    logger.info(f"Parameter grid: {param_grid}")

    base_model = RandomForestClassifier(
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )

    cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv_strategy,
        n_jobs=-1,
        verbose=1,
        return_train_score=True,
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    cv_results = pd.DataFrame(grid_search.cv_results_)

    logger.info(f"✓ Best Parameters: {best_params}")
    logger.info(f"✓ Best CV {scoring}: {grid_search.best_score_:.4f}")

    return best_model, best_params, cv_results


def optimize_threshold(
    model: RandomForestClassifier,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    metric: str = "f1",
) -> float:
    """
    Find the optimal decision threshold for classification.

    The default 0.5 threshold may not be optimal for imbalanced datasets.
    This function searches thresholds from 0.1 to 0.9 and selects the one
    that maximizes the specified metric.

    Args:
        model (RandomForestClassifier): Trained model.
        X_val (pd.DataFrame): Validation features.
        y_val (pd.Series): Validation labels.
        metric (str): Metric to optimize — 'f1', 'precision', or 'recall'.

    Returns:
        float: Optimal threshold value.
    """
    from sklearn.metrics import f1_score, precision_score, recall_score

    metric_funcs = {
        "f1": f1_score,
        "precision": precision_score,
        "recall": recall_score,
    }

    if metric not in metric_funcs:
        raise ValueError(f"metric must be one of {list(metric_funcs.keys())}")

    y_proba = model.predict_proba(X_val)[:, 1]
    thresholds = np.arange(0.1, 0.9, 0.01)
    scores = []

    for thresh in thresholds:
        y_pred = (y_proba >= thresh).astype(int)
        score = metric_funcs[metric](y_val, y_pred, zero_division=0)
        scores.append(score)

    best_idx = np.argmax(scores)
    best_threshold = thresholds[best_idx]
    best_score = scores[best_idx]

    logger.info(
        f"✓ Optimal threshold ({metric}): {best_threshold:.2f} "
        f"(score: {best_score:.4f})"
    )

    return float(best_threshold)


def save_model(model: RandomForestClassifier, path: str = "models/random_forest_model.pkl") -> None:
    """
    Save trained model to disk using joblib.

    Args:
        model (RandomForestClassifier): Trained model.
        path (str): File path to save the model.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    logger.info(f"✓ Model saved to '{path}'")


def load_model(path: str = "models/random_forest_model.pkl") -> RandomForestClassifier:
    """
    Load a trained model from disk.

    Args:
        path (str): Path to the saved model file.

    Returns:
        RandomForestClassifier: Loaded model.

    Raises:
        FileNotFoundError: If model file does not exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found at '{path}'. Train the model first.")

    model = joblib.load(path)
    logger.info(f"✓ Model loaded from '{path}'")
    return model
