"""
train.py
--------
Main training script for Credit Card Fraud Detection using Random Forest.

Usage:
    python train.py                         # Default training
    python train.py --tune                  # With hyperparameter tuning
    python train.py --data path/to/data.csv # Custom data path
    python train.py --tune --cv 3           # Tune with 3-fold CV (faster)

Author: Your Name
"""

import os
import sys
import time
import argparse
import logging
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("reports/training.log", mode="w"),
    ],
)
logger = logging.getLogger(__name__)

from src.data_preprocessing import (
    load_data,
    validate_data,
    preprocess_data,
    split_data,
    save_processed_data,
)
from src.feature_engineering import apply_smote, get_feature_importance
from src.model import (
    build_model,
    train_model,
    tune_hyperparameters,
    optimize_threshold,
    save_model,
)
from src.evaluate import (
    evaluate_model,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_precision_recall_curve,
    plot_feature_importance,
    plot_fraud_distribution,
    generate_report,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Credit Card Fraud Detection Model (Random Forest)"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/raw/creditcard.csv",
        help="Path to the dataset CSV (default: data/raw/creditcard.csv)",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run hyperparameter tuning with GridSearchCV (slower but better results)",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=5,
        help="Number of cross-validation folds for tuning (default: 5)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of test set (default: 0.2)",
    )
    parser.add_argument(
        "--smote-ratio",
        type=float,
        default=0.5,
        help="SMOTE sampling strategy — fraud:legit ratio (default: 0.5)",
    )
    parser.add_argument(
        "--threshold-metric",
        type=str,
        default="f1",
        choices=["f1", "precision", "recall"],
        help="Metric to optimize decision threshold for (default: f1)",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/random_forest_model.pkl",
        help="Path to save the trained model (default: models/random_forest_model.pkl)",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating plots (useful for CI/CD)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    start_time = time.time()

    os.makedirs("reports", exist_ok=True)
    os.makedirs("reports/figures", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    logger.info("=" * 60)
    logger.info("  CREDIT CARD FRAUD DETECTION — TRAINING PIPELINE")
    logger.info("=" * 60)
    logger.info(f"Configuration:")
    logger.info(f"  Data path:        {args.data}")
    logger.info(f"  Hyperparameter tuning: {args.tune}")
    logger.info(f"  Test size:        {args.test_size}")
    logger.info(f"  SMOTE ratio:      {args.smote_ratio}")
    logger.info(f"  Threshold metric: {args.threshold_metric}")
    logger.info(f"  Model output:     {args.model_path}")
    logger.info("=" * 60)

    # ── STEP 1: Load & Validate Data ──────────────────────────────
    logger.info("\n[STEP 1/7] Loading and validating data...")
    df = load_data(args.data)
    validate_data(df)

    # ── STEP 2: EDA Plots ─────────────────────────────────────────
    if not args.no_plots:
        logger.info("\n[STEP 2/7] Generating exploratory analysis plots...")
        plot_fraud_distribution(df)
    else:
        logger.info("\n[STEP 2/7] Skipping plots (--no-plots flag set).")

    # ── STEP 3: Preprocess ────────────────────────────────────────
    logger.info("\n[STEP 3/7] Preprocessing data...")
    df_processed = preprocess_data(df)
    X_train, X_test, y_train, y_test = split_data(
        df_processed, test_size=args.test_size
    )
    save_processed_data(X_train, X_test, y_train, y_test)

    # ── STEP 4: Handle Class Imbalance ────────────────────────────
    logger.info("\n[STEP 4/7] Applying SMOTE to training data...")
    X_train_balanced, y_train_balanced = apply_smote(
        X_train, y_train, sampling_strategy=args.smote_ratio
    )

    # ── STEP 5: Train / Tune Model ────────────────────────────────
    best_params = None

    if args.tune:
        logger.info("\n[STEP 5/7] Hyperparameter tuning (this may take a while)...")
        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
        }
        model, best_params, cv_results = tune_hyperparameters(
            X_train_balanced,
            y_train_balanced,
            param_grid=param_grid,
            cv=args.cv,
        )
        cv_results.to_csv("reports/cv_results.csv", index=False)
        logger.info("✓ CV results saved to 'reports/cv_results.csv'")
    else:
        logger.info("\n[STEP 5/7] Training Random Forest with default parameters...")
        model = build_model(
            n_estimators=200,
            max_depth=None,
            class_weight="balanced",
        )
        model = train_model(model, X_train_balanced, y_train_balanced)

    # ── STEP 6: Optimize Decision Threshold ───────────────────────
    logger.info("\n[STEP 6/7] Optimizing decision threshold...")
    best_threshold = optimize_threshold(model, X_test, y_test, metric=args.threshold_metric)

    # ── STEP 7: Evaluate & Visualize ──────────────────────────────
    logger.info("\n[STEP 7/7] Evaluating model on test set...")
    metrics = evaluate_model(model, X_test, y_test, threshold=best_threshold)

    if not args.no_plots:
        plot_confusion_matrix(y_test, metrics["y_pred"])
        plot_roc_curve(y_test, metrics["y_proba"])
        plot_precision_recall_curve(y_test, metrics["y_proba"])

        feature_df = get_feature_importance(model, X_train.columns.tolist())
        plot_feature_importance(feature_df)

    # ── Save Model ────────────────────────────────────────────────
    save_model(model, path=args.model_path)
    generate_report(metrics, best_params)

    elapsed = time.time() - start_time
    logger.info(f"\n{'=' * 60}")
    logger.info(f"✅ Training complete in {elapsed:.1f} seconds.")
    logger.info(f"   ROC-AUC: {metrics['roc_auc']:.4f}")
    logger.info(f"   F1 Score (Fraud): {metrics['f1_score']:.4f}")
    logger.info(f"   Model saved to: {args.model_path}")
    logger.info(f"{'=' * 60}")


if __name__ == "__main__":
    main()
