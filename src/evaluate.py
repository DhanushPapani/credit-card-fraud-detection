"""
evaluate.py
-----------
Evaluation metrics, visualizations, and reporting for the fraud detection model.
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    f1_score,
)
from sklearn.ensemble import RandomForestClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Style configuration
plt.style.use("seaborn-v0_8-darkgrid")
FIGURE_DIR = "reports/figures"
os.makedirs(FIGURE_DIR, exist_ok=True)


def evaluate_model(
    model: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> dict:
    """
    Full evaluation of the trained model.

    Args:
        model (RandomForestClassifier): Trained model.
        X_test (pd.DataFrame): Test features.
        y_test (pd.Series): True labels.
        threshold (float): Classification threshold.

    Returns:
        dict: Dictionary containing all evaluation metrics.
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    roc_auc = roc_auc_score(y_test, y_proba)
    avg_precision = average_precision_score(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"])

    metrics = {
        "roc_auc": roc_auc,
        "avg_precision": avg_precision,
        "f1_score": f1,
        "threshold": threshold,
        "y_proba": y_proba,
        "y_pred": y_pred,
    }

    logger.info("\n" + "=" * 60)
    logger.info("MODEL EVALUATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"ROC-AUC Score:          {roc_auc:.4f}")
    logger.info(f"Average Precision:      {avg_precision:.4f}")
    logger.info(f"F1 Score (Fraud):       {f1:.4f}")
    logger.info(f"Decision Threshold:     {threshold:.2f}")
    logger.info("\nClassification Report:")
    logger.info(f"\n{report}")
    logger.info("=" * 60)

    return metrics


def plot_confusion_matrix(
    y_test: pd.Series,
    y_pred: np.ndarray,
    save: bool = True,
    filename: str = "confusion_matrix.png",
) -> None:
    """
    Plot a styled confusion matrix.

    Args:
        y_test (pd.Series): True labels.
        y_pred (np.ndarray): Predicted labels.
        save (bool): Whether to save the figure.
        filename (str): Output filename.
    """
    cm = confusion_matrix(y_test, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis] * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Confusion Matrix — Credit Card Fraud Detection", fontsize=14, fontweight="bold")

    # Raw counts
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Legit", "Predicted Fraud"],
        yticklabels=["Actual Legit", "Actual Fraud"],
        ax=axes[0],
        linewidths=0.5,
    )
    axes[0].set_title("Raw Counts")

    # Percentage
    sns.heatmap(
        cm_pct,
        annot=True,
        fmt=".1f",
        cmap="Oranges",
        xticklabels=["Predicted Legit", "Predicted Fraud"],
        yticklabels=["Actual Legit", "Actual Fraud"],
        ax=axes[1],
        linewidths=0.5,
    )
    axes[1].set_title("Row-Normalized (%)")

    plt.tight_layout()
    if save:
        path = os.path.join(FIGURE_DIR, filename)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"✓ Confusion matrix saved to '{path}'")
    plt.show()
    plt.close()


def plot_roc_curve(
    y_test: pd.Series,
    y_proba: np.ndarray,
    save: bool = True,
    filename: str = "roc_curve.png",
) -> None:
    """
    Plot the ROC (Receiver Operating Characteristic) curve.

    Args:
        y_test (pd.Series): True labels.
        y_proba (np.ndarray): Predicted probabilities for fraud class.
        save (bool): Whether to save the figure.
        filename (str): Output filename.
    """
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="#e74c3c", lw=2, label=f"Random Forest (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random Classifier")
    plt.fill_between(fpr, tpr, alpha=0.1, color="#e74c3c")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curve — Fraud Detection", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save:
        path = os.path.join(FIGURE_DIR, filename)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"✓ ROC curve saved to '{path}'")
    plt.show()
    plt.close()


def plot_precision_recall_curve(
    y_test: pd.Series,
    y_proba: np.ndarray,
    save: bool = True,
    filename: str = "precision_recall_curve.png",
) -> None:
    """
    Plot the Precision-Recall curve — more informative than ROC for imbalanced data.

    Args:
        y_test (pd.Series): True labels.
        y_proba (np.ndarray): Predicted probabilities for fraud class.
        save (bool): Whether to save the figure.
        filename (str): Output filename.
    """
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
    avg_precision = average_precision_score(y_test, y_proba)
    baseline = y_test.mean()

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color="#2ecc71", lw=2,
             label=f"Random Forest (AP = {avg_precision:.4f})")
    plt.axhline(y=baseline, color="gray", lw=1, linestyle="--",
                label=f"Baseline (fraud rate = {baseline:.4f})")
    plt.fill_between(recall, precision, alpha=0.1, color="#2ecc71")
    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title("Precision-Recall Curve — Fraud Detection", fontsize=14, fontweight="bold")
    plt.legend(loc="upper right", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.ylim([0.0, 1.05])
    plt.xlim([0.0, 1.0])
    plt.tight_layout()

    if save:
        path = os.path.join(FIGURE_DIR, filename)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"✓ Precision-Recall curve saved to '{path}'")
    plt.show()
    plt.close()


def plot_feature_importance(
    feature_importance_df: pd.DataFrame,
    top_n: int = 15,
    save: bool = True,
    filename: str = "feature_importance.png",
) -> None:
    """
    Plot a horizontal bar chart of feature importances.

    Args:
        feature_importance_df (pd.DataFrame): DataFrame with 'feature', 'importance', 'std' columns.
        top_n (int): Number of top features to display.
        save (bool): Whether to save the figure.
        filename (str): Output filename.
    """
    df = feature_importance_df.head(top_n).sort_values("importance")
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(df)))

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(df["feature"], df["importance"], color=colors, edgecolor="white", height=0.7)
    ax.errorbar(df["importance"], df["feature"], xerr=df["std"],
                fmt="none", color="black", capsize=3, linewidth=1)

    ax.set_xlabel("Mean Decrease in Impurity", fontsize=12)
    ax.set_title(f"Top {top_n} Feature Importances — Random Forest", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.3)

    # Add value labels
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{width:.4f}", va="center", ha="left", fontsize=9)

    plt.tight_layout()
    if save:
        path = os.path.join(FIGURE_DIR, filename)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"✓ Feature importance plot saved to '{path}'")
    plt.show()
    plt.close()


def plot_fraud_distribution(df: pd.DataFrame, save: bool = True, filename: str = "fraud_distribution.png") -> None:
    """
    Visualize class distribution, transaction amounts, and time patterns.

    Args:
        df (pd.DataFrame): Raw or processed dataframe.
        save (bool): Whether to save the figure.
        filename (str): Output filename.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Credit Card Fraud — Exploratory Analysis", fontsize=14, fontweight="bold")

    # 1. Class distribution
    class_counts = df["Class"].value_counts()
    axes[0].bar(
        ["Legitimate", "Fraud"],
        class_counts.values,
        color=["#3498db", "#e74c3c"],
        edgecolor="white",
    )
    axes[0].set_title("Class Distribution")
    axes[0].set_ylabel("Count")
    for i, v in enumerate(class_counts.values):
        axes[0].text(i, v + 500, f"{v:,}\n({v/len(df)*100:.2f}%)", ha="center", fontsize=10)

    # 2. Transaction amounts by class (log scale)
    if "Amount" in df.columns:
        fraud = df[df["Class"] == 1]["Amount"]
        legit = df[df["Class"] == 0]["Amount"]
        axes[1].hist(legit, bins=50, alpha=0.6, color="#3498db", label="Legitimate", log=True)
        axes[1].hist(fraud, bins=50, alpha=0.7, color="#e74c3c", label="Fraud", log=True)
        axes[1].set_title("Transaction Amount Distribution")
        axes[1].set_xlabel("Amount ($)")
        axes[1].set_ylabel("Count (log scale)")
        axes[1].legend()

    # 3. Fraud over time
    if "Time" in df.columns:
        df_copy = df.copy()
        df_copy["hour"] = (df_copy["Time"] // 3600) % 24
        fraud_by_hour = df_copy[df_copy["Class"] == 1].groupby("hour").size()
        axes[2].bar(fraud_by_hour.index, fraud_by_hour.values, color="#e74c3c", alpha=0.8)
        axes[2].set_title("Fraud Transactions by Hour")
        axes[2].set_xlabel("Hour of Day")
        axes[2].set_ylabel("Fraud Count")

    plt.tight_layout()
    if save:
        path = os.path.join(FIGURE_DIR, filename)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"✓ Distribution plot saved to '{path}'")
    plt.show()
    plt.close()


def generate_report(metrics: dict, best_params: dict = None) -> str:
    """
    Generate a text summary report.

    Args:
        metrics (dict): Evaluation metrics dictionary.
        best_params (dict): Best hyperparameters from tuning.

    Returns:
        str: Formatted report string.
    """
    report = [
        "=" * 60,
        "  CREDIT CARD FRAUD DETECTION — MODEL REPORT",
        "=" * 60,
        f"  Model:              Random Forest Classifier",
        f"  ROC-AUC Score:      {metrics['roc_auc']:.4f}",
        f"  Average Precision:  {metrics['avg_precision']:.4f}",
        f"  F1 Score (Fraud):   {metrics['f1_score']:.4f}",
        f"  Decision Threshold: {metrics['threshold']:.2f}",
    ]

    if best_params:
        report += [
            "",
            "  Best Hyperparameters:",
        ]
        for k, v in best_params.items():
            report.append(f"    {k}: {v}")

    report.append("=" * 60)
    report_str = "\n".join(report)
    logger.info(f"\n{report_str}")

    # Save report
    os.makedirs("reports", exist_ok=True)
    with open("reports/model_report.txt", "w") as f:
        f.write(report_str)
    logger.info("✓ Report saved to 'reports/model_report.txt'")

    return report_str
