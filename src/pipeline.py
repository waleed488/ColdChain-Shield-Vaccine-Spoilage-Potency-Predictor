"""
Simple, Easy-to-Understand Cold-Chain Spoilage Pipeline.

Only 3 clear steps:
1. Standardization (StandardScaler) on clean logistics & sensor features
2. Multiple Linear Regression -> predicts continuous Potency Loss (%)
3. K-Nearest Neighbors (KNN) + ROC-AUC -> predicts Safe vs Spoiled
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sns.set_theme(style="whitegrid", context="notebook")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "cold_chain_shipments.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"
PLOT_DIR = OUTPUT_DIR / "plots"

DEFAULT_CONFIG: dict[str, Any] = {
    "test_size": 0.20,
    "random_state": 42,
    "knn_k": 15,
}

NUM_COLS = [
    "cargo_value_usd",
    "transit_hours",
    "ambient_temp_c",
    "door_open_count",
    "cooling_unit_age_yrs",
    "mean_temp_c",
    "max_temp_c",
    "cumulative_degree_mins",
]
CAT_COLS = ["cargo_type", "insulation_grade"]


def run_full_pipeline(config: dict[str, Any] | None = None, save_outputs: bool = True) -> dict[str, Any]:
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    # 80% Training / 20% Testing split
    train_df, test_df = train_test_split(
        df, test_size=cfg["test_size"], stratify=df["is_spoiled"], random_state=cfg["random_state"]
    )

    # Step 1: Standardization (Z-score) + One-Hot Encoding (fit ONLY on training data)
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), CAT_COLS),
        ]
    )
    X_train = preprocessor.fit_transform(train_df)
    X_test = preprocessor.transform(test_df)

    y_reg_train, y_reg_test = train_df["potency_loss_pct"].values, test_df["potency_loss_pct"].values
    y_bin_train, y_bin_test = train_df["is_spoiled"].values, test_df["is_spoiled"].values

    # Step 2: Multiple Linear Regression (predicts Potency Loss %)
    reg_model = LinearRegression()
    reg_model.fit(X_train, y_reg_train)
    reg_preds = reg_model.predict(X_test)

    regression_metrics = {
        "r2": round(float(r2_score(y_reg_test, reg_preds)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_reg_test, reg_preds))), 2),
        "mae": round(float(mean_absolute_error(y_reg_test, reg_preds)), 2),
    }

    # Step 3: K-Nearest Neighbors (predicts Safe vs Spoiled)
    knn_model = KNeighborsClassifier(n_neighbors=cfg["knn_k"])
    knn_model.fit(X_train, y_bin_train)
    knn_preds = knn_model.predict(X_test)
    knn_probs = knn_model.predict_proba(X_test)[:, 1]

    classification_metrics = {
        "knn_k": int(cfg["knn_k"]),
        "accuracy": round(float(accuracy_score(y_bin_test, knn_preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_bin_test, knn_probs)), 4),
    }

    if save_outputs:
        # Plot 1: Actual vs Predicted Potency Loss (Multiple Linear Regression)
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ax.scatter(y_reg_test, reg_preds, alpha=0.5, s=24, color="#2563eb")
        lims = [0, max(y_reg_test.max(), reg_preds.max())]
        ax.plot(lims, lims, "r--", lw=2, label="Perfect Prediction")
        ax.set_title(f"Multiple Linear Regression (R² = {regression_metrics['r2']})")
        ax.set_xlabel("Actual Potency Loss (%)")
        ax.set_ylabel("Predicted Potency Loss (%)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(PLOT_DIR / "01_linear_regression.png", dpi=150)
        plt.close(fig)

        # Plot 2: KNN Confusion Matrix & ROC-AUC Curve
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        cm = confusion_matrix(y_bin_test, knn_preds)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Safe", "Spoiled"],
            yticklabels=["Safe", "Spoiled"],
            ax=axes[0],
        )
        axes[0].set_title(f"KNN Confusion Matrix (Acc = {classification_metrics['accuracy']:.1%})")
        axes[0].set_xlabel("Predicted")
        axes[0].set_ylabel("Actual")

        fpr, tpr, _ = roc_curve(y_bin_test, knn_probs)
        axes[1].plot(fpr, tpr, lw=2.2, color="#2563eb", label=f"KNN (AUC = {classification_metrics['roc_auc']})")
        axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (AUC = 0.50)")
        axes[1].set_title("KNN ROC Curve & AUC Score")
        axes[1].set_xlabel("False Positive Rate")
        axes[1].set_ylabel("True Positive Rate")
        axes[1].legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(PLOT_DIR / "02_knn_roc_auc.png", dpi=150)
        plt.close(fig)

        summary = {
            "config": cfg,
            "dataset_rows": int(len(df)),
            "spoilage_rate": round(float(df["is_spoiled"].mean()), 4),
            "regression_metrics": regression_metrics,
            "classification_metrics": classification_metrics,
        }
        (OUTPUT_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2))

        joblib.dump(
            {
                "config": cfg,
                "preprocessor": preprocessor,
                "reg_model": reg_model,
                "knn_model": knn_model,
            },
            OUTPUT_DIR / "artifacts.joblib",
        )

    return summary


if __name__ == "__main__":
    out = run_full_pipeline(save_outputs=True)
    print(json.dumps(out, indent=2))
