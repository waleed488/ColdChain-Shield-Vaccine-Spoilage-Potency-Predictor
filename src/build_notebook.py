"""Build a clean, beginner-friendly Jupyter Notebook with only 2 core algorithms: Multiple LR & KNN."""

from pathlib import Path
import nbformat as nbf


def build_notebook(out_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Cold-Chain Vaccine Spoilage Predictor

**Goal:** Vaccines and biologics spoil if kept above `8°C` during transport. Using shipment & temperature data, this notebook solves two clear tasks:
1. **Predict Potency Loss (%)** → **Multiple Linear Regression**
2. **Predict Safe vs. Spoiled** → **K-Nearest Neighbors (KNN)** evaluated with **ROC Curve & AUC**

All numeric features are scaled using **Standardization (`StandardScaler`)** so large numbers (like Cargo Value in `$`) do not overpower small numbers (like Door Open Count)."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# ==============================================================================
# SETTINGS (Easy to edit live if the examiner asks!)
# ==============================================================================
TEST_SIZE = 0.20
RANDOM_STATE = 42
KNN_K = 15   # Try changing K to 3, 5, 15, or 21 and re-running!"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, confusion_matrix, roc_curve, roc_auc_score
)

sns.set_theme(style="whitegrid")"""
        )
    )

    cells.append(nbf.v4.new_markdown_cell("## Step 1: Load & Inspect the Dataset"))

    cells.append(
        nbf.v4.new_code_cell(
            """df = pd.read_csv("data/cold_chain_shipments.csv")

# Keep only the clean, easy-to-understand columns
cols = [
    "cargo_type", "insulation_grade", "cargo_value_usd", "transit_hours",
    "ambient_temp_c", "door_open_count", "cooling_unit_age_yrs",
    "mean_temp_c", "max_temp_c", "cumulative_degree_mins",
    "potency_loss_pct", "is_spoiled"
]
df = df[cols]

print("Total rows:", len(df))
print("Missing values:", df.isna().sum().sum())
print("Spoiled shipments (1 = Spoiled, 0 = Safe):")
print(df["is_spoiled"].value_counts())
display(df.head())"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Simple visualization: how peak temperature relates to spoilage & potency loss
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

sns.boxplot(data=df, x="is_spoiled", y="max_temp_c", palette=["#10b981", "#ef4444"], ax=axes[0])
axes[0].set_xticklabels(["Safe (0)", "Spoiled (1)"])
axes[0].set_title("Peak Temperature vs Spoilage")
axes[0].set_ylabel("Max Temperature (°C)")

axes[1].scatter(df["cumulative_degree_mins"], df["potency_loss_pct"], alpha=0.35, s=18, color="#2563eb")
axes[1].set_title("Heat Exposure vs Potency Loss")
axes[1].set_xlabel("Cumulative Degree-Minutes (> 8°C)")
axes[1].set_ylabel("Potency Loss (%)")

plt.tight_layout()
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## Step 2: Train/Test Split & Standardization (`StandardScaler`)
- We split **80% for training** and **20% for testing**.
- **Standardization** converts every numeric column to `mean = 0` and `std = 1`, which is required for **KNN** distance calculations.
- We fit the scaler **only on training data** to avoid data leakage."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """num_cols = [
    "cargo_value_usd", "transit_hours", "ambient_temp_c", "door_open_count",
    "cooling_unit_age_yrs", "mean_temp_c", "max_temp_c", "cumulative_degree_mins"
]
cat_cols = ["cargo_type", "insulation_grade"]

train_df, test_df = train_test_split(
    df, test_size=TEST_SIZE, stratify=df["is_spoiled"], random_state=RANDOM_STATE
)

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_cols),
])

X_train = preprocessor.fit_transform(train_df)
X_test = preprocessor.transform(test_df)

y_reg_train, y_reg_test = train_df["potency_loss_pct"], test_df["potency_loss_pct"]
y_bin_train, y_bin_test = train_df["is_spoiled"], test_df["is_spoiled"]

print("Training samples:", X_train.shape[0], "| Testing samples:", X_test.shape[0])"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## Step 3: Multiple Linear Regression (Predicting Potency Loss %)
Multiple Linear Regression learns a weighted equation:
$$\\text{Potency Loss} = b_0 + w_1 x_1 + w_2 x_2 + \\dots + w_n x_n$$"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """reg_model = LinearRegression()
reg_model.fit(X_train, y_reg_train)
reg_preds = reg_model.predict(X_test)

print(f"R² Score : {r2_score(y_reg_test, reg_preds):.4f}")
print(f"RMSE     : {np.sqrt(mean_squared_error(y_reg_test, reg_preds)):.2f}%")
print(f"MAE      : {mean_absolute_error(y_reg_test, reg_preds):.2f}%")

plt.figure(figsize=(6, 4.3))
plt.scatter(y_reg_test, reg_preds, alpha=0.5, s=22, color="#2563eb")
lims = [0, max(y_reg_test.max(), reg_preds.max())]
plt.plot(lims, lims, "r--", lw=2, label="Perfect Prediction")
plt.title("Actual vs Predicted Potency Loss (%)")
plt.xlabel("Actual (%)")
plt.ylabel("Predicted (%)")
plt.legend()
plt.tight_layout()
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## Step 4: K-Nearest Neighbors (KNN) & ROC-AUC (Predicting Spoilage)
- **KNN** looks at the `K` closest past shipments (by Euclidean distance) and predicts whether the shipment is **Safe (`0`)** or **Spoiled (`1`)**.
- Because only ~11.75% of shipments are spoiled, we evaluate using **ROC Curve & AUC** alongside Accuracy."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """knn = KNeighborsClassifier(n_neighbors=KNN_K)
knn.fit(X_train, y_bin_train)

knn_preds = knn.predict(X_test)
knn_probs = knn.predict_proba(X_test)[:, 1]

print(f"KNN Accuracy (K={KNN_K}) : {accuracy_score(y_bin_test, knn_preds):.2%}")
print(f"KNN ROC-AUC  (K={KNN_K}) : {roc_auc_score(y_bin_test, knn_probs):.4f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
sns.heatmap(confusion_matrix(y_bin_test, knn_preds), annot=True, fmt="d", cmap="Blues",
            xticklabels=["Safe", "Spoiled"], yticklabels=["Safe", "Spoiled"], ax=axes[0])
axes[0].set_title(f"KNN Confusion Matrix (K={KNN_K})")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

fpr, tpr, _ = roc_curve(y_bin_test, knn_probs)
axes[1].plot(fpr, tpr, lw=2.2, color="#2563eb", label=f"KNN (AUC = {roc_auc_score(y_bin_test, knn_probs):.3f})")
axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Guess (0.50)")
axes[1].set_title("ROC Curve & AUC")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.show()"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    }
    nbf.write(nb, str(out_path))
    print(f"Notebook written to {out_path}")


if __name__ == "__main__":
    nb_path = Path(__file__).resolve().parent.parent / "Cold_Chain_Spoilage_Project.ipynb"
    build_notebook(nb_path)
