"""
Diabetes Prediction Model Training Script
-----------------------------------------
Loads the Pima Indians Diabetes dataset, performs EDA, cleans data,
trains a Logistic Regression model, and saves the model and scaler.
"""

import os
import warnings
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = "diabetes.csv"
MODEL_PATH = "diabetes_model.pkl"
SCALER_PATH = "scaler.pkl"
METRICS_PATH = "model_metrics.json"
PLOTS_DIR = os.path.join("static", "plots")

# Columns where zero indicates missing / invalid clinical measurement
ZERO_INVALID_COLS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

TARGET_COLUMN = "Outcome"


def load_data(path: str) -> pd.DataFrame:
    """Load the diabetes dataset from CSV."""
    df = pd.read_csv(path)
    # Strip whitespace from column names
    df.columns = df.columns.str.strip()
    return df


def exploratory_data_analysis(df: pd.DataFrame) -> None:
    """Print exploratory data analysis summary to console."""
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    print("\n--- Head ---")
    print(df.head())

    print("\n--- Shape ---")
    print(df.shape)

    print("\n--- Columns ---")
    print(df.columns.tolist())

    print("\n--- Info ---")
    df.info()

    print("\n--- Describe ---")
    print(df.describe())

    print("\n--- Missing Values ---")
    print(df.isnull().sum())

    print("\n--- Duplicate Values ---")
    print(f"Duplicate rows: {df.duplicated().sum()}")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace zero values in clinical columns with NaN and fill with median.
    Zero is biologically implausible for these measurements.
    """
    df_clean = df.copy()

    for col in ZERO_INVALID_COLS:
        df_clean[col] = df_clean[col].replace(0, np.nan)
        median_val = df_clean[col].median()
        df_clean[col] = df_clean[col].fillna(median_val)

    return df_clean


def generate_visualizations(df: pd.DataFrame, plots_dir: str) -> None:
    """Generate and save EDA visualizations."""
    os.makedirs(plots_dir, exist_ok=True)
    sns.set_style("whitegrid")

    # Count plot – outcome distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(x=TARGET_COLUMN, data=df, palette=["#4facfe", "#f5576c"])
    plt.title("Diabetes Outcome Distribution")
    plt.xlabel("Outcome (0 = No Diabetes, 1 = Diabetes)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "count_plot.png"), dpi=120)
    plt.close()

    # Heatmap – feature correlations
    plt.figure(figsize=(10, 8))
    corr = df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "heatmap.png"), dpi=120)
    plt.close()

    # Histograms
    df[FEATURE_COLUMNS].hist(figsize=(14, 10), bins=20, color="#4facfe", edgecolor="white")
    plt.suptitle("Feature Distributions", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "histograms.png"), dpi=120)
    plt.close()

    # Boxplots
    plt.figure(figsize=(14, 6))
    melted = df[FEATURE_COLUMNS].melt(var_name="Feature", value_name="Value")
    sns.boxplot(x="Feature", y="Value", data=melted, palette="Blues")
    plt.title("Feature Boxplots")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "boxplots.png"), dpi=120)
    plt.close()

    print(f"\nVisualizations saved to '{plots_dir}/'")


def train_and_evaluate(df: pd.DataFrame) -> tuple:
    """
    Split data, scale features, train Logistic Regression,
    evaluate, and return model + scaler.
    """
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # 80% train / 20% test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Logistic Regression
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Predictions
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    print(f"\nAccuracy       : {accuracy:.4f}")
    print(f"\nConfusion Matrix:\n{cm}")
    print(f"\nClassification Report:\n{report}")
    print(f"\nROC AUC Score  : {roc_auc:.4f}")

    metrics = {
        "accuracy": float(accuracy),
        "roc_auc": float(roc_auc),
        "confusion_matrix": cm.tolist(),
    }

    return model, scaler, metrics


def save_artifacts(model, scaler, metrics: dict) -> None:
    """Persist trained model, scaler, and metrics to disk."""
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nModel saved   -> {MODEL_PATH}")
    print(f"Scaler saved  -> {SCALER_PATH}")
    print(f"Metrics saved -> {METRICS_PATH}")


def main() -> None:
    """Main training pipeline."""
    print("Diabetes Prediction – Model Training Pipeline")
    print("-" * 60)

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at '{DATA_PATH}'. "
            "Please place diabetes.csv in the project root."
        )

    # Load and explore
    df = load_data(DATA_PATH)
    exploratory_data_analysis(df)

    # Clean
    df_clean = clean_data(df)
    print("\nData cleaning complete (zero values replaced with median).")

    # Visualize
    generate_visualizations(df_clean, PLOTS_DIR)

    # Train
    model, scaler, metrics = train_and_evaluate(df_clean)

    # Save
    save_artifacts(model, scaler, metrics)
    print("\nTraining pipeline completed successfully!")


if __name__ == "__main__":
    main()
