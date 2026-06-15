from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "breast_cancer.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
PREDICTIONS_PATH = OUTPUT_DIR / "predictions_report.csv"
MODEL_PATH = OUTPUT_DIR / "trained_model_summary.json"
CLASSIFICATION_REPORT_PATH = OUTPUT_DIR / "classification_report.txt"
REPORT_PATH = OUTPUT_DIR / "task5_logistic_regression_report.txt"

FEATURE_COLUMNS = [
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "smoothness_mean",
    "compactness_mean",
    "concavity_mean",
]
TARGET_COLUMN = "diagnosis_binary"


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -500, 500)
    return 1 / (1 + np.exp(-clipped))


def train_test_split_manual(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    shuffled = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    test_count = int(round(len(shuffled) * test_size))
    return shuffled.iloc[test_count:].copy(), shuffled.iloc[:test_count].copy()


def standardize(train_x: np.ndarray, test_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std == 0] = 1
    return (train_x - mean) / std, (test_x - mean) / std, mean, std


def fit_with_sklearn(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict, str]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    x_train = scaler.fit_transform(train_df[FEATURE_COLUMNS])
    x_test = scaler.transform(test_df[FEATURE_COLUMNS])
    y_train = train_df[TARGET_COLUMN]

    model = LogisticRegression(random_state=42)
    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = model.predict(x_test)
    model_summary = {
        "library": "scikit-learn",
        "intercept": float(model.intercept_[0]),
        "coefficients": {
            feature: float(coefficient)
            for feature, coefficient in zip(FEATURE_COLUMNS, model.coef_[0])
        },
        "scaler_mean": {
            feature: float(value)
            for feature, value in zip(FEATURE_COLUMNS, scaler.mean_)
        },
        "scaler_scale": {
            feature: float(value)
            for feature, value in zip(FEATURE_COLUMNS, scaler.scale_)
        },
    }
    return predictions, probabilities, model_summary, "scikit-learn LogisticRegression"


def fit_with_numpy(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict, str]:
    x_train_raw = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    x_test_raw = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=float)

    x_train, x_test, mean, std = standardize(x_train_raw, x_test_raw)
    x_train = np.column_stack([np.ones(len(x_train)), x_train])
    x_test = np.column_stack([np.ones(len(x_test)), x_test])

    weights = np.zeros(x_train.shape[1])
    learning_rate = 0.08
    epochs = 8000

    for _ in range(epochs):
        probabilities = sigmoid(x_train @ weights)
        gradient = x_train.T @ (probabilities - y_train) / len(y_train)
        weights -= learning_rate * gradient

    probabilities = sigmoid(x_test @ weights)
    predictions = (probabilities >= 0.5).astype(int)

    model_summary = {
        "library": "numpy gradient-descent fallback",
        "intercept": float(weights[0]),
        "coefficients": {
            feature: float(coefficient)
            for feature, coefficient in zip(FEATURE_COLUMNS, weights[1:])
        },
        "scaler_mean": {
            feature: float(value)
            for feature, value in zip(FEATURE_COLUMNS, mean)
        },
        "scaler_scale": {
            feature: float(value)
            for feature, value in zip(FEATURE_COLUMNS, std)
        },
        "learning_rate": learning_rate,
        "epochs": epochs,
    }
    return predictions, probabilities, model_summary, "NumPy Logistic Regression"


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[dict, dict]:
    labels = [0, 1]
    report = {}
    confusion = {
        "true_benign_pred_benign": int(((y_true == 0) & (y_pred == 0)).sum()),
        "true_benign_pred_malignant": int(((y_true == 0) & (y_pred == 1)).sum()),
        "true_malignant_pred_benign": int(((y_true == 1) & (y_pred == 0)).sum()),
        "true_malignant_pred_malignant": int(((y_true == 1) & (y_pred == 1)).sum()),
    }

    for label in labels:
        tp = int(((y_true == label) & (y_pred == label)).sum())
        fp = int(((y_true != label) & (y_pred == label)).sum())
        fn = int(((y_true == label) & (y_pred != label)).sum())
        support = int((y_true == label).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        report["benign" if label == 0 else "malignant"] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": support,
        }

    accuracy = float((y_true == y_pred).mean())
    report["accuracy"] = accuracy
    report["macro_avg"] = {
        metric: float(np.mean([report["benign"][metric], report["malignant"][metric]]))
        for metric in ["precision", "recall", "f1_score"]
    }
    return report, confusion


def format_classification_report(report: dict) -> str:
    lines = []
    lines.append("Classification Report")
    lines.append("=" * 58)
    lines.append(f"{'class':<12}{'precision':>12}{'recall':>12}{'f1-score':>12}{'support':>10}")
    for label in ["benign", "malignant"]:
        metrics = report[label]
        lines.append(
            f"{label:<12}{metrics['precision']:>12.2f}{metrics['recall']:>12.2f}"
            f"{metrics['f1_score']:>12.2f}{metrics['support']:>10}"
        )
    lines.append("")
    lines.append(f"Accuracy: {report['accuracy']:.2f}")
    lines.append(
        f"Macro avg   precision={report['macro_avg']['precision']:.2f}, "
        f"recall={report['macro_avg']['recall']:.2f}, "
        f"f1-score={report['macro_avg']['f1_score']:.2f}"
    )
    return "\n".join(lines)


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    OUTPUT_DIR.mkdir(exist_ok=True)

    df[TARGET_COLUMN] = df["diagnosis"].map({"B": 0, "M": 1})
    missing_values = df.isnull().sum()
    class_distribution = df["diagnosis"].value_counts().sort_index()

    train_df, test_df = train_test_split_manual(df, test_size=0.2, random_state=42)

    try:
        predictions, probabilities, model_summary, model_name = fit_with_sklearn(train_df, test_df)
    except ModuleNotFoundError:
        predictions, probabilities, model_summary, model_name = fit_with_numpy(train_df, test_df)

    y_true = test_df[TARGET_COLUMN].to_numpy(dtype=int)
    report, confusion = classification_metrics(y_true, predictions.astype(int))
    report_text = format_classification_report(report)

    predictions_df = test_df[["patient_id", "diagnosis", *FEATURE_COLUMNS]].copy()
    predictions_df["actual_class"] = np.where(y_true == 1, "malignant", "benign")
    predictions_df["predicted_class"] = np.where(predictions == 1, "malignant", "benign")
    predictions_df["malignant_probability"] = np.round(probabilities, 4)
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    model_summary["features"] = FEATURE_COLUMNS
    model_summary["target"] = TARGET_COLUMN
    model_summary["train_rows"] = int(len(train_df))
    model_summary["test_rows"] = int(len(test_df))
    model_summary["accuracy"] = round(report["accuracy"], 4)
    model_summary["classification_report"] = report
    model_summary["confusion_matrix"] = confusion
    MODEL_PATH.write_text(json.dumps(model_summary, indent=2), encoding="utf-8")
    CLASSIFICATION_REPORT_PATH.write_text(report_text, encoding="utf-8")

    lines = []
    lines.append("Edutech Solution Data Science Internship - Task 5")
    lines.append("=" * 58)
    lines.append("")
    lines.append("Task: Logistic Regression using Breast Cancer Dataset")
    lines.append("")
    lines.append("1. Dataset Shape")
    lines.append(f"Rows: {df.shape[0]}")
    lines.append(f"Columns: {df.shape[1]}")
    lines.append("")
    lines.append("2. Features And Target")
    lines.append(f"Features: {', '.join(FEATURE_COLUMNS)}")
    lines.append("Target: diagnosis_binary where benign = 0 and malignant = 1")
    lines.append("")
    lines.append("3. Missing Values")
    lines.append(missing_values.to_string())
    lines.append("")
    lines.append("4. Class Distribution")
    lines.append(class_distribution.to_string())
    lines.append("")
    lines.append("5. Train-Test Split")
    lines.append(f"Training rows: {len(train_df)}")
    lines.append(f"Testing rows: {len(test_df)}")
    lines.append("Test size: 20%")
    lines.append("Random state: 42")
    lines.append("")
    lines.append("6. Model")
    lines.append(f"Model used: {model_name}")
    lines.append("")
    lines.append("7. Evaluation")
    lines.append(f"Accuracy: {report['accuracy']:.4f}")
    lines.append("Confusion Matrix")
    for key, value in confusion.items():
        lines.append(f"{key}: {value}")
    lines.append("")
    lines.append("8. Classification Report")
    lines.append(report_text)
    lines.append("")
    lines.append("9. Interpretation")
    lines.append("- Logistic regression predicts the probability of malignant diagnosis.")
    lines.append("- Features such as radius, perimeter, area, compactness, and concavity help separate benign and malignant cases.")
    lines.append("- Accuracy tells how many test records were classified correctly.")
    lines.append("- Precision and recall show class-wise model quality.")
    lines.append("")
    lines.append("10. Output Files")
    lines.append("outputs/predictions_report.csv")
    lines.append("outputs/trained_model_summary.json")
    lines.append("outputs/classification_report.txt")
    lines.append("outputs/task5_logistic_regression_report.txt")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("")
    print(f"Predictions saved to: {PREDICTIONS_PATH}")
    print(f"Model summary saved to: {MODEL_PATH}")
    print(f"Classification report saved to: {CLASSIFICATION_REPORT_PATH}")
    print(f"Full report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
