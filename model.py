"""
Breast Cancer Diagnosis Prediction
------------------------------------
Binary classification model that predicts whether a tumor is malignant or
benign using cell nuclei measurements from the Wisconsin Breast Cancer
dataset (built into scikit-learn, so no external download needed).

Compares Logistic Regression vs Random Forest and reports accuracy,
precision, recall, F1, and a confusion matrix for the better model.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def load_data():
    data = load_breast_cancer()
    features = pd.DataFrame(data.data, columns=data.feature_names)
    labels = pd.Series(data.target, name="diagnosis")
    # target: 0 = malignant, 1 = benign
    return features, labels


def train_and_evaluate(model, model_name, x_train, x_test, y_train, y_test):
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    print(f"\n{model_name}")
    print("-" * len(model_name))
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    return {
        "model": model,
        "name": model_name,
        "predictions": predictions,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def plot_confusion_matrix(y_test, predictions, model_name, output_path):
    matrix = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Malignant", "Benign"],
        yticklabels=["Malignant", "Benign"],
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_feature_importance(model, feature_names, output_path, top_n=10):
    importances = pd.Series(model.feature_importances_, index=feature_names)
    top_features = importances.sort_values(ascending=False).head(top_n)

    plt.figure(figsize=(8, 5))
    sns.barplot(x=top_features.values, y=top_features.index, color="steelblue")
    plt.title(f"Top {top_n} Most Important Features")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    features, labels = load_data()

    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    print("Dataset shape:", features.shape)
    print("Class balance:\n", labels.value_counts())

    logistic_result = train_and_evaluate(
        LogisticRegression(max_iter=5000, random_state=42),
        "Logistic Regression",
        x_train_scaled,
        x_test_scaled,
        y_train,
        y_test,
    )

    forest_result = train_and_evaluate(
        RandomForestClassifier(n_estimators=200, random_state=42),
        "Random Forest",
        x_train,
        x_test,
        y_train,
        y_test,
    )

    best_result = max([logistic_result, forest_result], key=lambda r: r["f1"])
    print(f"\nBest model: {best_result['name']} (F1 = {best_result['f1']:.4f})")

    print("\nClassification Report (best model):")
    print(classification_report(y_test, best_result["predictions"], target_names=["Malignant", "Benign"]))

    plot_confusion_matrix(y_test, best_result["predictions"], best_result["name"], "confusion_matrix.png")

    if best_result["name"] == "Random Forest":
        plot_feature_importance(best_result["model"], features.columns, "feature_importance.png")

    print("\nSaved: confusion_matrix.png" + (", feature_importance.png" if best_result["name"] == "Random Forest" else ""))


if __name__ == "__main__":
    main()
