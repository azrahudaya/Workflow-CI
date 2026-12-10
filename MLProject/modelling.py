"""Training entry point untuk MLflow Project.

Dijalankan lewat `mlflow run MLProject`, jadi run aktif sudah dibuat MLflow.
"""

import argparse
import json
import os

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

TRAIN_PATH = "telco_churn_preprocessing/train.csv"
TEST_PATH = "telco_churn_preprocessing/test.csv"


def load_data(train_path, test_path):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    X_train = train.drop(columns=["Churn"])
    y_train = train["Churn"]
    X_test = test.drop(columns=["Churn"])
    y_test = test["Churn"]
    return X_train, X_test, y_train, y_test


def evaluate(model, X, y, prefix):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        f"{prefix}_accuracy_score": accuracy_score(y, pred),
        f"{prefix}_precision_score": precision_score(y, pred),
        f"{prefix}_recall_score": recall_score(y, pred),
        f"{prefix}_f1_score": f1_score(y, pred),
        f"{prefix}_log_loss": log_loss(y, proba),
        f"{prefix}_roc_auc": roc_auc_score(y, proba),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--min-samples-leaf", type=int, default=1)
    parser.add_argument("--train-path", default=TRAIN_PATH)
    parser.add_argument("--test-path", default=TEST_PATH)
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = load_data(args.train_path, args.test_path)
    print(f"Data latih {X_train.shape}, data uji {X_test.shape}")

    params = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "min_samples_leaf": args.min_samples_leaf,
        "random_state": 42,
    }

    with mlflow.start_run() as run:
        model = RandomForestClassifier(n_jobs=-1, **params)
        model.fit(X_train, y_train)

        mlflow.log_params(params)

        metrics = {}
        metrics.update(evaluate(model, X_train, y_train, "training"))
        metrics.update(evaluate(model, X_test, y_test, "test"))
        mlflow.log_metrics(metrics)

        for nama, nilai in metrics.items():
            print(f"{nama}: {nilai:.4f}")

        report = classification_report(
            y_test, model.predict(X_test), target_names=["Tidak churn", "Churn"]
        )
        mlflow.log_text(report, "classification_report.txt")
        mlflow.log_dict({"params": params, "metrics": metrics}, "metric_info.json")
        mlflow.sklearn.log_model(model, "model")

        print("Run ID:", run.info.run_id)


if __name__ == "__main__":
    main()
