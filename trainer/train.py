"""
Pipeline d'entraînement MLflow
-------------------------------
Ce script entraîne plusieurs modèles sur le dataset Iris,
logue tout dans MLflow et sauvegarde les artefacts dans MinIO.
"""

import os
import mlflow
import mlflow.sklearn
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.preprocessing import StandardScaler

# -------------------------------------------------------
# 1. Configuration MLflow
# -------------------------------------------------------
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("iris-classification")

print(f"MLflow connecté sur : {TRACKING_URI}")

# -------------------------------------------------------
# 2. Chargement et préparation des données
# -------------------------------------------------------
iris = load_iris()
X, y = iris.data, iris.target
feature_names = iris.feature_names
class_names = iris.target_names

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Normalisation
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Données chargées : {X_train.shape[0]} train / {X_test.shape[0]} test")

# -------------------------------------------------------
# 3. Modèles à comparer
# -------------------------------------------------------
models = {
    "RandomForest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {"n_estimators": 100, "max_depth": 5},
        "scaled": False,
    },
    "GradientBoosting": {
        "model": GradientBoostingClassifier(random_state=42),
        "params": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3},
        "scaled": False,
    },
    "LogisticRegression": {
        "model": LogisticRegression(random_state=42, max_iter=1000),
        "params": {"C": 1.0, "solver": "lbfgs"},
        "scaled": True,
    },
}

# -------------------------------------------------------
# 4. Entraînement + logging MLflow pour chaque modèle
# -------------------------------------------------------
for name, config in models.items():
    print(f"\n--- Entraînement : {name} ---")

    model = config["model"]
    model.set_params(**config["params"])

    X_tr = X_train_scaled if config["scaled"] else X_train
    X_te = X_test_scaled if config["scaled"] else X_test

    with mlflow.start_run(run_name=name):

        # Entraînement
        model.fit(X_tr, y_train)
        y_pred = model.predict(X_te)

        # Métriques
        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted")
        rec  = recall_score(y_test, y_pred, average="weighted")
        f1   = f1_score(y_test, y_pred, average="weighted")
        cv   = cross_val_score(model, X_tr, y_train, cv=5).mean()

        print(f"  Accuracy : {acc:.4f} | F1 : {f1:.4f} | CV : {cv:.4f}")

        # Log des hyperparamètres
        mlflow.log_params(config["params"])
        mlflow.log_param("scaled", config["scaled"])

        # Log des métriques
        mlflow.log_metrics({
            "accuracy":       acc,
            "precision":      prec,
            "recall":         rec,
            "f1_score":       f1,
            "cv_mean_score":  cv,
        })

        # --- Artefact 1 : Matrice de confusion ---
        fig, ax = plt.subplots(figsize=(6, 5))
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
        disp.plot(ax=ax, colorbar=False)
        ax.set_title(f"Confusion Matrix — {name}")
        plt.tight_layout()
        mlflow.log_figure(fig, "confusion_matrix.png")
        plt.close()

        # --- Artefact 2 : Importance des features (si disponible) ---
        if hasattr(model, "feature_importances_"):
            fig2, ax2 = plt.subplots(figsize=(7, 4))
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]
            ax2.bar(range(len(importances)), importances[indices])
            ax2.set_xticks(range(len(importances)))
            ax2.set_xticklabels([feature_names[i] for i in indices], rotation=15)
            ax2.set_title(f"Feature Importances — {name}")
            plt.tight_layout()
            mlflow.log_figure(fig2, "feature_importances.png")
            plt.close()

        # --- Artefact 3 : Sauvegarde du modèle dans MinIO via MLflow ---
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name=f"iris-{name.lower()}",
        )

        print(f"  Run loggé dans MLflow ✓")

print("\n=== Tous les runs sont terminés. Ouvre http://<IP_SERVEUR>:5000 pour voir les résultats ===")
