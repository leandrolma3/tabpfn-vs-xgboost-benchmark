"""
Benchmark: TabPFN v2.5 vs XGBoost
Três problemas clássicos de classificação do UCI Machine Learning Repository.

Datasets:
  1. German Credit (credit-g)  - 1.000 amostras, 20 features, 2 classes
  2. Vehicle Silhouettes        - 846 amostras, 18 features, 4 classes
  3. Ionosphere                 - 351 amostras, 34 features, 2 classes
"""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ── Datasets ─────────────────────────────────────────────────────────────────

DATASETS = {
    "German Credit": {"openml_id": 31, "description": "Risco de crédito (2 classes, 1.000 amostras)"},
    "Vehicle Silhouettes": {"openml_id": 54, "description": "Tipo de veículo (4 classes, 846 amostras)"},
    "Ionosphere": {"openml_id": 59, "description": "Detecção de radar ionosfera (2 classes, 351 amostras)"},
}

N_FOLDS = 5
RANDOM_STATE = 42


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_dataset(openml_id: int):
    """Carrega dataset do OpenML e retorna X (numérico) e y (int-encoded)."""
    ds = fetch_openml(data_id=openml_id, as_frame=True, parser="auto")
    X = ds.data.copy()
    y = ds.target.copy()

    # Encode target
    le = LabelEncoder()
    y = le.fit_transform(y)

    # Converter categorias em códigos numéricos
    for col in X.select_dtypes(include=["category", "object"]).columns:
        X[col] = X[col].astype("category").cat.codes

    # Preencher NaN com mediana
    X = X.fillna(X.median(numeric_only=True))
    X = X.astype(np.float32)

    return X.values, y, le.classes_


def evaluate_model(model, X_train, y_train, X_test, y_test, n_classes):
    """Treina, prediz e retorna métricas + tempo."""
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    pred_time = time.perf_counter() - t0

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
    }

    # ROC AUC (multiclass usa ovr)
    if n_classes == 2:
        metrics["roc_auc"] = roc_auc_score(y_test, y_proba[:, 1])
    else:
        metrics["roc_auc"] = roc_auc_score(
            y_test, y_proba, multi_class="ovr", average="macro"
        )

    metrics["fit_time"] = fit_time
    metrics["pred_time"] = pred_time
    return metrics


# ── Main ─────────────────────────────────────────────────────────────────────

def run_benchmark():
    all_results = []

    for ds_name, ds_info in DATASETS.items():
        print(f"\n{'='*70}")
        print(f"  Dataset: {ds_name}")
        print(f"  {ds_info['description']}")
        print(f"{'='*70}")

        X, y, classes = load_dataset(ds_info["openml_id"])
        n_classes = len(classes)
        print(f"  Shape: {X.shape} | Classes: {n_classes} | {classes.tolist()}")

        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

        models = {
            "TabPFN-v2.5": lambda: TabPFNClassifier(),
            "XGBoost": lambda: XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                use_label_encoder=False,
            ),
        }

        fold_results = {name: [] for name in models}

        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            for model_name, model_fn in models.items():
                model = model_fn()
                metrics = evaluate_model(model, X_train, y_train, X_test, y_test, n_classes)
                fold_results[model_name].append(metrics)
                print(
                    f"  Fold {fold_idx+1}/{N_FOLDS} | {model_name:<12} | "
                    f"Acc={metrics['accuracy']:.4f}  BalAcc={metrics['balanced_accuracy']:.4f}  "
                    f"F1={metrics['f1_macro']:.4f}  AUC={metrics['roc_auc']:.4f}  "
                    f"Fit={metrics['fit_time']:.2f}s  Pred={metrics['pred_time']:.2f}s"
                )

        # Resumo por dataset
        print(f"\n  {'─'*66}")
        print(f"  Resumo ({N_FOLDS}-fold CV):")
        for model_name, folds in fold_results.items():
            avg = {k: np.mean([f[k] for f in folds]) for k in folds[0]}
            std = {k: np.std([f[k] for f in folds]) for k in folds[0]}
            print(
                f"    {model_name:<12} | "
                f"Acc={avg['accuracy']:.4f}±{std['accuracy']:.4f}  "
                f"BalAcc={avg['balanced_accuracy']:.4f}±{std['balanced_accuracy']:.4f}  "
                f"F1={avg['f1_macro']:.4f}±{std['f1_macro']:.4f}  "
                f"AUC={avg['roc_auc']:.4f}±{std['roc_auc']:.4f}"
            )
            all_results.append({
                "dataset": ds_name,
                "model": model_name,
                **{f"{k}_mean": avg[k] for k in avg},
                **{f"{k}_std": std[k] for k in std},
            })

    # Tabela final comparativa
    df = pd.DataFrame(all_results)
    print(f"\n\n{'='*70}")
    print("  TABELA FINAL COMPARATIVA")
    print(f"{'='*70}\n")

    pivot_metrics = ["accuracy", "balanced_accuracy", "f1_macro", "roc_auc"]
    for metric in pivot_metrics:
        print(f"  {metric.upper()}:")
        for ds_name in DATASETS:
            row = df[df["dataset"] == ds_name]
            tabpfn = row[row["model"] == "TabPFN-v2.5"].iloc[0]
            xgb = row[row["model"] == "XGBoost"].iloc[0]
            winner = "TabPFN" if tabpfn[f"{metric}_mean"] > xgb[f"{metric}_mean"] else "XGBoost"
            diff = tabpfn[f"{metric}_mean"] - xgb[f"{metric}_mean"]
            print(
                f"    {ds_name:<22} | "
                f"TabPFN={tabpfn[f'{metric}_mean']:.4f}±{tabpfn[f'{metric}_std']:.4f}  "
                f"XGB={xgb[f'{metric}_mean']:.4f}±{xgb[f'{metric}_std']:.4f}  "
                f"| Δ={diff:+.4f} ({winner})"
            )
        print()

    # Contagem de vitórias
    wins = {"TabPFN-v2.5": 0, "XGBoost": 0}
    for ds_name in DATASETS:
        for metric in pivot_metrics:
            row = df[df["dataset"] == ds_name]
            t = row[row["model"] == "TabPFN-v2.5"].iloc[0][f"{metric}_mean"]
            x = row[row["model"] == "XGBoost"].iloc[0][f"{metric}_mean"]
            if t > x:
                wins["TabPFN-v2.5"] += 1
            else:
                wins["XGBoost"] += 1

    total = sum(wins.values())
    print(f"  PLACAR FINAL (vitórias por métrica×dataset):")
    print(f"    TabPFN-v2.5: {wins['TabPFN-v2.5']}/{total}")
    print(f"    XGBoost:    {wins['XGBoost']}/{total}")
    print()


if __name__ == "__main__":
    run_benchmark()
