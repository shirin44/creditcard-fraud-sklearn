"""Evaluation helpers: metrics and plotting."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, roc_auc_score, roc_curve


def evaluate_classifiers(models: dict, y_test, out_dir: str = "reports/figures"):
    """models: dict mapping name -> (estimator, X_test)
    Saves ROC curves and prints classification reports.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for name, (est, X_test) in models.items():
        probs = None
        try:
            probs = est.predict_proba(X_test)[:, 1]
        except Exception:
            # fallback: decision_function
            try:
                probs = est.decision_function(X_test)
            except Exception:
                probs = None

        if probs is not None:
            auc = roc_auc_score(y_test, probs)
            fpr, tpr, _ = roc_curve(y_test, probs)
            plt.figure()
            sns.lineplot(x=fpr, y=tpr)
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(f"ROC curve ({name}) - AUC={auc:.3f}")
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(out / f"roc_{name}.png")
            plt.close()

        # Print classification report using predict
        try:
            y_pred = est.predict(X_test)
            print(f"--- {name} ---")
            print(classification_report(y_test, y_pred, digits=4))
        except Exception as e:
            print(f"Could not print report for {name}: {e}")
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_fscore_support
import numpy as np


def evaluate_model(clf, X_test, y_test):
    y_pred = clf.predict(X_test)
    report = classification_report(y_test, y_pred, zero_division=0)
    # try probability for ROC AUC
    try:
        y_prob = clf.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
    except Exception:
        auc = float('nan')

    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
    return {
        "report": report,
        "roc_auc": auc,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }
