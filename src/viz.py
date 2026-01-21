from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use('Agg') 

import matplotlib.pyplot as plt


def plot_ga_history(history: List[float], out_path: Path) -> None:
    if not history:
        return
    xs = list(range(1, len(history) + 1))
    plt.figure()
    plt.plot(xs, history)
    plt.xlabel("Generation")
    plt.ylabel("Best CV ROC-AUC")
    plt.title("GA progress (best CV ROC-AUC)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_test_metrics(results: Dict[str, Dict], out_path: Path) -> None:
    names, roc, acc, f1 = [], [], [], []
    for name, payload in results.items():
        m = payload.get("test_metrics", {})
        names.append(name)
        roc.append(float(m.get("roc_auc", 0.0)))
        acc.append(float(m.get("accuracy", 0.0)))
        f1.append(float(m.get("f1", 0.0)))

    if not names:
        return

    x = list(range(len(names)))
    w = 0.25

    plt.figure()
    plt.bar([i - w for i in x], roc, width=w, label="ROC-AUC")
    plt.bar(x, acc, width=w, label="Accuracy")
    plt.bar([i + w for i in x], f1, width=w, label="F1")
    plt.xticks(x, names, rotation=10)
    plt.ylim(0.0, 1.0)
    plt.title("Test metrics comparison")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_roc_curves(curves: Dict[str, Dict[str, List[float]]], out_path: Path) -> None:
    plt.figure()
    plt.plot([0, 1], [0, 1], "k--", label="Chance")
    
    for name, curve_data in curves.items():
        fpr = curve_data["fpr"]
        tpr = curve_data["tpr"]
        plt.plot(fpr, tpr, label=name)

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()