from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split

from .config import GAConfig, TrainingConfig
from .data import load_dataset
from .ga import run_ga
from .modeling import build_lr_pipeline, build_rf_pipeline, evaluate_cv_roc_auc
from .viz import plot_ga_history, plot_roc_curves, plot_test_metrics

from .handwritten import HandwrittenLR, HandwrittenScaler, HandwrittenGA

def _evaluate_on_test(model, X_test: np.ndarray, y_test: np.ndarray) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
    }

    fpr, tpr, _ = roc_curve(y_test, proba)
    curve = {"fpr": [float(x) for x in fpr], "tpr": [float(x) for x in tpr]}
    return metrics, curve


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WineQT: Sklearn vs Handwritten Comparisons")
    p.add_argument("--data", type=str, default="WineQT.csv", help="Path to dataset")
    p.add_argument("--out", type=str, default="results", help="Output directory")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = TrainingConfig()
    ga_cfg = GAConfig()

    # 1. Load Data
    print(f"Loading data from {args.data}...")
    try:
        X, y, feature_names = load_dataset(args.data)
    except FileNotFoundError:
        print(f"Error: {args.data} not found.")
        return

    # 2. Split Data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=train_cfg.test_size,
        random_state=train_cfg.random_seed,
        stratify=y
    )
    cv = StratifiedKFold(n_splits=train_cfg.cv_folds, shuffle=True, random_state=train_cfg.random_seed)

    results = {}
    roc_curves = {}


    # A) Sklearn Logistic Regression (Baseline)
    print("\n--- 1. Sklearn Logistic Regression ---")
    lr_base = build_lr_pipeline(c_value=1.0, train_cfg=train_cfg, feature_mask=None)
    lr_base_cv = evaluate_cv_roc_auc(lr_base, X_train, y_train, cv)
    lr_base.fit(X_train, y_train)
    lr_base_test, lr_base_curve = _evaluate_on_test(lr_base, X_test, y_test)
    
    results["Sklearn LR"] = {"cv_roc_auc": float(lr_base_cv), "test_metrics": lr_base_test}
    roc_curves["Sklearn LR"] = lr_base_curve


    # B) Sklearn LR + Genetic Algorithm
    print("\n--- 2. Sklearn LR + Genetic Algorithm ---")
    ga_res = run_ga(X_train, y_train, feature_names, ga_cfg, train_cfg)
    plot_ga_history(ga_res.history, out_dir / "ga_history_sklearn.png")

    lr_ga = build_lr_pipeline(c_value=ga_res.best_c, train_cfg=train_cfg, feature_mask=ga_res.best_mask)
    lr_ga.fit(X_train, y_train)
    lr_ga_test, lr_ga_curve = _evaluate_on_test(lr_ga, X_test, y_test)

    results["Sklearn LR+GA"] = {"cv_roc_auc": float(ga_res.best_score), "test_metrics": lr_ga_test}
    roc_curves["Sklearn LR+GA"] = lr_ga_curve


    # C) Handwritten LR (Vanilla)
    print("\n--- 3. Handwritten Logistic Regression ---")
    hw_scaler = HandwrittenScaler()
    X_train_s = hw_scaler.fit_transform(X_train)
    X_test_s = hw_scaler.transform(X_test)

    hw_lr = HandwrittenLR(learning_rate=0.1, max_iter=1000, C=1.0, random_seed=42)
    hw_lr.fit(X_train_s, y_train)
    hw_test, hw_curve = _evaluate_on_test(hw_lr, X_test_s, y_test)

    results["Handwritten LR"] = {"cv_roc_auc": 0.0, "test_metrics": hw_test} # CV skipped for speed
    roc_curves["Handwritten LR"] = hw_curve


    # D) Handwritten LR + Handwritten GA
    print("\n--- 4. Handwritten LR + Handwritten GA ---")
    
    hw_ga = HandwrittenGA(
        pop_size=15,          # < pop for speed
        generations=10,       # < generation for speed
        mutation_rate=0.1, 
        random_seed=42
    )
    hw_ga.fit(X_train, y_train)
    
    print(f"Best Handwritten C: {hw_ga.best_c:.4f}")
    print(f"Best Mask: {hw_ga.best_mask.astype(int)}")
    
    # 1. Apply mask
    X_train_best = X_train[:, hw_ga.best_mask]
    X_test_best  = X_test[:, hw_ga.best_mask]
    
    # 2. Scale (using manual scaler)
    final_scaler = HandwrittenScaler()
    X_train_best_s = final_scaler.fit_transform(X_train_best)
    X_test_best_s  = final_scaler.transform(X_test_best)
    
    # 3. Train
    hw_lr_best = HandwrittenLR(learning_rate=0.1, max_iter=1000, C=hw_ga.best_c)
    hw_lr_best.fit(X_train_best_s, y_train)
    
    # 4. Evaluate
    hw_ga_test, hw_ga_curve = _evaluate_on_test(hw_lr_best, X_test_best_s, y_test)
    
    results["Handwritten LR+GA"] = {
        "cv_roc_auc": float(hw_ga.best_score),
        "test_metrics": hw_ga_test
    }
    roc_curves["Handwritten LR+GA"] = hw_ga_curve
    
    plot_ga_history(hw_ga.history, out_dir / "ga_history_handwritten.png")

    print("\nSaving results...")
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    plot_roc_curves(roc_curves, out_dir / "roc_curves.png")
    plot_test_metrics(results, out_dir / "test_metrics.png")
    print(f"Done! Check {out_dir}")

if __name__ == "__main__":
    main()