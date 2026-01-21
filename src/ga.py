from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .modeling import build_lr_pipeline, evaluate_cv_roc_auc


@dataclass
class GAResult:
    best_score: float
    best_mask: np.ndarray
    best_c: float
    history: List[float]


def _tournament_select(rng: np.random.Generator, fitness: np.ndarray, k: int = 3) -> int:
    idx = rng.integers(0, len(fitness), size=k)
    return int(idx[np.argmax(fitness[idx])])


def _one_point_crossover(rng: np.random.Generator, a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if a.size <= 1:
        return a.copy(), b.copy()
    p = rng.integers(1, a.size)
    c1 = np.concatenate([a[:p], b[p:]])
    c2 = np.concatenate([b[:p], a[p:]])
    return c1, c2


def run_ga(X: np.ndarray, y: np.ndarray, feature_names: List[str], ga_cfg, train_cfg) -> GAResult:
    rng = np.random.default_rng(ga_cfg.random_seed)
    n_features = X.shape[1]

    masks = rng.random((ga_cfg.population, n_features)) < 0.5
    log10_c = rng.uniform(ga_cfg.c_log10_min, ga_cfg.c_log10_max, size=ga_cfg.population)

    cv = StratifiedKFold(n_splits=train_cfg.cv_folds, shuffle=True, random_state=train_cfg.random_seed)

    elite_n = max(1, int(round(ga_cfg.elite_frac * ga_cfg.population)))
    best_score = -np.inf
    best_mask = masks[0].copy()
    best_log10_c = float(log10_c[0])

    history: List[float] = []

    for _gen in range(ga_cfg.generations):
        fitness = np.empty(ga_cfg.population, dtype=float)

        for i in range(ga_cfg.population):
            mask = masks[i].copy()
            if not mask.any():
                mask[rng.integers(0, n_features)] = True

            c_val = 10.0 ** float(log10_c[i])
            pipe = build_lr_pipeline(c_val, train_cfg, feature_mask=mask)
            fitness[i] = evaluate_cv_roc_auc(pipe, X, y, cv)

        gen_best_idx = int(np.argmax(fitness))
        if fitness[gen_best_idx] > best_score:
            best_score = float(fitness[gen_best_idx])
            best_mask = masks[gen_best_idx].copy()
            best_log10_c = float(log10_c[gen_best_idx])

        history.append(best_score)

        elite_idx = np.argsort(fitness)[-elite_n:]
        new_masks = [masks[i].copy() for i in elite_idx]
        new_log10 = [float(log10_c[i]) for i in elite_idx]

        def mutate_mask(mask: np.ndarray) -> np.ndarray:
            flip = rng.random(n_features) < ga_cfg.mutation_prob
            out = mask.copy()
            out[flip] = ~out[flip]
            if not out.any():
                out[rng.integers(0, n_features)] = True
            return out

        while len(new_masks) < ga_cfg.population:
            p1 = _tournament_select(rng, fitness, k=3)
            p2 = _tournament_select(rng, fitness, k=3)

            child1_i, child2_i = _one_point_crossover(rng, masks[p1].astype(int), masks[p2].astype(int))
            child1 = child1_i.astype(bool)
            child2 = child2_i.astype(bool)

            c1 = 0.5 * (log10_c[p1] + log10_c[p2]) + rng.normal(0.0, 0.1)
            c2 = 0.5 * (log10_c[p1] + log10_c[p2]) + rng.normal(0.0, 0.1)

            if rng.random() < 0.7:
                child1 = mutate_mask(child1)
                c1 += rng.normal(0.0, 0.2)
            if rng.random() < 0.7:
                child2 = mutate_mask(child2)
                c2 += rng.normal(0.0, 0.2)

            c1 = float(np.clip(c1, ga_cfg.c_log10_min, ga_cfg.c_log10_max))
            c2 = float(np.clip(c2, ga_cfg.c_log10_min, ga_cfg.c_log10_max))

            new_masks.append(child1)
            new_log10.append(c1)
            if len(new_masks) < ga_cfg.population:
                new_masks.append(child2)
                new_log10.append(c2)

        masks = np.stack(new_masks[: ga_cfg.population], axis=0)
        log10_c = np.asarray(new_log10[: ga_cfg.population], dtype=float)

    return GAResult(
        best_score=float(best_score),
        best_mask=best_mask.astype(bool),
        best_c=float(10.0 ** best_log10_c),
        history=[float(v) for v in history],
    )
