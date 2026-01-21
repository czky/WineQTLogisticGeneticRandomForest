from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    test_size: float = 0.2
    random_seed: int = 42
    cv_folds: int = 5
    max_iter: int = 500


@dataclass(frozen=True)
class GAConfig:
    population: int = 30
    generations: int = 25
    elite_frac: float = 0.15
    mutation_prob: float = 0.12
    c_log10_min: float = -3.0
    c_log10_max: float = 3.0
    random_seed: int = 42
