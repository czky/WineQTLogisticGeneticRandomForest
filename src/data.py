from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def load_dataset(path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    df = pd.read_csv(path)

    if "Id" in df.columns:
        df = df.drop(columns=["Id"])

    if "quality" not in df.columns:
        raise ValueError("Expected a 'quality' column in the dataset.")

    y = (df["quality"] >= 6).astype(int).to_numpy()

    X_df = df.drop(columns=["quality"])
    X = X_df.to_numpy(dtype=float)
    feature_names = X_df.columns.tolist()

    return X, y, feature_names
