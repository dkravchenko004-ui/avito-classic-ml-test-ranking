"""Среднее трёх скоров после центра и деления на σ внутри выдачи."""

import numpy as np
import pandas as pd


def _center_and_unit(values, groups, size):
    values = np.asarray(values, dtype=np.float64)
    values = values - (np.bincount(groups, weights=values) / size)[groups]
    return values / values.std()


def mix_scores(preds, search_id) -> np.ndarray:
    groups, _ = pd.factorize(np.asarray(search_id), sort=False)
    size = np.bincount(groups)
    return np.mean([_center_and_unit(values, groups, size) for values in preds], axis=0)
