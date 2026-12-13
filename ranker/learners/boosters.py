"""LambdaRank по меткам 0/1/3 и L1-регрессия на вклад строки в идеальный DCG."""

import lightgbm as lgb
import numpy as np

from ranker.conf import BOOSTER, GRP, LAMBDA_ROUNDS, REG_ROUNDS, REG_SEED, SKIP_FOR_TREES


def _group_sizes(groups: np.ndarray) -> np.ndarray:
    return np.diff(np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1, len(groups)])


def _ndcg_labels(frame):
    target_raw = frame["target"].to_numpy()
    groups = frame[GRP].to_numpy()
    sizes = _group_sizes(groups)
    index = np.repeat(np.arange(len(sizes)), sizes)
    discount = 1 / np.log2(2 + np.arange(max(sizes)))
    discount[10:] = 0
    weights = discount[np.arange(len(target_raw)) - np.repeat(np.cumsum(sizes) - sizes, sizes)]
    ideal = np.bincount(index, weights=target_raw[np.lexsort((-target_raw, index))] * weights)
    ideal_row = ideal[index]
    scaled = np.divide(target_raw, ideal_row, out=np.zeros(len(target_raw)), where=ideal_row > 0)
    return sizes, target_raw, scaled


def feature_matrix(frame):
    columns = [name for name in frame.columns if name not in SKIP_FOR_TREES]
    return columns, frame.select(columns).to_numpy()


def fit_boosters(train, test) -> list[np.ndarray]:
    columns, matrix = feature_matrix(train)
    _, unseen = feature_matrix(test)
    sizes, graded, scaled = _ndcg_labels(train)
    graded = np.rint(graded).astype(np.int32)
    threads = BOOSTER["num_threads"]

    ranker = lgb.train(
        # Метки 0, 1 и 3, поэтому выигрыш позиции 2 в массиве не используется.
        dict(objective="lambdarank", label_gain=[0, 1, 0, 3], eval_at=[10], **BOOSTER),
        lgb.Dataset(matrix, label=graded, group=sizes.tolist(), feature_name=columns),
        LAMBDA_ROUNDS,
    )
    rank_pred = ranker.predict(unseen, num_threads=threads)
    del ranker

    regressor = lgb.train(
        dict(objective="regression_l1", **{**BOOSTER, "seed": REG_SEED}),
        lgb.Dataset(matrix, label=scaled, feature_name=columns),
        REG_ROUNDS,
    )
    reg_pred = regressor.predict(unseen, num_threads=threads)
    del regressor
    return [rank_pred, reg_pred]
