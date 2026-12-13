"""Сравнить деревья со сдвигом pctr и без него на дне 4.

Обучение — дни 0–2. День 3 пропущен: окно действия 24 часа.
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ranker.conf import CAUSAL_FIELDS
from ranker.layers.stack import attach_history, load_matrix, ndcg_pieces
from ranker.learners.boosters import fit_boosters
from ranker.learners.zblend import mix_scores
from ranker.pipeline import SearchRanker

DRIFT_COLUMNS = [
    "later_seen",
    "earlier_seen",
    "later_n",
    "earlier_n",
    "pctr_vs_later",
    "pctr_vs_earlier",
    "pctr_vs_next",
    "pctr_vs_prev",
]


def active_ndcg(frame, scores) -> float:
    _, _, ideal_row, metric = ndcg_pieces(frame)
    per_group = np.asarray(metric(scores), dtype=np.float64)
    groups = frame["grp"].to_numpy()
    sizes = np.diff(np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1, len(groups)])
    ideal = ideal_row[np.r_[0, np.cumsum(sizes)[:-1]]]
    return float(np.mean(per_group[ideal > 0]))


def main() -> None:
    ranker = SearchRanker()
    ranker.materialize()
    train_hist, _, _ = attach_history(ranker.cache)
    train = load_matrix("train", ranker.cache)
    for name in CAUSAL_FIELDS:
        train = train.with_columns(train_hist[name].alias(name))
    train = train.with_columns(day_i=pl.Series(np.rint(train["day"].to_numpy()).astype(np.int32)))
    learn = train.filter(pl.col("day_i") <= 2)
    exam = train.filter(pl.col("day_i") == 4)
    print("learn", learn.height, "exam", exam.height, flush=True)
    keys = exam["grp"].to_numpy()
    without = mix_scores(fit_boosters(learn.drop(DRIFT_COLUMNS), exam.drop(DRIFT_COLUMNS)), keys)
    with_drift = mix_scores(fit_boosters(learn, exam), keys)
    print("day4 trees without drift", round(active_ndcg(exam, without), 6), flush=True)
    print("day4 trees with drift", round(active_ndcg(exam, with_drift), 6), flush=True)


if __name__ == "__main__":
    main()
