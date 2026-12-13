"""Склейка слоёв признаков и подстановка каузальной истории вместо глобальных средних."""

from pathlib import Path

import numpy as np
import polars as pl
from polars import col as c

from ranker.conf import (
    CACHE_DIR,
    CATALOG,
    CAUSAL_FIELDS,
    COHORT,
    DELTA_SFX,
    GRP,
    IMPRESSIONS,
    KEYS,
    LEXICAL,
    LIST_N,
    QRANK_SFX,
    RAW,
    DRIFT,
    SESSION,
    WITHIN_QUERY_DIFF,
)
from ranker.layers.exposure import past_only_aggregates, rewrite_history


def load_matrix(split: str, cache: Path | None = None) -> pl.DataFrame:
    folder = cache or CACHE_DIR
    frame = pl.read_parquet(folder / IMPRESSIONS.format(split=split))
    frame = frame.hstack(pl.read_parquet(folder / LEXICAL.format(split=split)))
    for name in WITHIN_QUERY_DIFF:
        column = pl.col(name)
        frame = frame.with_columns(
            (column - column.mean().over(GRP)).alias(name + DELTA_SFX),
            (column.rank().over(GRP) / pl.col(LIST_N)).alias(name + QRANK_SFX),
        )
    frame = frame.hstack(pl.read_parquet(folder / COHORT.format(split=split)))
    frame = frame.hstack(pl.read_parquet(folder / SESSION.format(split=split)))
    frame = frame.hstack(pl.read_parquet(folder / CATALOG.format(split=split)))
    return frame.hstack(pl.read_parquet(folder / DRIFT.format(split=split)))


def ndcg_pieces(frame: pl.DataFrame):
    groups = frame[GRP].to_numpy()
    sizes = np.diff(np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1, len(groups)])
    target = frame["target"].to_numpy()
    index = np.repeat(np.arange(len(sizes)), sizes)
    discount = 1 / np.log2(2 + np.arange(max(sizes)))
    discount[10:] = 0
    weights = discount[np.arange(len(target)) - np.repeat(np.cumsum(sizes) - sizes, sizes)]

    def dcg(score):
        return np.bincount(index, weights=target[np.lexsort((-score, index))] * weights)

    ideal = dcg(target)
    return sizes, target, ideal[index], lambda score: dcg(score) / ideal


def attach_history(cache: Path | None = None):
    folder = cache or CACHE_DIR
    train_raw = pl.read_parquet(folder / RAW.format(split="train")).with_columns(part=pl.lit("train"))
    test_raw = pl.read_parquet(folder / RAW.format(split="test")).with_columns(
        part=pl.lit("test"), target=pl.lit(0)
    )
    train_raw = train_raw.with_columns(c("query", "title").fill_null(""))
    test_raw = test_raw.with_columns(c("query", "title").fill_null(""))
    history = past_only_aggregates(pl.concat([train_raw, test_raw], how="diagonal_relaxed"))
    active = train_raw.select((c("target").abs().max().over("search_id") > 0).alias("keep"))["keep"]
    train_hist = history.filter(c("part") == "train").sort("row").filter(active)
    test_hist = history.filter(c("part") == "test").sort("row")
    train_imp = pl.read_parquet(folder / IMPRESSIONS.format(split="train"))
    test_imp = pl.read_parquet(folder / IMPRESSIONS.format(split="test"))
    if train_hist.height != train_imp.height or test_hist.height != test_imp.height:
        raise RuntimeError(
            f"row mismatch train {train_hist.height} vs {train_imp.height}, "
            f"test {test_hist.height} vs {test_imp.height}"
        )
    train_keys = train_raw.filter(active).select("search_id", "item_id")
    test_keys = test_raw.select("search_id", "item_id")
    saved_train = pl.read_parquet(folder / KEYS.format(split="train")).select("search_id", "item_id")
    saved_test = pl.read_parquet(folder / KEYS.format(split="test")).select("search_id", "item_id")
    if not train_keys.equals(saved_train) or not test_keys.equals(saved_test):
        raise RuntimeError("causal rows are not aligned with the feature frames")
    return (
        rewrite_history(train_imp, train_hist, train_keys["search_id"]),
        rewrite_history(test_imp, test_hist, test_keys["search_id"]),
        test_keys,
    )


def overlay_causal(train: pl.DataFrame, test: pl.DataFrame, train_hist: pl.DataFrame, test_hist: pl.DataFrame):
    for name in CAUSAL_FIELDS:
        train = train.with_columns(train_hist[name].alias(name))
        test = test.with_columns(test_hist[name].alias(name))
    return train, test
