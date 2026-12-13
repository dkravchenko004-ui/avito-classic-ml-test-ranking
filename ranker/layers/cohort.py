"""Признаки, которые видны только когда известен весь список выдачи: IDF, BM25, соседи."""

import math
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from ranker.conf import COHORT, COHORT_SCHEMA, GRP, IMPRESSIONS, KEYS, LOG_PRICE, SPLITS
from ranker.layers.lexical import tokenize


def encode_search(query: str, titles: list, log_price: np.ndarray, pctr: np.ndarray, age: np.ndarray) -> np.ndarray:
    q_stems = tokenize(query).stem_set
    title_stems = [tokenize(title).stems for title in titles]
    bags = [set(stems) for stems in title_stems]
    df = Counter(stem for bag in bags for stem in bag)
    n = len(titles)
    idf = {stem: math.log((n + 0.5) / (freq + 0.5)) for stem, freq in df.items()}
    q_w = {stem: idf.get(stem, math.log(n + 0.5)) for stem in q_stems}
    q_norm = math.sqrt(sum(w * w for w in q_w.values()) + 1e-6)

    rows = []
    vecs = np.zeros((n, max(len(df), 1)), np.float32)
    index = {stem: i for i, stem in enumerate(df)}
    for i, bag in enumerate(bags):
        hit = q_stems & bag
        bm25 = sum(q_w[stem] * (idf[stem] * 2.2) / (idf[stem] + 1.2) for stem in hit)
        rare = sum(idf[stem] for stem in hit if df[stem] <= 2)
        title_df = sum(df[stem] for stem in bag) / max(len(bag), 1) / n
        rows.append(
            [
                bm25 / (q_norm + 1e-6),
                max((q_w[stem] for stem in hit), default=0.0),
                title_df,
                rare,
            ]
        )
        for stem in bag:
            vecs[i, index[stem]] = 1.0
    norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-6)
    vecs = vecs / norms
    cos = vecs @ vecs.T
    np.fill_diagonal(cos, 0.0)

    price_gap = np.abs(log_price[:, None] - log_price)
    age_gap = np.abs(age[:, None] - age)
    pctr_gap = np.abs(pctr[:, None] - pctr)
    top3 = pctr.argsort()[-3:]
    weight = np.exp(-4.5 * price_gap)
    np.fill_diagonal(weight, 0.0)
    sim_pctr = (weight @ pctr) / (weight.sum(1) + 1e-6)
    eye = np.eye(n) * 1e6
    out = np.column_stack(
        [
            np.array(rows, dtype=np.float32),
            cos.max(1) if n > 1 else np.zeros(n),
            (cos @ pctr) / (cos.sum(1) + 1e-6) - pctr,
            (price_gap < 0.15).sum(1) - 1,
            (age_gap < 0.4).sum(1) - 1,
            (pctr_gap < 0.004).sum(1) - 1,
            pctr - sim_pctr,
            np.sort(age_gap + eye, axis=1)[:, 0],
            log_price - log_price[top3].mean(),
        ]
    )
    return out.astype(np.float32)


def write_cohort_tables(cache: Path) -> None:
    for split in SPLITS:
        pairs = pl.read_parquet(cache / KEYS.format(split=split), columns=["query", "title"])
        numeric = pl.read_parquet(
            cache / IMPRESSIONS.format(split=split),
            columns=[GRP, LOG_PRICE, "pctr", "item_age_days"],
        )
        groups, log_price, pctr, age = [numeric[name].to_numpy() for name in numeric.columns]
        cuts = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1, len(groups)]
        encoded = np.empty((len(numeric), len(COHORT_SCHEMA)), np.float32)
        for start, end in zip(cuts, cuts[1:]):
            encoded[start:end] = encode_search(
                pairs["query"][int(start)],
                pairs["title"][int(start) : int(end)].to_list(),
                log_price[start:end],
                pctr[start:end],
                age[start:end],
            )
        table = pl.DataFrame(encoded, schema=COHORT_SCHEMA, orient="row")
        table.write_parquet(cache / COHORT.format(split=split))
        print(split, "cohort", table.shape, flush=True)
