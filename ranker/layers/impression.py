"""Числовые признаки показа и их место среди кандидатов той же выдачи."""

from pathlib import Path

import polars as pl
from polars import col as c

from ranker.conf import (
    CAT_PRICE_ABS,
    GRP,
    IMPRESSIONS,
    ITEM_PAST_CTR,
    ITEM_PAST_N,
    ITEM_SAME_DAY_N,
    KEYS,
    LIST_N,
    LOG_AGE,
    LOG_PRICE,
    QUERY_N,
    RANK_FIELDS,
    RAW,
    SPLITS,
    STAT_DEV,
    STAT_RNK,
    STAT_SD,
    STAT_Z,
    TITLE_CHARS,
    TITLE_PAST_CTR,
    TITLE_PAST_N,
    TITLE_SAME_DAY_N,
)


def _within_search_stats(frame: pl.DataFrame, field: str) -> pl.DataFrame:
    values = c(field)
    rank = values.rank("average").over("search_id")
    return frame.with_columns(
        (rank / c(LIST_N)).alias(field + STAT_RNK),
        (values - values.median().over("search_id")).alias(field + STAT_DEV),
        values.std().over("search_id").alias(field + STAT_SD),
        ((values - values.mean().over("search_id")) / (values.std().over("search_id") + 1e-6)).alias(
            field + STAT_Z
        ),
    )


def build_impression_table(raw: pl.DataFrame, split: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    search = "search_id"
    frame = raw
    if split == "test":
        frame = frame.with_columns(target=pl.lit(-1))
    frame = frame.with_columns(
        c("query", "title").fill_null("").str.to_lowercase(),
        **{LIST_N: pl.len().over(search)},
        has_click=c("target").abs().max().over(search),
        **{LOG_PRICE: c("price").clip(1).log()},
        **{LOG_AGE: c("item_age_days").clip(0).log1p()},
        **{CAT_PRICE_ABS: c("price_vs_user_logcat_median_7d").abs()},
    )
    frame = frame.with_columns(
        pl.len().over("item_id").alias(ITEM_PAST_N),
        pl.len().over(["item_id", "day"]).alias(ITEM_SAME_DAY_N),
        c("pctr").mean().over("item_id").alias(ITEM_PAST_CTR),
        pl.len().over("title").alias(TITLE_PAST_N),
        pl.len().over(["title", "day"]).alias(TITLE_SAME_DAY_N),
        c("pctr").mean().over("title").alias(TITLE_PAST_CTR),
    )
    frame = frame.filter(c("has_click") > 0)
    keys = frame.select(search, "item_id", "query", "title")
    frame = frame.with_columns(
        **{TITLE_CHARS: c("title").str.len_chars()},
        query_chars=c("query").str.len_chars(),
        title_nums_cnt=c("title").str.count_matches(r"\d"),
        price_mod100=c("price") % 100,
        price_mod1000=c("price") % 1000,
        dup_title=pl.len().over([search, "title"]),
        dup_price=pl.len().over([search, "price"]),
        dup_age=pl.len().over([search, c("item_age_days").round(2)]),
        dup_views=pl.len().over([search, "user_logcat_views_7d"]),
        hours_gap=c("user_item_hours_since_view") - c("user_logcat_hours_since_view"),
        seen_sum=c("user_item_views_7d").sum().over(search),
        **{QUERY_N: pl.len().over("query")},
    )
    for field in RANK_FIELDS:
        frame = _within_search_stats(frame, field)
    frame = frame.with_columns(
        ctr_rank=c("pctr").rank("min", descending=True).over(search),
        ctr_from_max=c("pctr") - c("pctr").max().over(search),
        ctr_over_mean=c("pctr") / c("pctr").mean().over(search),
        ctr_peak=c("pctr").max().over(search),
        ctr_avg=c("pctr").mean().over(search),
        log_price_dev_abs=c(LOG_PRICE + STAT_DEV).abs(),
        log_price_z_abs=c(LOG_PRICE + STAT_Z).abs(),
        log_price_vs_best=c(LOG_PRICE) - c(LOG_PRICE).sort_by("pctr", descending=True).first().over(search),
        log_price_med=c(LOG_PRICE).median().over(search),
        age_frac=c("item_age_days") % 1,
    )
    numeric = frame.select(
        c(search).rle_id().alias(GRP),
        pl.exclude(search, "item_id", "query", "title", "has_click").cast(pl.Float32),
    )
    return keys, numeric


def write_impression_tables(cache: Path) -> None:
    for split in SPLITS:
        raw = pl.read_parquet(cache / RAW.format(split=split))
        keys, numeric = build_impression_table(raw, split)
        keys.write_parquet(cache / KEYS.format(split=split))
        numeric.write_parquet(cache / IMPRESSIONS.format(split=split))
        print(split, numeric.shape, flush=True)
