"""История до текущего показа: меньший возраст товара и только прошлые дни заголовка."""

import polars as pl
from polars import col as c

from ranker.conf import (
    CAUSAL_CORE,
    CAUSAL_COUNT_FIELDS,
    ITEM_PAST_CTR,
    ITEM_PAST_N,
    ITEM_SAME_DAY_N,
    LIST_N,
    STAT_DEV,
    STAT_RNK,
    STAT_SD,
    STAT_Z,
    TITLE_PAST_CTR,
    TITLE_PAST_N,
    TITLE_SAME_DAY_N,
)


def past_only_aggregates(raw: pl.DataFrame) -> pl.DataFrame:
    """Item history uses a strictly smaller age. Title history uses only earlier days.

    Equal ages are not ordered by row position: neither impression counts as earlier.
    """
    frame = raw.with_row_index("row").with_columns(
        seen=c("pctr").is_not_null().cast(pl.Int64),
        pfill=c("pctr").fill_null(0.0),
    )
    by_item = (
        frame.group_by("item_id", "day", "item_age_days")
        .agg(sum_p=c("pfill").sum(), n=c("seen").sum())
        .sort(["item_id", "day", "item_age_days"])
        .with_columns(
            prev_sum=c("sum_p").cum_sum().over("item_id") - c("sum_p"),
            prev_n=c("n").cum_sum().over("item_id") - c("n"),
            today_n=c("n").cum_sum().over("item_id", "day") - c("n"),
        )
    )
    by_title = (
        frame.group_by("title", "day")
        .agg(sum_p=c("pfill").sum(), n=c("seen").sum())
        .sort("title", "day")
        .with_columns(
            prev_sum=c("sum_p").cum_sum().over("title") - c("sum_p"),
            prev_n=c("n").cum_sum().over("title") - c("n"),
        )
    )
    frame = frame.join(
        by_item.select("item_id", "day", "item_age_days", "prev_sum", "prev_n", "today_n"),
        on=["item_id", "day", "item_age_days"],
        how="left",
    )
    frame = frame.join(
        by_title.select("title", "day", c("prev_sum").alias("title_sum"), c("prev_n").alias("title_n")),
        on=["title", "day"],
        how="left",
    )
    return frame.select(
        "part",
        "row",
        (c("prev_sum") / pl.when(c("prev_n") > 0).then(c("prev_n"))).alias(ITEM_PAST_CTR),
        c("prev_n").cast(pl.Float64).alias(ITEM_PAST_N),
        c("today_n").cast(pl.Float64).alias(ITEM_SAME_DAY_N),
        (c("title_sum") / pl.when(c("title_n") > 0).then(c("title_n"))).alias(TITLE_PAST_CTR),
        c("title_n").cast(pl.Float64).alias(TITLE_PAST_N),
        pl.lit(0.0).alias(TITLE_SAME_DAY_N),
    )


def rewrite_history(impressions: pl.DataFrame, history: pl.DataFrame, search_id: pl.Series) -> pl.DataFrame:
    aligned = impressions.with_columns(search_id.alias("search_id"))
    for name in CAUSAL_CORE:
        aligned = aligned.with_columns(history[name].alias(name))
    for field in CAUSAL_COUNT_FIELDS:
        values = c(field)
        rank = values.rank("average").over("search_id")
        aligned = aligned.with_columns(
            (rank / c(LIST_N)).alias(field + STAT_RNK),
            (values - values.median().over("search_id")).alias(field + STAT_DEV),
            values.std().over("search_id").alias(field + STAT_SD),
            ((values - values.mean().over("search_id")) / (values.std().over("search_id") + 1e-6)).alias(
                field + STAT_Z
            ),
        )
    return aligned.drop("search_id")
