"""Повторы товара у одного посетителя в течение дня. Следующий показ не используется."""

from pathlib import Path

import polars as pl
from polars import col as c

from ranker.conf import IMPRESSIONS, RAW, SESSION, SPLITS


def write_session_tables(cache: Path) -> None:
    for split in SPLITS:
        frame = pl.read_parquet(cache / RAW.format(split=split))
        if split == "test":
            frame = frame.with_columns(target=pl.lit(-1))
        frame = frame.with_columns(
            has_click=c("target").abs().max().over("search_id"),
            visitor=pl.struct(
                "day",
                "user_views_7d",
                "user_logcat_views_7d",
                "user_logcat_median_view_price_7d",
                "user_known",
                "category",
            ).hash(),
        )
        frame = frame.filter(c("has_click") > 0)
        frame = frame.with_columns(
            visit_n=pl.len().over("visitor"),
            item_visits=pl.len().over(["visitor", "item_id"]),
            query_visits=pl.len().over(["visitor", "query"]),
            visit_pctr=c("pctr").mean().over("visitor"),
            item_visit_pctr=c("pctr").mean().over(["visitor", "item_id"]),
            visit_price=c("price").clip(1).log().median().over("visitor"),
        )
        table = frame.select(
            (c("item_visits") / c("visit_n")).alias("item_visit_share"),
            (c("query_visits") / c("visit_n")).alias("query_visit_share"),
            c("item_visits").cast(pl.Float32).alias("item_visits"),
            (c("pctr") - c("visit_pctr")).alias("pctr_vs_visit"),
            (c("pctr") - c("item_visit_pctr")).alias("pctr_vs_item_visit"),
            (c("price").clip(1).log() - c("visit_price")).alias("price_vs_visit"),
        ).cast(pl.Float32)
        expected = pl.read_parquet(cache / IMPRESSIONS.format(split=split)).height
        if table.height != expected:
            raise RuntimeError(f"session rows {table.height} != impressions {expected}")
        table.write_parquet(cache / SESSION.format(split=split))
        print(split, "session", table.shape, flush=True)
