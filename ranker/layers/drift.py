"""Сдвиг pctr того же товара у того же посетителя в этот день.

Более поздний показ определяется строго большим возрастом объявления.
Одинаковый возраст не считается ни прошлым, ни будущим.
"""

from pathlib import Path

import polars as pl
from polars import col as c

from ranker.conf import DRIFT, IMPRESSIONS, RAW, SPLITS


def _visitor_frame(cache: Path, split: str) -> pl.DataFrame:
    frame = pl.read_parquet(cache / RAW.format(split=split))
    if split == "test":
        frame = frame.with_columns(target=pl.lit(-1))
    return frame.with_columns(
        has_click=c("target").abs().max().over("search_id"),
        visitor=pl.struct(
            "day",
            "user_views_7d",
            "user_logcat_views_7d",
            "user_logcat_median_view_price_7d",
            "user_known",
            "category",
        ).hash(),
    ).filter(c("has_click") > 0)


def write_drift_tables(cache: Path) -> None:
    for split in SPLITS:
        frame = _visitor_frame(cache, split).with_row_index("row").with_columns(
            age=c("item_age_days").fill_null(0.0),
            p=c("pctr").fill_null(0.0),
        )
        base = frame.select("row", "visitor", "item_id", "age", "p")
        repeated = base.filter(pl.len().over("visitor", "item_id") > 1)
        pairs = (
            repeated.join(repeated, on=["visitor", "item_id"], suffix="_other")
            .filter(c("row") != c("row_other"))
        )
        later = (
            pairs.filter(c("age_other") > c("age"))
            .sort("age_other")
            .group_by("row")
            .agg(
                later_n=pl.len(),
                later_mean=c("p_other").mean(),
                nearest_later=c("p_other").first(),
            )
        )
        earlier = (
            pairs.filter(c("age_other") < c("age"))
            .sort("age_other", descending=True)
            .group_by("row")
            .agg(
                earlier_n=pl.len(),
                earlier_mean=c("p_other").mean(),
                nearest_earlier=c("p_other").first(),
            )
        )
        table = (
            frame.select("row", "p")
            .join(later, on="row", how="left")
            .join(earlier, on="row", how="left")
            .with_columns(
                c("later_n", "earlier_n").fill_null(0),
                later_seen=c("later_n").fill_null(0).gt(0).cast(pl.Float32),
                earlier_seen=c("earlier_n").fill_null(0).gt(0).cast(pl.Float32),
                pctr_vs_later=(c("p") - c("later_mean")).fill_null(0),
                pctr_vs_earlier=(c("p") - c("earlier_mean")).fill_null(0),
                pctr_vs_next=(c("p") - c("nearest_later")).fill_null(0),
                pctr_vs_prev=(c("p") - c("nearest_earlier")).fill_null(0),
            )
            .select(
                "later_seen",
                "earlier_seen",
                c("later_n").cast(pl.Float32),
                c("earlier_n").cast(pl.Float32),
                "pctr_vs_later",
                "pctr_vs_earlier",
                "pctr_vs_next",
                "pctr_vs_prev",
            )
            .cast(pl.Float32)
        )
        expected = pl.read_parquet(cache / IMPRESSIONS.format(split=split)).height
        if table.height != expected:
            raise RuntimeError(f"drift rows {table.height} != impressions {expected}")
        table.write_parquet(cache / DRIFT.format(split=split))
        print(split, "drift", table.shape, "with a later show", int(table["later_seen"].sum()), flush=True)
