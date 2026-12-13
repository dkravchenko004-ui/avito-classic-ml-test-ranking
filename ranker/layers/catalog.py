"""Средний pctr и логарифм цены токенов заголовка в той же категории. Меток нет."""

from pathlib import Path

import polars as pl
from polars import col as c

from ranker.conf import CATALOG, KEYS, RAW, SPLITS


def write_catalog_tables(cache: Path) -> None:
    parts = []
    for split in SPLITS:
        raw = pl.read_parquet(
            cache / RAW.format(split=split),
            columns=["item_id", "category", "title", "pctr", "price"],
        )
        parts.append(
            raw.select(
                "item_id",
                "category",
                c("title").fill_null("").str.to_lowercase(),
                "pctr",
                c("price").clip(1).log().alias("lp"),
            )
        )
    pool = pl.concat(parts).unique(subset=["item_id"], keep="first")
    exploded = (
        pool.with_columns(tok=c("title").str.extract_all(r"[а-яёa-z]{2,}|[0-9]+"))
        .explode("tok")
        .drop_nulls("tok")
        .with_columns(c("tok").str.slice(0, 5))
    )
    stats = exploded.group_by(["category", "tok"]).agg(
        tok_n=pl.len(),
        tok_pctr=c("pctr").mean(),
        tok_lp=c("lp").mean(),
    )
    for split in SPLITS:
        keys = pl.read_parquet(cache / KEYS.format(split=split), columns=["item_id", "title"])
        cats = (
            pl.read_parquet(cache / RAW.format(split=split), columns=["item_id", "category"])
            .unique(subset=["item_id"], keep="first")
        )
        aligned = keys.join(cats, on="item_id", how="left", maintain_order="left").with_row_index("row")
        tokens = (
            aligned.with_columns(tok=c("title").str.extract_all(r"[а-яёa-z]{2,}|[0-9]+"))
            .explode("tok")
            .drop_nulls("tok")
            .with_columns(c("tok").str.slice(0, 5))
        )
        joined = tokens.join(stats, on=["category", "tok"], how="left")
        agg = joined.group_by("row").agg(
            cat_tok_pctr=c("tok_pctr").mean(),
            cat_tok_lp=c("tok_lp").mean(),
            cat_tok_rare=c("tok_n").min(),
            cat_tok_pop=c("tok_n").max(),
            cat_tok_n=c("tok_n").mean(),
        )
        table = (
            aligned.join(agg, on="row", how="left")
            .select("cat_tok_pctr", "cat_tok_lp", "cat_tok_rare", "cat_tok_pop", "cat_tok_n")
            .cast(pl.Float32)
        )
        table.write_parquet(cache / CATALOG.format(split=split))
        print(split, "catalog", table.shape, flush=True)
