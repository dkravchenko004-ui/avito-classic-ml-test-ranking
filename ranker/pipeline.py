"""Сборка признаков, обучение и запись ответа в artifacts/."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from ranker.conf import ARTIFACT_DIR, CACHE_DIR, DRIFT, RAW, SPLITS
from ranker.delivery.compact import pack_file
from ranker.delivery.inspect import inspect_pack
from ranker.layers.catalog import write_catalog_tables
from ranker.layers.cohort import write_cohort_tables
from ranker.layers.drift import write_drift_tables
from ranker.layers.impression import write_impression_tables
from ranker.layers.lexical import write_lexical_tables
from ranker.layers.session import write_session_tables
from ranker.layers.stack import attach_history, load_matrix, overlay_causal
from ranker.learners.list_mlp import fit_list_mlp
from ranker.learners.boosters import fit_boosters
from ranker.learners.zblend import mix_scores
from ranker.locate import dataset_dir


class SearchRanker:
    def __init__(self, data: Path | None = None, cache: Path | None = None, artifacts: Path | None = None):
        self.data = data or dataset_dir()
        self.cache = cache or CACHE_DIR
        self.artifacts = artifacts or ARTIFACT_DIR

    def materialize(self) -> None:
        self.cache.mkdir(parents=True, exist_ok=True)
        base_ready = (self.cache / RAW.format(split="train")).exists()
        if not base_ready:
            print("reading csv", flush=True)
            for split in SPLITS:
                table = pl.read_csv(self.data / f"{split}.csv.gz", infer_schema_length=20000)
                table.write_parquet(self.cache / RAW.format(split=split))
            print("running impressions", flush=True)
            write_impression_tables(self.cache)
            print("running lexical", flush=True)
            write_lexical_tables(self.cache)
            print("running cohort", flush=True)
            write_cohort_tables(self.cache)
            print("running session", flush=True)
            write_session_tables(self.cache)
            print("running catalog", flush=True)
            write_catalog_tables(self.cache)
        else:
            print("base feature cache already built", flush=True)
        if not all((self.cache / DRIFT.format(split=split)).exists() for split in SPLITS):
            print("running drift", flush=True)
            write_drift_tables(self.cache)

    def fit_scores(self) -> pl.DataFrame:
        print("causal history and fit", flush=True)
        train_hist, test_hist, test_keys = attach_history(self.cache)
        train, test = overlay_causal(
            load_matrix("train", self.cache),
            load_matrix("test", self.cache),
            train_hist,
            test_hist,
        )
        tree_preds = fit_boosters(train, test)
        net_pred = fit_list_mlp(train, test)
        scores = mix_scores([*tree_preds, net_pred], test_keys["search_id"].to_numpy())
        return test_keys.with_columns(score=pl.Series(scores))

    def export(self, scored: pl.DataFrame) -> Path:
        sample = pl.read_csv(self.data / "sample_submission.csv", columns=["search_id", "item_id"])
        ordered = sample.join(scored, on=["search_id", "item_id"], how="left", validate="1:1")
        if ordered["score"].null_count() or not ordered["score"].is_finite().all():
            raise RuntimeError("scores do not cover the official test")
        self.artifacts.mkdir(exist_ok=True)
        csv_path = self.artifacts / "submission.csv"
        packed = self.artifacts / "submission-top10.txt"
        ordered.write_csv(csv_path)
        if packed.exists():
            packed.unlink()
        pack_file(csv_path, self.data / "test.csv.gz", packed)
        inspect_pack(self.data, self.artifacts)
        return packed

    def run(self) -> Path:
        self.materialize()
        scored = self.fit_scores()
        packed = self.export(scored)
        print("packed file", packed, flush=True)
        return packed


def main() -> None:
    SearchRanker().run()
