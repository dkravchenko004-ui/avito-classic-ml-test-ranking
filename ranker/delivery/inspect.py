"""Сверка упакованного top-10 с независимой сортировкой скоров и шаблоном ответа."""

from __future__ import annotations

import argparse
import base64
import hashlib
import zlib
from pathlib import Path

import pandas as pd
import polars as pl

HEADER = "BOOTCAMP-TOP10-1"


def _coverage_ok(scores: pl.DataFrame, template: pl.DataFrame) -> None:
    keys = ["search_id", "item_id"]
    if scores.columns != keys + ["score"]:
        raise AssertionError(f"unexpected columns: {scores.columns}")
    if not scores.select(keys).equals(template.select(keys)):
        raise AssertionError("pairs do not match sample_submission.csv")
    if scores["score"].null_count() or not scores["score"].is_finite().all():
        raise AssertionError("score must be a finite number for every row")
    if scores.select(keys).is_duplicated().any():
        raise AssertionError("duplicate search_id,item_id")


def _fingerprint(pairs: pl.DataFrame) -> str:
    digest = hashlib.sha256()
    for search, item in pairs.sort(["search_id", "item_id"]).iter_rows():
        digest.update(f"{len(search)}:{search}{len(item)}:{item}".encode("utf-8"))
    return digest.hexdigest()


def _expected_indices(scores: pd.DataFrame) -> bytes:
    ordered = scores.sort_values(["search_id", "item_id"], kind="mergesort").copy()
    ordered["pos"] = ordered.groupby("search_id", sort=False).cumcount()
    ranked = ordered.sort_values(
        ["search_id", "score", "item_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    top = ranked.groupby("search_id", sort=False).head(10)
    width = ordered.groupby("search_id", sort=False).size().max()
    dtype = "u1" if width <= 256 else "<u2" if width <= 65536 else "<u4"
    return top["pos"].to_numpy().astype(dtype).tobytes()


def inspect_pack(data: Path, out: Path) -> str:
    scores = pl.read_csv(out / "submission.csv")
    template = pl.read_csv(data / "sample_submission.csv", columns=["search_id", "item_id"])
    _coverage_ok(scores, template)
    packed_path = out / "submission-top10.txt"
    packed = packed_path.read_text(encoding="ascii").splitlines()
    if len(packed) < 3 or packed[0] != HEADER:
        raise AssertionError("packed file header is not BOOTCAMP-TOP10-1")
    if packed[1] != _fingerprint(scores.select("search_id", "item_id")):
        raise AssertionError("test fingerprint does not match")
    payload = zlib.decompress(base64.b64decode(packed[2], validate=True))
    if payload != _expected_indices(scores.to_pandas()):
        raise AssertionError("top-10 indices do not match independent ranking")
    digest = hashlib.sha256(packed_path.read_bytes()).hexdigest()
    message = f"OK {scores.height} rows, {scores['search_id'].n_unique()} searches, SHA-256 {digest}"
    print(message)
    return message


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("output"))
    args = parser.parse_args()
    inspect_pack(args.data, args.out)


if __name__ == "__main__":
    main()
