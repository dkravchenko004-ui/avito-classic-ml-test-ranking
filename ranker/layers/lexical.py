"""Сходство запроса и заголовка: стемы, числа, префикс и нечёткое сравнение строк."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
import Stemmer
from rapidfuzz import fuzz

from ranker.conf import KEYS, LEXICAL, LEXICAL_SCHEMA, SPLITS

_STEMMER = Stemmer.Stemmer("russian")
_TOKEN = re.compile(r"[а-яёa-z0-9]+", re.I).findall


@dataclass(frozen=True, slots=True)
class TokenBundle:
    raw: list[str]
    stems: list[str]
    raw_set: set[str]
    stem_set: set[str]
    nums: set[str]


@lru_cache(80000)
def stem_token(token: str) -> str:
    return _STEMMER.stemWord(token.lower())


@lru_cache(60000)
def tokenize(text: str) -> TokenBundle:
    raw = [piece.lower() for piece in _TOKEN(text or "")]
    stems = [stem_token(piece) for piece in raw]
    return TokenBundle(
        raw=raw,
        stems=stems,
        raw_set=set(raw),
        stem_set=set(stems),
        nums={piece for piece in raw if piece.isdigit()},
    )


def _char3(text: str) -> set[str]:
    padded = f" {text.lower()} "
    return {padded[i : i + 3] for i in range(len(padded) - 2)} if len(padded) >= 3 else set()


def _lcp(a: str, b: str) -> float:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i / max(len(a), 1)


def query_title_vector(query: str, title: str) -> tuple:
    query = query or ""
    title = title or ""
    q = tokenize(query)
    t = tokenize(title)
    stem_hit = len(q.stem_set & t.stem_set)
    tok_hit = len(q.raw_set & t.raw_set)
    q3, t3 = _char3(query), _char3(title)
    first = next((i for i, stem in enumerate(t.stems) if stem in q.stem_set), -1)
    return (
        len(q.raw),
        len(t.raw),
        stem_hit / max(len(q.stem_set | t.stem_set), 1),
        stem_hit,
        tok_hit / max(len(q.raw_set | t.raw_set), 1),
        len(q.nums & t.nums),
        len(q.nums - t.nums),
        float(query == title and query != ""),
        float(title.startswith(query) and query != ""),
        float(query in title and query != ""),
        fuzz.token_set_ratio(query, title),
        fuzz.WRatio(query, title),
        _lcp(query, title),
        float(first),
        len(q3 & t3) / max(len(q3 | t3), 1),
    )


def write_lexical_tables(cache: Path) -> None:
    for split in SPLITS:
        pairs = pl.read_parquet(cache / KEYS.format(split=split), columns=["query", "title"])
        matrix = np.empty((len(pairs), len(LEXICAL_SCHEMA)), np.float32)
        for i, (query, title) in enumerate(pairs.iter_rows()):
            matrix[i] = query_title_vector(query, title)
        print(split, "lexical", len(pairs), flush=True)
        pl.DataFrame(matrix, schema=LEXICAL_SCHEMA, orient="row").write_parquet(
            cache / LEXICAL.format(split=split)
        )
