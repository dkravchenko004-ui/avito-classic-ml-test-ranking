"""Поиск папки с train.csv.gz и test.csv.gz."""

from pathlib import Path

from ranker.conf import ROOT


def dataset_dir() -> Path:
    nested = Path("DS Bootcamp Classic ML + LLM 27w1") / "DS Bootcamp Classic ML + LLM 27w1"
    options = [
        ROOT / nested,
        ROOT.parent / nested,
        ROOT / "data",
        ROOT.parent / "data",
    ]
    for folder in options:
        if (folder / "train.csv.gz").is_file() and (folder / "test.csv.gz").is_file():
            return folder
    raise FileNotFoundError("train.csv.gz and test.csv.gz were not found next to this folder")
