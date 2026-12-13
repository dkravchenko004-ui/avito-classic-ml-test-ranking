"""Обучить ансамбль и записать artifacts/submission-top10.txt."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ranker.pipeline import main

if __name__ == "__main__":
    main()
