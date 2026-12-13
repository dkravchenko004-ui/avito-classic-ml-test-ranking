"""Проверить, что submission-top10.txt совпадает с сортировкой скоров."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ranker.delivery.inspect import main

if __name__ == "__main__":
    main()
