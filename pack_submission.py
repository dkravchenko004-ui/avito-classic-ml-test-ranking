"""Упаковать CSV со скорами в submission-top10.txt, как требует задание."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ranker.delivery.compact import main

if __name__ == "__main__":
    main()
