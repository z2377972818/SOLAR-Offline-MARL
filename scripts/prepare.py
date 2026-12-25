"""Prepare SOLAR's default training dataset from a frozen MAPPO policy collection."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from solar.mappo_data import main

    main()
