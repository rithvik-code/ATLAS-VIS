"""Convenience launcher: python backend/run.py [--port 8000]."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from atlas.cli import main  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--reload", action="store_true")
    known, _ = parser.parse_known_args()
    sys.exit(main(["serve", "--host", known.host, "--port", str(known.port)]
                  + (["--reload"] if known.reload else [])))
