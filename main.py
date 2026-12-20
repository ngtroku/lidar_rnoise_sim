#!/usr/bin/env python3
"""LiDAR Random Noise Attack Simulator.

    python main.py [file]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    try:
        from src.ui.userinterface import run
    except ImportError as exc:
        sys.exit(f"Missing package: {exc}. Install the requirements with:  pip install -r requirements.txt")
    sys.exit(run())
