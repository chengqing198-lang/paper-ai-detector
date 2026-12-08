"""Offline scientific prose analysis (HoloCadence-1D flagship + legacy CLI parity)."""
import os
from pathlib import Path

__version__ = "2.2.0"

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
