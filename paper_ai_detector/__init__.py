"""Offline scientific prose analysis (HoloCadence-1D flagship + legacy CLI parity)."""
import os
from pathlib import Path

__version__ = "2.3.1"

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def __getattr__(name):
    # Keep the stdio handshake light and allow python -m to load the module once.
    if name == "APDSHSMMDecoder":
        from .ap_ds_hsmm import APDSHSMMDecoder
        return APDSHSMMDecoder
    raise AttributeError(name)
