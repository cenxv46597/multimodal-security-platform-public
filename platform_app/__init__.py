"""SAR Multimodal Model Security Workbench & Headless Evaluation Engine."""

from pathlib import Path
import sys

_PKG_DIR = str(Path(__file__).resolve().parent)
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

__version__ = '2.0.0'
