"""Allow `python -m platform_app <subcommand>` execution."""

from pathlib import Path
import sys

_PKG_DIR = str(Path(__file__).resolve().parent)
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

import cli

if __name__ == '__main__':
    raise SystemExit(cli.main())
