"""Where experiment data and results live.

Every script reads its dataset cache and writes its results under one
workspace folder. On Colab this is the mounted Google Drive folder used for
all runs in the papers. Anywhere else, point the environment variable
``GEOQ_WORKSPACE`` at a writable folder before running a script::

    export GEOQ_WORKSPACE=$HOME/geoq_workspace        # Linux / macOS
    $env:GEOQ_WORKSPACE = "D:/geoq_workspace"          # Windows PowerShell

The layout under the workspace is the same everywhere:

    cache/              downloaded datasets and derived covariances
    results/paper1/     Paper 1 result tables
    results/paper2/     Paper 2 result tables
    results/block5/     re-uploading and kernel diagnostics used by Paper 2
"""

from __future__ import annotations

import os
from pathlib import Path

#: Default used for every reported run (Google Colab with Drive mounted).
COLAB_WORKSPACE = "/content/drive/MyDrive/GeoQ_workspace"


def workspace() -> Path:
    """The workspace root, from ``GEOQ_WORKSPACE`` or the Colab default."""
    return Path(os.environ.get("GEOQ_WORKSPACE", COLAB_WORKSPACE)).expanduser()


#: Resolved once at import; scripts use these names directly.
WORKSPACE = workspace()
CACHE_DIR = WORKSPACE / "cache"
