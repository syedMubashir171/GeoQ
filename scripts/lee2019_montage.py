"""Channel montages for Lee2019_MI.

The covariance files from lee2019_prepare.py hold all 62 EEG channels in
MOABB's order. The channel names are not stored in them, so
lee2019_diagnose.py reads them once from subject 1 and saves them next to
the covariance files as channels.json.

MOTOR20 is the 20-electrode sensorimotor montage that Lee et al. (2019,
GigaScience) themselves used for their motor-imagery analysis. Its tangent
space has 210 dimensions, close to the 253 of BCI IV 2a, so the reduction to
eight qubits discards a similar share of the input as on the main datasets.
A montage's covariance is the matching submatrix of the 62-channel OAS
estimate; lee2019_diagnose.py measures how far this is from re-estimating
OAS on the 20 channels directly.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MOTOR20 = (
    "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
)  # fmt: skip

MONTAGES = {"all62": None, "motor20": MOTOR20}


def channel_index(data_dir: Path, montage: str) -> np.ndarray | None:
    """Positions of the montage's channels, or None for all 62."""
    names = MONTAGES[montage]
    if names is None:
        return None
    path = data_dir / "channels.json"
    if not path.exists():
        raise SystemExit(f"{path} missing; run lee2019_diagnose.py first.")
    channels = json.loads(path.read_text())
    missing = [n for n in names if n not in channels]
    if missing:
        raise SystemExit(f"Channels not in Lee2019_MI: {missing}")
    return np.array([channels.index(n) for n in names])


def select(covariances: np.ndarray, index: np.ndarray | None) -> np.ndarray:
    """Restrict covariance matrices to a montage."""
    if index is None:
        return covariances
    return covariances[:, index][:, :, index]
