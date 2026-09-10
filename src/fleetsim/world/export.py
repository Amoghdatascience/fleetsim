"""Export the travel-time matrix in a form Go can read.

Go has no npz reader, and adding one is not the interesting part of this
project. The format is deliberately trivial: a short header and two float32
arrays in C order, little-endian. Both sides can read it in twenty lines, and a
mismatch shows up immediately as a magic or shape error rather than as silently
wrong travel times.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from fleetsim import config
from fleetsim.world.travel_time import TravelTimeMatrix

MAGIC = b"FLTM"
VERSION = 1
DEFAULT_PATH = config.ROOT / "dispatchd" / "travel_time.bin"


def write(matrix: TravelTimeMatrix, path: Path | None = None) -> Path:
    path = Path(path or DEFAULT_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    Z, H = matrix.n_zones, matrix.seconds.shape[2]
    with open(path, "wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<III", VERSION, Z, H))
        fh.write(np.ascontiguousarray(matrix.seconds, dtype="<f4").tobytes())
        fh.write(np.ascontiguousarray(matrix.miles, dtype="<f4").tobytes())
        fh.write(np.ascontiguousarray(matrix.zone_ids, dtype="<i4").tobytes())
    return path


def read(path: Path | None = None):
    """Read it back. Used by the parity harness to prove both sides agree on
    the bytes before anything is concluded about the solvers."""
    path = Path(path or DEFAULT_PATH)
    with open(path, "rb") as fh:
        if fh.read(4) != MAGIC:
            raise ValueError(f"{path}: not a travel-time matrix")
        version, Z, H = struct.unpack("<III", fh.read(12))
        if version != VERSION:
            raise ValueError(f"{path}: version {version}, expected {VERSION}")
        seconds = np.frombuffer(fh.read(Z * Z * H * 4), dtype="<f4").reshape(Z, Z, H)
        miles = np.frombuffer(fh.read(Z * Z * 4), dtype="<f4").reshape(Z, Z)
        zone_ids = np.frombuffer(fh.read(Z * 4), dtype="<i4")
    return seconds, miles, zone_ids
