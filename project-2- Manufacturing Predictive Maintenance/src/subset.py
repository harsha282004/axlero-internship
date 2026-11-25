"""Deterministic development subset: a fixed list of 100 machines.

Method: numpy.random.default_rng(42).choice(sorted machineIDs, 100, replace=False), sorted.
Generator output is not guaranteed identical across NumPy versions, so the committed list
below is authoritative; generate_subset_ids() documents and checks the method.
Use for development only: never quote subset results as final model performance.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SUBSET_SEED = 42
SUBSET_SIZE = 100
DEV_SUBSET_IDS = (
    42, 60, 65, 74, 78, 81, 86, 96, 118, 127, 140, 148, 156, 158, 169, 184, 185, 186, 212, 222,
    239, 260, 288, 309, 315, 323, 335, 342, 347, 354, 359, 374, 386, 392, 397, 413, 415, 420, 423,
    430, 432, 446, 451, 456, 461, 465, 471, 476, 480, 507, 518, 524, 553, 592, 594, 597, 621, 634,
    637, 644, 656, 657, 661, 670, 672, 682, 691, 696, 699, 713, 715, 717, 721, 723, 740, 760, 764,
    772, 773, 777, 778, 799, 805, 820, 824, 831, 836, 847, 857, 876, 887, 890, 894, 919, 923, 933,
    951, 964, 965, 980,
)
DEV_SUBSET_SHA256 = "0e9f2c7c83b2f90e75840b1e944a50588b87fc86989f8ac08173c93c39a3f167"


def ids_sha256(ids) -> str:
    return hashlib.sha256(",".join(str(int(i)) for i in ids).encode()).hexdigest()


def generate_subset_ids(all_machine_ids, seed: int = SUBSET_SEED, n: int = SUBSET_SIZE) -> list[int]:
    ids = np.sort(np.asarray(list(all_machine_ids), dtype="int64"))
    return sorted(int(i) for i in np.random.default_rng(seed).choice(ids, n, replace=False))


def dev_subset_ids() -> list[int]:
    """The committed 100 machine IDs, after verifying count, order and checksum."""
    ids = list(DEV_SUBSET_IDS)
    if len(ids) != SUBSET_SIZE or ids != sorted(set(ids)) or ids_sha256(ids) != DEV_SUBSET_SHA256:
        raise ValueError("DEV_SUBSET_IDS was modified: count, order or SHA-256 no longer matches")
    return ids


def filter_to_machines(df: pd.DataFrame, ids) -> pd.DataFrame:
    """Keep every row of the chosen machines; row order is untouched."""
    return df[df["machineID"].isin(list(ids))]


def write_subset_manifest(path: Path) -> dict:
    manifest = {"method": f"numpy.random.default_rng({SUBSET_SEED}).choice(sorted machineIDs, "
                          f"{SUBSET_SIZE}, replace=False), sorted; committed list is authoritative",
                "seed": SUBSET_SEED, "n_machines": SUBSET_SIZE,
                "machine_ids": dev_subset_ids(), "machine_ids_sha256": DEV_SUBSET_SHA256}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))
    return manifest
