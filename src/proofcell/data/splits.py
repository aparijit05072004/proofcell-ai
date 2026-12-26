"""Leakage-free group splits (Blueprint Phase 2 §4).

Everything derived from one vendor / source document stays in one split, so a model is
never evaluated on pages, crops or scans whose siblings it trained on.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

SPLITS = ("train", "val", "test")


def group_split(
    groups: Iterable[str],
    ratios: Sequence[float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    force_train: Iterable[str] = (),
) -> dict[str, str]:
    """Assign every distinct group to train/val/test with two GroupShuffleSplit passes.

    `force_train` pins groups (e.g. the anchor demo vendor) to the training split.
    """
    unique = sorted(set(groups))
    pinned = [g for g in unique if g in set(force_train)]
    free = [g for g in unique if g not in set(pinned)]
    n_total = len(unique)
    n_val = round(ratios[1] * n_total)
    n_test = round(ratios[2] * n_total)
    if n_val + n_test >= len(free) or n_val == 0 or n_test == 0:
        raise ValueError(f"Too few groups ({n_total}) for ratios {ratios}")
    idx = np.arange(len(free))
    outer = GroupShuffleSplit(n_splits=1, test_size=n_val + n_test, random_state=seed)
    train_idx, holdout_idx = next(outer.split(idx, groups=free))
    holdout = [free[i] for i in holdout_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=n_test, random_state=seed + 1)
    val_idx, test_idx = next(inner.split(np.arange(len(holdout)), groups=holdout))
    assignment = {free[i]: "train" for i in train_idx}
    assignment |= {holdout[i]: "val" for i in val_idx}
    assignment |= {holdout[i]: "test" for i in test_idx}
    assignment |= {g: "train" for g in pinned}
    return assignment


def assert_no_leakage(rows: Iterable[Mapping[str, str]], group_key: str, split_key: str = "split") -> None:
    """Raise if any group appears in more than one split."""
    seen: dict[str, str] = {}
    for row in rows:
        group, split = row[group_key], row[split_key]
        if seen.setdefault(group, split) != split:
            raise AssertionError(f"Group {group!r} appears in both {seen[group]!r} and {split!r}")
