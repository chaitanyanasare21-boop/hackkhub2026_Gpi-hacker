"""Split-by-perturbation assignment (stratified by network community) + leakage guards.

Hard invariant: held-out knockdowns (val / calib / test) are never visible to the
model during training or hyperparameter selection. Splits are always by
perturbation, never by cell.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

HELDOUT_SPLITS = ("val", "calib", "test")
ALL_SPLITS = ("train", "val", "calib", "test")


class SplitLeakageError(AssertionError):
    """Raised when a held-out perturbation leaks into training or vice versa."""


def assign_splits(
    perturbations: pd.DataFrame,
    fractions: dict[str, float],
    seed: int,
) -> pd.DataFrame:
    """Assign train/val/calib/test per perturbation, stratified by target community.

    ``perturbations`` needs columns: perturbation_id, target_gene_id, community.
    Mutates nothing; returns a copy with a ``split`` column.
    """
    df = perturbations.copy().reset_index(drop=True)
    rng = np.random.default_rng(seed + 1009)
    split_col = np.empty(len(df), dtype=object)
    eval_splits = [k for k in ("test", "val", "calib") if k in fractions]

    for community in sorted(df["community"].unique()):
        idx = df.index[df["community"] == community].to_numpy().copy()
        rng.shuffle(idx)
        n = len(idx)

        queue = list(eval_splits) + ["train"]
        quotas: dict[str, float] = {name: float(fractions.get(name, 0.0)) for name in eval_splits}
        quotas["train"] = max(0.0, 1.0 - sum(quotas.values()))

        counts: dict[str, int] = {}
        remainders: list[tuple[float, str]] = []
        assigned = 0
        for name in queue:
            raw = quotas[name] * n
            c = int(np.floor(raw))
            counts[name] = c
            remainders.append((raw - c, name))
            assigned += c
        left = n - assigned
        # Largest-remainder rounding across all four splits (train included).
        remainders.sort(key=lambda t: (-t[0], queue.index(t[1])))
        for k in range(left):
            counts[remainders[k % len(remainders)][1]] += 1

        # Guarantee at least one training perturbation per community when possible.
        if n >= 2 and counts["train"] == 0:
            donor = max(("test", "val", "calib"), key=lambda s: counts.get(s, 0))
            if counts.get(donor, 0) > 0:
                counts[donor] -= 1
                counts["train"] += 1
        # Guarantee a test perturbation per community when community is large enough.
        if n >= 6 and counts.get("test", 0) == 0:
            donor = "train" if counts["train"] > 1 else max(("val", "calib"), key=lambda s: counts.get(s, 0))
            if counts.get(donor, 0) > 1 or donor != "train":
                counts[donor] -= 1
                counts["test"] = counts.get("test", 0) + 1

        cursor = 0
        for name in list(eval_splits) + ["train"]:
            c = counts.get(name, 0)
            split_col[idx[cursor : cursor + c]] = name
            cursor += c
        if cursor != n:
            raise RuntimeError(f"split allocation mismatch for community {community}: {cursor} != {n}")

    df["split"] = split_col
    assert_no_split_leakage(df)
    return df


def assert_no_split_leakage(perturbations: pd.DataFrame) -> None:
    """Validate global split invariants on a perturbations table with a ``split`` column."""
    if perturbations["perturbation_id"].duplicated().any():
        dups = perturbations.loc[perturbations["perturbation_id"].duplicated(), "perturbation_id"].tolist()
        raise SplitLeakageError(f"duplicate perturbation ids across splits: {dups[:5]}")
    unknown = set(perturbations["split"].unique()) - set(ALL_SPLITS)
    if unknown:
        raise SplitLeakageError(f"unknown split labels: {sorted(unknown)}")
    train_targets = set(perturbations.loc[perturbations["split"] == "train", "target_gene_id"].astype(int))
    for name in HELDOUT_SPLITS:
        held = set(perturbations.loc[perturbations["split"] == name, "target_gene_id"].astype(int))
        overlap = train_targets & held
        if overlap:
            raise SplitLeakageError(
                f"held-out split {name!r} shares target genes with train: {sorted(overlap)[:5]}"
            )
    # A target gene may appear in at most one split overall.
    per_target = perturbations.groupby(perturbations["target_gene_id"].astype(int))["split"].nunique()
    if (per_target > 1).any():
        bad = per_target[per_target > 1].index.tolist()
        raise SplitLeakageError(f"target genes appear in multiple splits: {bad[:5]}")


def check_ids_respect_split(
    train_ids: Iterable[str],
    perturbations: pd.DataFrame,
    allowed_splits: tuple[str, ...] = ("train",),
) -> None:
    """Raise if any id used for fitting belongs to a disallowed split."""
    split_of = dict(zip(perturbations["perturbation_id"], perturbations["split"]))
    bad = [pid for pid in train_ids if split_of.get(pid) not in allowed_splits]
    if bad:
        raise SplitLeakageError(
            f"{len(bad)} held-out perturbation(s) leaked into fitting, e.g. {bad[:5]}"
        )


def split_ids(perturbations: pd.DataFrame, split: str) -> list[str]:
    return perturbations.loc[perturbations["split"] == split, "perturbation_id"].tolist()
