"""Discover, read, anchor and write species record trees.

The convention used throughout acquisition, curation and cropping: one
directory per species, each holding a ``records.csv`` whose ``image_path``
column is relative to a shared dataset root (not to the species directory
itself), so the whole tree can be moved as one bundle without rewriting any
path. These are reusable primitives; each caller composes them with its own
discovery pattern, iteration order and resolution strictness (S2) rather than
being forced onto one fixed policy.

``discover`` serves callers that only need the records.csv files themselves
(the ``filter`` and ``split`` CLI commands, ``curation.downsampling``).
Callers that must also notice a species directory with no records.csv yet
(``curation.materialization``, ``curation.reconciliation``) keep their own
directory-iteration loop, since a glob silently skips what is not there.
"""

import os
from pathlib import Path

import pandas as pd


def discover(
    root: Path, pattern: str = "*/records.csv", *, sort: bool = True
) -> list[Path]:
    """Find every species' records.csv under a root directory.

    Args:
        root: Directory holding one subdirectory per species.
        pattern: Glob pattern, relative to root, matching each species' file.
        sort: Return paths in sorted order; some callers rely on this for
            reproducible iteration, others do not need it.

    Returns:
        Matching paths, sorted unless ``sort`` is False.
    """
    paths = root.glob(pattern)
    return sorted(paths) if sort else list(paths)


def read(path: Path) -> pd.DataFrame:
    """Read one species' records.csv, keeping row order and every column.

    Args:
        path: The records.csv file.

    Returns:
        The records, unmodified (paths are not yet anchored).

    Raises:
        FileNotFoundError: The file does not exist.
    """
    return pd.read_csv(path)


def anchor(
    records: pd.DataFrame,
    dataset_root: Path,
    *,
    strict: bool = True,
    na_action: str | None = None,
) -> pd.DataFrame:
    """Resolve ``image_path`` to an absolute path under the shared dataset root.

    Args:
        records: Records with ``image_path`` relative to ``dataset_root``.
        dataset_root: Shared root every ``image_path`` is relative to.
        strict: Require each resolved path to exist (``Path.resolve(strict=...)``
            semantics); some callers check existence themselves and pass False.
        na_action: Forwarded to ``Series.map``; pass ``"ignore"`` to keep a
            missing value missing instead of resolving it (a caller that
            defers validating missing paths to a later stage, e.g. a VLM
            filter reporting invalid records itself).

    Returns:
        A copy of ``records`` with ``image_path`` replaced by absolute paths.

    Raises:
        FileNotFoundError: ``strict`` is True and a present path does not exist.
    """
    records = records.copy()
    records["image_path"] = records["image_path"].map(
        lambda path: str((dataset_root / path).resolve(strict=strict)),
        na_action=na_action,
    )
    return records


def relativize(
    records: pd.DataFrame, dataset_root: Path, *, na_action: str | None = None
) -> pd.DataFrame:
    """Return ``image_path`` relative to the shared dataset root (the inverse of ``anchor``).

    Args:
        records: Records with an absolute or already-anchored ``image_path``.
        dataset_root: Shared root to express every path relative to.
        na_action: Forwarded to ``Series.map``; pass ``"ignore"`` to keep a
            missing value missing instead of relativizing it.

    Returns:
        A copy of ``records`` with ``image_path`` replaced by root-relative paths.
    """
    records = records.copy()
    records["image_path"] = records["image_path"].map(
        lambda path: os.path.relpath(path, dataset_root), na_action=na_action
    )
    return records


def write(records: pd.DataFrame, path: Path) -> None:
    """Write one species' records.csv, creating its directory if needed.

    Args:
        records: Records to write, with ``image_path`` already relativized.
        path: Destination records.csv file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    records.to_csv(path, index=False)
