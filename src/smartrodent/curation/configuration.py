"""Typed settings for the curation scripts, built from an already-loaded mapping.

These frozen dataclasses only name and type what each script already reads,
without pydantic validation: a missing required key still raises ``KeyError``,
and no scalar value accepted today is rejected (the scripts' behaviour is
otherwise deliberately frozen here). An unknown key is rejected, matching the
export configs. ``from_mapping`` keeps the dict access in one place instead
of scattered through each script.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from smartrodent.core.config.settings import reject_unknown_keys


@dataclass(frozen=True)
class DownsamplingConfiguration:
    """Settings for capping species record counts by random downsampling.

    Args:
        input_dir: Root directory holding one species subdirectory per class.
        output_directory: Destination root for the capped records.
        max_images_per_class: Row cap per species; smaller species keep all rows.
        rng_seed: Seed for the random sample, so reruns reproduce the same rows.
    """

    input_dir: Path
    output_directory: Path
    max_images_per_class: int
    rng_seed: int

    @classmethod
    def from_mapping(cls, config: Mapping) -> "DownsamplingConfiguration":
        """Build the settings from a loaded YAML mapping.

        Args:
            config: The script's loaded configuration document.

        Returns:
            The typed downsampling settings.

        Raises:
            KeyError: ``input_dir``, ``output_directory``, or
                ``max_images_per_class`` is missing.
            ValueError: An unrecognized key is present.
        """
        reject_unknown_keys(cls, config)
        return cls(
            input_dir=Path(config["input_dir"]),
            output_directory=Path(config["output_directory"]),
            max_images_per_class=config["max_images_per_class"],
            rng_seed=config.get("rng_seed", 42),
        )


@dataclass(frozen=True)
class MaterializationConfiguration:
    """Settings for partitioning species records into kept and rejected rows.

    Args:
        input_dir: Root directory holding one species subdirectory per class,
            each with a records.csv. Resolved to an absolute path.
        output_directory: Destination root for the kept/rejected partitions.
            Resolved to an absolute path.
        deciding_column_name_start: Prefix identifying the boolean columns
            whose True value rejects a row.

    Attributes:
        dataset_root: Shared root every ``image_path`` is relative to, the
            parent of ``input_dir``.
    """

    input_dir: Path
    output_directory: Path
    deciding_column_name_start: str

    @property
    def dataset_root(self) -> Path:
        """Shared dataset root, the parent of input_dir."""
        return self.input_dir.parent

    @classmethod
    def from_mapping(cls, config: Mapping) -> "MaterializationConfiguration":
        """Build the settings from a loaded YAML mapping.

        Args:
            config: The script's loaded configuration document.

        Returns:
            The typed materialization settings.

        Raises:
            KeyError: ``input_dir`` or ``output_directory`` is missing.
            ValueError: An unrecognized key is present.
        """
        reject_unknown_keys(cls, config)
        return cls(
            input_dir=Path(config["input_dir"]).resolve(),
            output_directory=Path(config["output_directory"]).resolve(),
            deciding_column_name_start=config.get(
                "deciding_column_name_start", "rejected"
            ),
        )


@dataclass(frozen=True)
class ReconciliationConfiguration:
    """Settings for recording human corrections to materialized partitions.

    Args:
        input_directory: Root of original per-partition, per-species records.
            Resolved to an absolute path.
        output_directory: Root of materialized partitions with human-sorted
            images. Resolved to an absolute path.
        relevant_subdirs: Partition subdirectories to reconcile, in order.
        output_columns: Boolean column name to set for each partition, by
            the same position as ``relevant_subdirs``.
        allowed_suffixes: Image file suffixes counted as materialized.

    Attributes:
        dataset_root: Shared root every ``image_path`` is relative to, the
            parent of ``input_directory``.
    """

    input_directory: Path
    output_directory: Path
    relevant_subdirs: tuple[str, ...]
    output_columns: tuple[str, ...]
    allowed_suffixes: tuple[str, ...]

    @property
    def dataset_root(self) -> Path:
        """Shared dataset root, the parent of input_directory."""
        return self.input_directory.parent

    @classmethod
    def from_mapping(cls, config: Mapping) -> "ReconciliationConfiguration":
        """Build the settings from a loaded YAML mapping.

        Args:
            config: The script's loaded configuration document.

        Returns:
            The typed reconciliation settings.

        Raises:
            KeyError: A required configuration key is missing.
            ValueError: ``relevant_subdirs`` and ``output_columns`` contain a
                different number of items, or an unrecognized key is present.
        """
        reject_unknown_keys(cls, config)
        relevant_subdirs = tuple(config["relevant_subdirs"])
        output_columns = tuple(config["output_columns"])
        if len(relevant_subdirs) != len(output_columns):
            raise ValueError(
                "relevant_subdirs and output_columns must contain the same number of items"
            )
        return cls(
            input_directory=Path(config["input_directory"]).resolve(),
            output_directory=Path(config["output_directory"]).resolve(),
            relevant_subdirs=relevant_subdirs,
            output_columns=output_columns,
            allowed_suffixes=tuple(config["allowed_suffixes"]),
        )
