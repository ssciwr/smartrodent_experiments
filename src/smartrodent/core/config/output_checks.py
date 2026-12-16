"""Protect the actual paths used by writers from input collisions.

Structural, not a dependency on ``core.output_paths.RunArtifacts``: this module is the
base of ``core`` (5.1) and must import no other project module, so it describes what it
needs from a run's artifacts as a ``Protocol`` instead.
"""

import shutil
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Protocol


class _ArtifactPaths(Protocol):
    """What `validate_output_paths` needs from a run's artifact paths."""

    directory: Path
    paths: tuple[Path, ...]


def validate_output_paths(
    runs: Sequence[_ArtifactPaths],
    datasets: Iterable[Path | None] = (),
    sources: Iterable[Path | None] = (),
    files: Iterable[Path] = (),
) -> None:
    """Protect the actual paths used by writers from input collisions.

    Args:
        runs: Per-run artifact paths with disjoint output directories.
        datasets: Input splits that an output may not be inside, including aliases.
        sources: Input files that no output may overwrite.
        files: Further files a writer produces, such as a pipeline's summaries;
            they are guarded like the run artifacts.

    Raises:
        ValueError: Outputs overlap, lie inside data, or collide with an input.
    """
    directories = [run.directory.resolve() for run in runs]
    for index, directory in enumerate(directories):
        if any(
            directory.is_relative_to(other) or other.is_relative_to(directory)
            for other in directories[index + 1 :]
        ):
            raise ValueError("output_directory paths must not overlap")

    inputs = [Path(path).resolve() for path in datasets if path is not None]
    if any(
        directory.is_relative_to(split) for directory in directories for split in inputs
    ):
        raise ValueError("output_directory must be outside the input datasets")

    source_paths = {Path(path).resolve() for path in sources if path is not None}
    for path in [*(path for run in runs for path in run.paths), *files]:
        resolved = path.resolve()
        if any(resolved.is_relative_to(split) for split in inputs):
            raise ValueError(f"Output artifact {path} points into an input dataset")
        if resolved in source_paths:
            raise ValueError(f"Output artifact {path} collides with source {resolved}")
        # Checking the link count protects input files without scanning entire splits.
        if resolved.is_file() and resolved.stat().st_nlink > 1:
            raise ValueError(
                f"Output artifact {path} is hardlinked and could overwrite an input"
            )


def snapshot_config(config_path: Path, output_path: Path) -> None:
    """Copy a YAML configuration into an output directory for provenance (A2).

    A download can always be traced back to the configuration that produced it.

    Args:
        config_path: Source YAML file to snapshot.
        output_path: Destination directory; the file keeps its original name.
    """
    config_path = Path(config_path).expanduser().resolve()
    destination = Path(output_path).resolve() / config_path.name
    if config_path != destination:
        shutil.copy2(config_path, destination)
