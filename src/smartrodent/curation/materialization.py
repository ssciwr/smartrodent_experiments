"""Partition species records into kept and rejected rows, and symlink their images."""

import os
from pathlib import Path

from smartrodent.core import records
from smartrodent.curation.configuration import MaterializationConfiguration


def materialize(configuration: MaterializationConfiguration) -> None:
    """Partition every species' records.csv into kept and rejected rows.

    Only records.csv in each species directory is processed; other CSVs are
    ignored. Each output partition stores records.csv under the species
    directory and image symlinks in its imgs subdirectory. Rerunning after a
    row's deciding flags changed deletes that row's symlink from its previous
    partition, so the two partitions never disagree with their own
    records.csv.

    Args:
        configuration: Validated materialization settings.

    Raises:
        ValueError: A species' records are missing the image_path column, it
            contains a null value, or no column matches
            ``deciding_column_name_start``.
        FileNotFoundError: A species directory has no records.csv, or an
            image path does not exist under the dataset root.
        FileExistsError: An output image conflicts with an existing entry.
    """
    for species_dir in configuration.input_dir.iterdir():
        if not species_dir.is_dir():
            continue
        frame = records.read(species_dir / "records.csv")
        if "image_path" not in frame.columns:
            raise ValueError(
                f"{species_dir / 'records.csv'}: missing image_path column"
            )
        if frame["image_path"].isna().any():
            raise ValueError(
                f"{species_dir / 'records.csv'}: image_path values must not be null"
            )
        # The anchored (absolute, existence-checked) paths build symlinks below;
        # the relativized frame is what gets written to records.csv. Keeping
        # both avoids re-deriving and re-resolving the same path twice (V15).
        anchored = records.anchor(frame, configuration.dataset_root)
        frame = records.relativize(anchored, configuration.dataset_root)

        deciding_cols = [
            column
            for column in frame.columns
            if column.startswith(configuration.deciding_column_name_start)
        ]
        if not deciding_cols:
            raise ValueError(
                f"{species_dir / 'records.csv'}: no column starts with "
                f"{configuration.deciding_column_name_start!r}"
            )
        # CSVs with missing flags may load booleans as text. Only an explicit
        # True rejects a row; missing flags do not imply rejection.
        rejected = (
            frame[deciding_cols]
            .apply(
                lambda column: (
                    column.astype("string").str.strip().str.lower().eq("true")
                )
            )
            .any(axis=1)
        )

        for partition, mask in (("kept", ~rejected), ("rejected", rejected)):
            output_dir = configuration.output_directory / partition / species_dir.name
            # Separate image links from metadata, even for empty partitions.
            image_dir = output_dir / "imgs"
            image_dir.mkdir(parents=True, exist_ok=True)
            filtered = frame.loc[mask]
            sources = [Path(path) for path in anchored.loc[mask, "image_path"]]
            expected_names = {source.name for source in sources}
            # A row moved to a different partition since the last run leaves a
            # stale link here; prune it so the two partitions never disagree
            # with their own records.csv (B2). Only symlinks are pruned, never
            # a plain file, so an unrelated or human-added file is untouched.
            for existing in image_dir.iterdir():
                if existing.is_symlink() and existing.name not in expected_names:
                    existing.unlink()
            for source in sources:
                _symlink_image(source, image_dir / source.name)
            records.write(filtered, output_dir / "records.csv")


def _symlink_image(source: Path, destination: Path) -> None:
    """Create a link without overwriting files or links to other images."""
    # Duplicate rows and repeated runs may request the same link again.
    if destination.is_symlink() and destination.resolve() == source:
        return
    elif destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Conflicting output image: {destination}")
    else:
        destination.symlink_to(os.path.relpath(source, destination.parent))
