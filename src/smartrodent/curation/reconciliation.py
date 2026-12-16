"""Record human corrections to materialized kept/rejected images."""

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from smartrodent.core import records
from smartrodent.curation.configuration import ReconciliationConfiguration


def reconcile(configuration: ReconciliationConfiguration) -> None:
    """Record human image decisions in parameterized corrected-record files.

    For each configured input subdirectory and output column, select source
    records whose images remain in the corresponding materialized image
    directory. Validate every partition before writing any corrected records:
    materialized images must have source records, and a species image may not
    occur in more than one configured partition. An empty materialized
    directory is not an error — it means nothing was sorted into that
    partition yet.

    Args:
        configuration: Validated reconciliation settings.

    Raises:
        FileNotFoundError: A materialized image's symlink target is missing.
        KeyError: A required record column is missing.
        ValueError: A species' records.csv is missing, partitions overlap, or
            a materialized image has no original record.
    """
    corrected_paths_by_species: dict[str, set[str]] = {}
    pending_outputs: list[tuple[pd.DataFrame, Path]] = []
    allowed_suffixes = {suffix.lower() for suffix in configuration.allowed_suffixes}

    # Validate all configured partitions before writing any corrected records.
    for subdir, output_column in zip(
        configuration.relevant_subdirs, configuration.output_columns, strict=True
    ):
        original_dir = configuration.input_directory / subdir
        for original_species_dir in tqdm(sorted(original_dir.iterdir())):
            original_records_path = original_species_dir / "records.csv"
            if not original_records_path.is_file():
                raise ValueError(
                    f"Error, records not found for original path {original_species_dir}"
                )
            # Humans move images between partitions, so an image sorted into
            # this partition may come from any configured partition's records.
            own_records = records.read(original_records_path)
            original_records = pd.concat(
                [own_records]
                + [
                    records.read(path)
                    for source_subdir in configuration.relevant_subdirs
                    if source_subdir != subdir
                    and (
                        path := configuration.input_directory
                        / source_subdir
                        / original_species_dir.name
                        / "records.csv"
                    ).is_file()
                ],
                ignore_index=True,
            ).reindex(columns=own_records.columns)
            original_records = records.anchor(
                original_records, configuration.dataset_root
            )

            corrected_img_dir = (
                configuration.output_directory
                / subdir
                / original_species_dir.name
                / "imgs"
            )
            materialized_images = [
                str(path.resolve(strict=True))
                for path in corrected_img_dir.iterdir()
                if path.suffix.lower() in allowed_suffixes
            ]
            corrected = original_records.loc[
                original_records["image_path"].isin(materialized_images), :
            ].copy()

            _validate_associations(original_records, materialized_images)

            species_paths = corrected_paths_by_species.setdefault(
                original_species_dir.name, set()
            )
            corrected_paths = set(corrected["image_path"])
            if species_paths.intersection(corrected_paths):
                raise ValueError(
                    "Error, some images are assigned to more than one partition"
                )
            species_paths.update(corrected_paths)

            corrected[output_column] = True
            corrected[f"not_{output_column}"] = False
            pending_outputs.append(
                (corrected, corrected_img_dir.parent / "records_corrected.csv")
            )

    for corrected, output_path in pending_outputs:
        # Absolute identities are used only for association validation, not storage.
        corrected = records.relativize(corrected, configuration.dataset_root)
        corrected.to_csv(output_path)


def _validate_associations(
    original_records: pd.DataFrame, materialized_images: list[str]
) -> None:
    """Reject materialized images absent from the source or a missing association column.

    The corrected records are a row-subset of ``original_records`` selected
    by ``image_path``, so once the required columns exist on this frame, every
    corrected association is guaranteed to be present in the original — no
    separate re-comparison is needed.

    Raises:
        KeyError: A required association column is missing.
        ValueError: A materialized image has no original record.
    """
    original_images = set(original_records["image_path"])
    if set(materialized_images).difference(original_images):
        raise ValueError(
            "Association between a materialized image and its original record is missing"
        )

    association_columns = ["id", "photo.id", "image_path"]
    missing = [
        column
        for column in association_columns
        if column not in original_records.columns
    ]
    if missing:
        raise KeyError(f"Missing association column(s): {missing}")
