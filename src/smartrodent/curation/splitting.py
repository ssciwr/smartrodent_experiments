"""Split configured per-species metadata into train, validation, and test rows."""

import shutil
from pathlib import Path

import yaml

from smartrodent.core import records


def split_records(config_path: Path) -> None:
    """Split configured per-species records and write annotated CSV files.

    Each input CSV's parent directory names its species. Outputs remain
    ``<output>/<species>/records.csv``, independent of the input layout.

    Args:
        config_path: YAML file containing splitter paths, the required
            ``paths.records_glob``, and splitter settings.

    Raises:
        KeyError: A required configuration key is missing.
        FileNotFoundError: The configuration, input root, or matching records
            are missing.
        NotADirectoryError: The input root is not a directory.
        ValueError: The glob is invalid, matches a non-file, selects multiple
            CSVs for a species, or the splitter rejects the metadata.
    """
    # Imported here, not at module level, so a test's monkeypatch of
    # dataset_splitting.DatasetSplitter is picked up on every call.
    from smartrodent.curation.dataset_splitting import DatasetSplitter

    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    input_root = Path(document["paths"]["dataset_splitter_input"])
    dataset_root = input_root.resolve().parent
    output_root = Path(document["paths"]["dataset_splitter_output"])
    paths_by_species = _discover_species_records(
        input_root, document["paths"]["records_glob"]
    )
    records_by_species = {
        species: records.read(records_path)
        for species, records_path in paths_by_species.items()
    }
    output_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, output_root / config_path.name)
    split_frames = DatasetSplitter.from_yaml(config_path).split(records_by_species)

    for species, frame in split_frames.items():
        if "image_path" in frame.columns:
            # na_action="ignore" preserves missing paths without warnings;
            # metadata splitting does not validate image availability.
            frame = records.relativize(
                records.anchor(frame, dataset_root, strict=False, na_action="ignore"),
                dataset_root,
                na_action="ignore",
            )
        records.write(frame, output_root / species / "records.csv")


def _discover_species_records(input_root: Path, records_glob: str) -> dict[str, Path]:
    """Find one metadata file per species, named by its immediate parent directory.

    Patterns are relative to the input root. Validate all matches before any
    output writes so broad globs cannot silently replace a species' metadata.
    """
    if not isinstance(records_glob, str) or not records_glob.strip():
        raise ValueError("records_glob must be a nonempty string")
    pattern_path = Path(records_glob)
    if pattern_path.is_absolute() or ".." in pattern_path.parts:
        raise ValueError("records_glob must be relative to the input root")
    if not input_root.exists():
        raise FileNotFoundError(
            f"Splitter input directory does not exist: {input_root}"
        )
    if not input_root.is_dir():
        raise NotADirectoryError(f"Splitter input is not a directory: {input_root}")

    records_paths = records.discover(input_root, records_glob)
    if not records_paths:
        raise FileNotFoundError(
            f"No records match {records_glob!r} in input directory {input_root}"
        )

    paths_by_species = {}
    for records_path in records_paths:
        if not records_path.is_file():
            raise ValueError(
                f"Records glob matched a path that is not a file: {records_path}"
            )
        # Directory names preserve species labels, including spaces, across layouts.
        species = records_path.parent.name
        if species in paths_by_species:
            raise ValueError(
                f"Multiple records files for species {species!r}: "
                f"{paths_by_species[species]} and {records_path}"
            )
        paths_by_species[species] = records_path
    return paths_by_species
