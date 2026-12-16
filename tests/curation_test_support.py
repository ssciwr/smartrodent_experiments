"""Helpers and fixtures shared by the curation test modules."""

import pandas as pd
import pytest
import yaml


def read_document(config_path):
    """Load the YAML configuration document stored in ``config_path``."""
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def write_materialize_config(
    input_dir, output_directory=None, deciding_prefix="rejected"
):
    """Write an isolated materialization config beside the input directory."""
    config_path = input_dir.parent / "materialize.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "input_dir": str(input_dir),
                "output_directory": str(output_directory or input_dir.parent),
                "deciding_column_name_start": deciding_prefix,
            }
        ),
        encoding="utf-8",
    )
    return config_path


def prepare_materialization(tmp_path, flags=None):
    """Create an input CSV and real images outside the output directories."""
    species_dir = tmp_path / "filtered" / "mouse"
    species_dir.mkdir(parents=True)
    images = tmp_path / "images"
    images.mkdir()
    paths = [images / f"image_{index}.jpg" for index in range(4)]
    for path in paths:
        path.write_bytes(b"image")
    records = pd.DataFrame(
        {
            "image_path": [str(path) for path in paths],
            "photo_id": [1, 2, 3, 4],
            "rejected_animal": [False, True, False, True],
            "rejected_bird": [False, False, True, True],
            "rejected_snake": [False, False, False, False],
            "kept_animal": [True, True, False, False],
            "kept_bird": [False, True, True, False],
            "kept_snake": [True, False, True, False],
        }
    )
    if flags is not None:
        records["rejected_animal"] = flags
        records = records.drop(columns=["rejected_bird", "rejected_snake"])
    csv_path = species_dir / "records.csv"
    records.to_csv(csv_path, index=False)
    return csv_path, records, paths


@pytest.fixture
def reconciliation(tmp_path):
    """Create source records and materialized images for two configured stages."""
    input_root = tmp_path / "original"
    output_root = tmp_path / "corrected"
    originals = {}

    for offset, subdir in enumerate(("kept", "rejected")):
        source = input_root / subdir / "mouse"
        source.mkdir(parents=True)
        selected = source / f"{subdir}_selected.jpg"
        omitted = source / f"{subdir}_omitted.jpg"
        selected.write_bytes(b"selected image")
        omitted.write_bytes(b"omitted image")

        original = pd.DataFrame(
            {
                "id": [10 + offset, 20 + offset],
                "photo.id": [1 + offset, 2 + offset],
                "image_path": [str(selected), str(omitted)],
                f"{subdir}_animal": [False, True],
            }
        )
        original.to_csv(source / "records.csv", index=False)
        originals[subdir] = original

        destination = output_root / subdir / "mouse" / "imgs"
        destination.mkdir(parents=True)
        (destination / selected.name).symlink_to(selected)

    config = tmp_path / "reconcile.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "input_directory": str(input_root),
                "output_directory": str(output_root),
                "relevant_subdirs": ["kept", "rejected"],
                "output_columns": ["kept_human", "rejected_human"],
                "allowed_suffixes": [".jpg"],
            }
        ),
        encoding="utf-8",
    )
    return config, originals


def write_species_records(root, species, n):
    """Write ``input/<species>/records.csv`` with ``n`` rows under ``root``."""
    path = root / "input" / species / "records.csv"
    path.parent.mkdir(parents=True)
    records = pd.DataFrame(
        {"id": range(n), "image_path": [f"{i}.jpg" for i in range(n)]}
    )
    records.to_csv(path, index=False)
    return records
