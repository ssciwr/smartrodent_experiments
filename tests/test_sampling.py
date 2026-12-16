"""Sampling of split training records through `sample_records` and `split_records`."""

from pathlib import Path

import pandas as pd
import pytest
from bundle_test_support import move_bundle, write_stage_config, write_stage_records

import smartrodent.curation.oversampling as oversampling_module
from smartrodent.curation.sampling import sample_records
from smartrodent.curation.splitting import split_records


@pytest.mark.parametrize("absolute_input", [False, True])
def test_splitting_and_sampling_preserve_shared_root_paths_without_rebasing(
    bundle, tmp_path, absolute_input
):
    """Metadata-only stages keep the same original-image references verbatim."""
    dataset_root, records_by_species = bundle
    corrected_root = dataset_root / "stage5_corrected"
    for species, records in records_by_species.items():
        directory = corrected_root / "kept" / species
        directory.mkdir(parents=True)
        input_records = records.copy()
        if absolute_input:
            input_records["image_path"] = input_records["image_path"].map(
                lambda path: str(dataset_root / path)
            )
        input_records.to_csv(directory / "records_corrected.csv", index=False)
    split_root = dataset_root / "stage6_split"
    split_config = write_stage_config(
        tmp_path / "split.yaml",
        {
            "paths": {
                "dataset_splitter_input": str(corrected_root),
                "dataset_splitter_output": str(split_root),
                "records_glob": "kept/*/records_corrected.csv",
            },
            "data": {
                "dataset_splitter": {
                    "group_columns": ["id"],
                    "stratify_columns": [],
                    "train_val_test_split": [0.7, 0.15, 0.15],
                    "rng_seed": 42,
                }
            },
        },
    )
    sampled_root = dataset_root / "stage7_sampled"
    sample_config = write_stage_config(
        tmp_path / "sample.yaml",
        {
            "paths": {
                "training_dataset_sampler_input": str(split_root),
                "training_dataset_sampler_output": str(sampled_root),
            },
            "data": {
                "training_dataset_sampler": {
                    "group_columns": ["id"],
                    "stratify_columns": [],
                    "oversampling_rule": "smartrodent.curation.oversampling:compute_oversampling",
                    "rng_seed": 42,
                }
            },
        },
    )

    split_records(split_config)
    sample_records(sample_config)

    moved_root = move_bundle(dataset_root)
    for stage in (split_root.name, sampled_root.name):
        for species, original in records_by_species.items():
            actual = pd.read_csv(moved_root / stage / species / "records.csv")
            assert actual["image_path"].tolist() == original["image_path"].tolist()
            assert set(actual["dataset_split"]) == {"train", "validation", "test"}
            assert all((moved_root / path).is_file() for path in actual["image_path"])


def test_sampling_writes_portable_paths_from_legacy_absolute_records(bundle, tmp_path):
    """Sampling also normalizes absolute inputs without altering their source CSVs."""
    dataset_root, records_by_species = bundle
    split_root = dataset_root / "stage6_split"
    input_records = {}
    for species, records in records_by_species.items():
        frame = records.copy()
        frame["dataset_split"] = ["train", "validation", "test"] * 2
        frame["image_path"] = frame["image_path"].map(
            lambda path: str(dataset_root / path)
        )
        input_records[species] = frame
    write_stage_records(split_root, input_records)
    sampled_root = dataset_root / "stage7_sampled"
    config = write_stage_config(
        tmp_path / "sample_legacy.yaml",
        {
            "paths": {
                "training_dataset_sampler_input": str(split_root),
                "training_dataset_sampler_output": str(sampled_root),
            },
            "data": {
                "training_dataset_sampler": {
                    "group_columns": ["id"],
                    "stratify_columns": [],
                    "oversampling_rule": "smartrodent.curation.oversampling:compute_oversampling",
                }
            },
        },
    )

    sample_records(config)

    moved_root = move_bundle(dataset_root)
    for species, original in records_by_species.items():
        actual = pd.read_csv(moved_root / sampled_root.name / species / "records.csv")
        assert actual["image_path"].tolist() == original["image_path"].tolist()
        assert all((moved_root / path).is_file() for path in actual["image_path"])
        pd.testing.assert_frame_equal(
            pd.read_csv(moved_root / split_root.name / species / "records.csv"),
            input_records[species],
        )


def test_sample_snapshots_the_oversampling_rule_source(bundle, tmp_path):
    """The source defining the configured rule is copied, for traceability (U6)."""
    dataset_root, records_by_species = bundle
    split_root = dataset_root / "stage6_split"
    input_records = {}
    for species, records in records_by_species.items():
        frame = records.copy()
        frame["dataset_split"] = (["train", "validation", "test"] * 2)[: len(frame)]
        input_records[species] = frame
    write_stage_records(split_root, input_records)
    sampled_root = dataset_root / "stage7_sampled"
    config = write_stage_config(
        tmp_path / "sample.yaml",
        {
            "paths": {
                "training_dataset_sampler_input": str(split_root),
                "training_dataset_sampler_output": str(sampled_root),
            },
            "data": {
                "training_dataset_sampler": {
                    "group_columns": ["id"],
                    "stratify_columns": [],
                    "oversampling_rule": "smartrodent.curation.oversampling:compute_oversampling",
                }
            },
        },
    )

    sample_records(config)

    snapshot = sampled_root / "oversampling.py"
    assert snapshot.is_file()
    assert snapshot.read_bytes() == Path(oversampling_module.__file__).read_bytes()
