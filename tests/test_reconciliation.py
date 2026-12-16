"""Tests for reconciling human-sorted images with their source records."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pytest
import yaml
from bundle_test_support import move_bundle, write_stage_config, write_stage_records
from curation_test_support import read_document
from hypothesis import given
from hypothesis import strategies as st

from smartrodent.curation.configuration import ReconciliationConfiguration
from smartrodent.curation.reconciliation import reconcile


def run_reconcile(config_path):
    """Run `reconcile` on the configuration document stored in `config_path`."""
    return reconcile(
        ReconciliationConfiguration.from_mapping(read_document(config_path))
    )


def test_reconciliation_records_human_decisions_and_preserves_originals(
    tmp_path, reconciliation
):
    config, originals = reconciliation

    run_reconcile(config)

    output_columns = {"kept": "kept_human", "rejected": "rejected_human"}
    for subdir, original in originals.items():
        output = tmp_path / "corrected" / subdir / "mouse"
        corrected = pd.read_csv(output / "records_corrected.csv", index_col=0)
        expected = original.iloc[[0]].copy()
        expected["image_path"] = expected["image_path"].map(
            lambda path: str(Path(path).relative_to(tmp_path))
        )
        output_column = output_columns[subdir]
        expected[output_column] = True
        expected[f"not_{output_column}"] = False
        pd.testing.assert_frame_equal(corrected, expected)
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp_path / "original" / subdir / "mouse" / "records.csv"),
            original,
        )


def test_image_moved_between_partitions_is_recorded(tmp_path, reconciliation):
    """A human moving a rejected image into kept is the correction to record."""
    config, originals = reconciliation
    moved = Path(originals["rejected"].loc[1, "image_path"])
    (tmp_path / "corrected" / "kept" / "mouse" / "imgs" / moved.name).symlink_to(moved)

    run_reconcile(config)

    kept = pd.read_csv(
        tmp_path / "corrected" / "kept" / "mouse" / "records_corrected.csv",
        index_col=0,
    )
    assert str(moved.relative_to(tmp_path)) in set(kept["image_path"])
    assert kept["kept_human"].all()


@pytest.mark.parametrize("subdir", ["kept", "rejected"])
def test_empty_materialized_partition_is_allowed(tmp_path, reconciliation, subdir):
    """An empty materialized directory is consistent, not an error (D6)."""
    config, _ = reconciliation
    image = (
        tmp_path / "corrected" / subdir / "mouse" / "imgs" / f"{subdir}_selected.jpg"
    )
    image.unlink()

    run_reconcile(config)

    corrected = pd.read_csv(
        tmp_path / "corrected" / subdir / "mouse" / "records_corrected.csv",
        index_col=0,
    )
    assert corrected.empty


@pytest.mark.parametrize("suffix", [".JPG", ".Jpg", ".jPG"])
def test_materialized_image_suffix_is_matched_case_insensitively(
    tmp_path, reconciliation, suffix
):
    """B1: allowed_suffixes match regardless of the materialized file's case."""
    config, originals = reconciliation
    omitted = Path(originals["kept"].loc[1, "image_path"])
    renamed = omitted.with_suffix(suffix)
    omitted.rename(renamed)
    original_source = tmp_path / "original" / "kept" / "mouse" / "records.csv"
    original = pd.read_csv(original_source)
    original.loc[1, "image_path"] = str(renamed)
    original.to_csv(original_source, index=False)
    (tmp_path / "corrected" / "kept" / "mouse" / "imgs" / renamed.name).symlink_to(
        renamed
    )

    run_reconcile(config)

    corrected = pd.read_csv(
        tmp_path / "corrected" / "kept" / "mouse" / "records_corrected.csv",
        index_col=0,
    )
    assert renamed.name in {Path(path).name for path in corrected["image_path"]}


def test_image_in_multiple_subdirs_is_rejected(tmp_path, reconciliation):
    config, originals = reconciliation
    shared_image = Path(originals["kept"].loc[0, "image_path"])
    rejected_source = tmp_path / "original" / "rejected" / "mouse" / "records.csv"
    rejected = pd.read_csv(rejected_source)
    rejected.loc[0, "image_path"] = str(shared_image)
    rejected.to_csv(rejected_source, index=False)

    rejected_imgs = tmp_path / "corrected" / "rejected" / "mouse" / "imgs"
    (rejected_imgs / "rejected_selected.jpg").unlink()
    (rejected_imgs / shared_image.name).symlink_to(shared_image)

    with pytest.raises(ValueError, match="more than one partition"):
        run_reconcile(config)


@given(
    st.lists(
        st.tuples(
            st.integers(min_value=1, max_value=1_000_000),
            st.integers(min_value=1, max_value=1_000_000),
            st.sampled_from(["mouse_1.jpg", "mouse_2.jpg", "mouse_3.jpg"]),
        ),
        min_size=1,
        max_size=10,
    )
)
def test_reconciliation_preserves_original_associations(rows):
    """Every materialized association must be copied unchanged from records.csv."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "original" / "kept" / "mouse"
        destination = root / "corrected" / "kept" / "mouse" / "imgs"
        source.mkdir(parents=True)
        destination.mkdir(parents=True)

        image_root = root / "images"
        image_root.mkdir()
        image_paths = {}
        for image_name in {row[2] for row in rows}:
            image = image_root / image_name
            image.write_bytes(b"image")
            image_paths[image_name] = str(image.resolve())

        original = pd.DataFrame(
            [(row[0], row[1], image_paths[row[2]]) for row in rows],
            columns=["id", "photo.id", "image_path"],
        )
        original.to_csv(source / "records.csv", index=False)

        selected_image = Path(image_paths[rows[0][2]])
        (destination / selected_image.name).symlink_to(selected_image)
        config = root / "reconcile.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "input_directory": str(root / "original"),
                    "output_directory": str(root / "corrected"),
                    "relevant_subdirs": ["kept"],
                    "output_columns": ["kept_human"],
                    "allowed_suffixes": [".jpg"],
                }
            ),
            encoding="utf-8",
        )

        run_reconcile(config)

        corrected = pd.read_csv(
            destination.parent / "records_corrected.csv", index_col=0
        )
        association_columns = ["id", "photo.id", "image_path"]
        corrected_associations = set(
            corrected.loc[:, association_columns].itertuples(name=None, index=False)
        )
        portable_original = original.copy()
        portable_original["image_path"] = portable_original["image_path"].map(
            lambda path: str(Path(path).relative_to(root.resolve()))
        )
        original_associations = set(
            portable_original.loc[:, association_columns].itertuples(
                name=None, index=False
            )
        )
        assert corrected_associations <= original_associations

        unassociated_image = image_root / "unassociated.jpg"
        unassociated_image.write_bytes(b"image")
        (destination / unassociated_image.name).symlink_to(unassociated_image)
        with pytest.raises(ValueError, match="Association"):
            run_reconcile(config)


def test_missing_association_column_raises_key_error(tmp_path, reconciliation):
    """B3: a missing id/photo.id/image_path column is a KeyError, not a silent pass."""
    config, _ = reconciliation
    records_path = tmp_path / "original" / "kept" / "mouse" / "records.csv"
    records = pd.read_csv(records_path)
    records = records.drop(columns=["photo.id"])
    records.to_csv(records_path, index=False)

    with pytest.raises(KeyError, match="photo.id"):
        run_reconcile(config)


def test_nan_id_on_untouched_tree_does_not_raise(tmp_path, reconciliation):
    """B3 regression: a NaN id on a materialized row must not trip the old tuple-set comparison."""
    config, _ = reconciliation
    records_path = tmp_path / "original" / "kept" / "mouse" / "records.csv"
    records = pd.read_csv(records_path)
    records["id"] = records["id"].astype(float)
    records.loc[0, "id"] = float("nan")
    records.to_csv(records_path, index=False)

    run_reconcile(config)

    corrected = pd.read_csv(
        tmp_path / "corrected" / "kept" / "mouse" / "records_corrected.csv",
        index_col=0,
    )
    assert len(corrected) == 1


@given(
    st.lists(
        st.tuples(
            st.one_of(st.none(), st.integers(min_value=1, max_value=1_000_000)),
            st.one_of(st.none(), st.integers(min_value=1, max_value=1_000_000)),
            st.sampled_from(["mouse_1.jpg", "mouse_2.jpg", "mouse_3.jpg"]),
        ),
        min_size=1,
        max_size=10,
    )
)
def test_reconciliation_tolerates_missing_ids_on_untouched_tree(rows):
    """Hypothesis: optional-missing id/photo.id values never trip the NaN pitfall."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "original" / "kept" / "mouse"
        destination = root / "corrected" / "kept" / "mouse" / "imgs"
        source.mkdir(parents=True)
        destination.mkdir(parents=True)

        image_root = root / "images"
        image_root.mkdir()
        image_paths = {}
        for image_name in {row[2] for row in rows}:
            image = image_root / image_name
            image.write_bytes(b"image")
            image_paths[image_name] = str(image.resolve())

        original = pd.DataFrame(
            [(row[0], row[1], image_paths[row[2]]) for row in rows],
            columns=["id", "photo.id", "image_path"],
        )
        original.to_csv(source / "records.csv", index=False)

        for image_name in image_paths.values():
            (destination / Path(image_name).name).symlink_to(image_name)

        config = root / "reconcile.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "input_directory": str(root / "original"),
                    "output_directory": str(root / "corrected"),
                    "relevant_subdirs": ["kept"],
                    "output_columns": ["kept_human"],
                    "allowed_suffixes": [".jpg"],
                }
            ),
            encoding="utf-8",
        )

        run_reconcile(config)

        corrected = pd.read_csv(
            destination.parent / "records_corrected.csv", index_col=0
        )
        assert len(corrected) == len(rows)


def test_reconciliation_preserves_shared_root_paths_after_bundle_move(bundle, tmp_path):
    """Human decisions compare original identities but keep portable CSV strings."""
    dataset_root, records_by_species = bundle
    for partition, selection in (("kept", slice(0, 5)), ("rejected", slice(5, 6))):
        selected = {
            species: frame.iloc[selection].copy()
            for species, frame in records_by_species.items()
        }
        write_stage_records(dataset_root / "stage4_materialized" / partition, selected)
        for species, records in selected.items():
            image_dir = dataset_root / "stage5_corrected" / partition / species / "imgs"
            image_dir.mkdir(parents=True)
            for path in records["image_path"]:
                (image_dir / Path(path).name).symlink_to(
                    os.path.relpath(dataset_root / path, image_dir)
                )
    moved_root = move_bundle(dataset_root)
    config = write_stage_config(
        tmp_path / "reconcile.yaml",
        {
            "input_directory": str(moved_root / "stage4_materialized"),
            "output_directory": str(moved_root / "stage5_corrected"),
            "relevant_subdirs": ["kept", "rejected"],
            "output_columns": ["kept_human", "rejected_human"],
            "allowed_suffixes": [".jpg"],
        },
    )

    run_reconcile(config)

    for partition, selection in (("kept", slice(0, 5)), ("rejected", slice(5, 6))):
        for species, original in records_by_species.items():
            corrected = pd.read_csv(
                moved_root
                / "stage5_corrected"
                / partition
                / species
                / "records_corrected.csv"
            )
            association_columns = ["id", "photo.id", "image_path"]
            pd.testing.assert_frame_equal(
                corrected[association_columns],
                original.iloc[selection][association_columns].reset_index(drop=True),
            )
            assert corrected[f"{partition}_human"].all()
            assert all(
                (moved_root / path).is_file() for path in corrected["image_path"]
            )
