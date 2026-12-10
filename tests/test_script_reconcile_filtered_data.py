"""Tests for reconciling human-sorted images with their source records."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pytest
import yaml
from bundle_test_support import move_bundle, write_stage_config, write_stage_records
from cli_test_support import invoke
from hypothesis import given
from hypothesis import strategies as st


def main(config_path):
    """Run the `reconcile` command, letting exceptions propagate like a direct call."""
    return invoke("reconcile", config_path)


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


def test_reconciliation_records_human_decisions_and_preserves_originals(
    tmp_path, reconciliation
):
    config, originals = reconciliation

    main(config)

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

    assert (tmp_path / "corrected" / config.name).read_bytes() == config.read_bytes()


def test_reconcile_does_not_copy_a_config_already_in_the_output_directory(
    tmp_path, reconciliation
):
    """Rerunning from the snapshotted config in place must not fail or no-op oddly."""
    config, _ = reconciliation
    output_root = tmp_path / "corrected"
    in_place_config = output_root / config.name
    in_place_config.write_bytes(config.read_bytes())

    main(in_place_config)

    assert in_place_config.read_bytes() == config.read_bytes()


def test_image_moved_between_partitions_is_recorded(tmp_path, reconciliation):
    """A human moving a rejected image into kept is the correction to record."""
    config, originals = reconciliation
    moved = Path(originals["rejected"].loc[1, "image_path"])
    (tmp_path / "corrected" / "kept" / "mouse" / "imgs" / moved.name).symlink_to(moved)

    main(config)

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

    main(config)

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

    main(config)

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
        main(config)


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

        main(config)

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
            main(config)


def test_missing_association_column_raises_key_error(tmp_path, reconciliation):
    """B3: a missing id/photo.id/image_path column is a KeyError, not a silent pass."""
    config, _ = reconciliation
    records_path = tmp_path / "original" / "kept" / "mouse" / "records.csv"
    records = pd.read_csv(records_path)
    records = records.drop(columns=["photo.id"])
    records.to_csv(records_path, index=False)

    with pytest.raises(KeyError, match="photo.id"):
        main(config)


def test_nan_id_on_untouched_tree_does_not_raise(tmp_path, reconciliation):
    """B3 regression: a NaN id on a materialized row must not trip the old tuple-set comparison."""
    config, _ = reconciliation
    records_path = tmp_path / "original" / "kept" / "mouse" / "records.csv"
    records = pd.read_csv(records_path)
    records["id"] = records["id"].astype(float)
    records.loc[0, "id"] = float("nan")
    records.to_csv(records_path, index=False)

    main(config)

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

        main(config)

        corrected = pd.read_csv(
            destination.parent / "records_corrected.csv", index_col=0
        )
        assert len(corrected) == len(rows)


def test_unknown_key_is_rejected(reconciliation):
    """D2: a mistyped key must fail loudly, not silently ignored."""
    config, _ = reconciliation
    document = yaml.safe_load(config.read_text(encoding="utf-8"))
    document["relevent_subdirs"] = document["relevant_subdirs"]
    config.write_text(yaml.safe_dump(document), encoding="utf-8")

    with pytest.raises(ValueError, match="relevent_subdirs"):
        main(config)


def test_mismatched_subdirs_and_output_columns_are_rejected(reconciliation):
    """relevant_subdirs and output_columns must name the same number of partitions."""
    config, _ = reconciliation
    document = yaml.safe_load(config.read_text(encoding="utf-8"))
    document["output_columns"] = document["output_columns"][:1]
    config.write_text(yaml.safe_dump(document), encoding="utf-8")

    with pytest.raises(ValueError, match="same number of items"):
        main(config)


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

    main(config)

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
