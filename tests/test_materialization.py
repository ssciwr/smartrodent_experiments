"""Behavior tests for partitioning filtered records and symlinking their images."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pytest
from bundle_test_support import move_bundle, write_stage_config, write_stage_records
from curation_test_support import (
    prepare_materialization,
    read_document,
    write_materialize_config,
)
from hypothesis import given
from hypothesis import strategies as st

from smartrodent.curation.configuration import MaterializationConfiguration
from smartrodent.curation.materialization import materialize


def run_materialize(config_path):
    """Run `materialize` on the configuration document stored in `config_path`."""
    return materialize(
        MaterializationConfiguration.from_mapping(read_document(config_path))
    )


def test_an_empty_input_directory_creates_no_partitions(tmp_path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    run_materialize(write_materialize_config(empty_dir))

    assert not (tmp_path / "kept").exists()
    assert not (tmp_path / "rejected").exists()


def test_partitions_preserve_records_and_link_targets(tmp_path):
    csv_path, records, paths = prepare_materialization(tmp_path)
    run_materialize(write_materialize_config(csv_path.parent.parent))
    for partition, indices in (("kept", [0]), ("rejected", [1, 2, 3])):
        directory = tmp_path / partition / "mouse"
        actual = pd.read_csv(directory / csv_path.name)
        expected = records.iloc[indices].copy()
        expected["image_path"] = expected["image_path"].map(
            lambda path: str(Path(path).relative_to(tmp_path))
        )
        pd.testing.assert_frame_equal(actual, expected.reset_index(drop=True))
        assert {path.name for path in directory.iterdir()} == {csv_path.name, "imgs"}
        assert {path.name for path in (directory / "imgs").iterdir()} == {
            paths[index].name for index in indices
        }
        for index in indices:
            link = directory / "imgs" / paths[index].name
            assert link.is_symlink()
            assert link.resolve() == paths[index]
    pd.testing.assert_frame_equal(pd.read_csv(csv_path), records)


@pytest.mark.parametrize(
    ("flags", "expected_rejected"),
    [
        (["True", "False", None, " true "], [1, 4]),
        ([False] * 4, []),
        ([True] * 4, [1, 2, 3, 4]),
    ],
)
def test_boolean_text_missing_flags_and_empty_partitions(
    tmp_path, flags, expected_rejected
):
    csv_path, _, _ = prepare_materialization(tmp_path, flags)
    run_materialize(write_materialize_config(csv_path.parent.parent))
    rejected = pd.read_csv(tmp_path / "rejected" / "mouse" / "records.csv")
    kept = pd.read_csv(tmp_path / "kept" / "mouse" / "records.csv")
    assert rejected["photo_id"].tolist() == expected_rejected
    assert len(kept) + len(rejected) == 4
    assert kept.columns.tolist() == rejected.columns.tolist()
    for partition in ("kept", "rejected"):
        image_dir = tmp_path / partition / "mouse" / "imgs"
        assert image_dir.is_dir()
        expected_count = len(kept) if partition == "kept" else len(rejected)
        assert len(list(image_dir.iterdir())) == expected_count


def test_no_matching_deciding_column_is_rejected(tmp_path):
    """D6: an unmatched deciding_column_name_start prefix must fail, not silently keep everything."""
    csv_path, records, _ = prepare_materialization(tmp_path)
    records = records[["image_path", "photo_id"]]
    records.to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="no column starts with"):
        run_materialize(write_materialize_config(csv_path.parent.parent))
    assert not (tmp_path / "kept").exists()
    assert not (tmp_path / "rejected").exists()


def test_rerun_after_flag_change_prunes_stale_link_from_old_partition(tmp_path):
    """B2: a row moved to a new partition must not leave a stale link in the old one."""
    csv_path, records, paths = prepare_materialization(tmp_path)
    run_materialize(write_materialize_config(csv_path.parent.parent))
    kept_link = tmp_path / "kept" / "mouse" / "imgs" / paths[0].name
    assert kept_link.is_symlink()

    records.loc[0, "rejected_animal"] = True
    records.to_csv(csv_path, index=False)
    run_materialize(write_materialize_config(csv_path.parent.parent))

    rejected_link = tmp_path / "rejected" / "mouse" / "imgs" / paths[0].name
    assert rejected_link.is_symlink()
    assert not kept_link.exists()
    assert not kept_link.is_symlink()
    kept = pd.read_csv(tmp_path / "kept" / "mouse" / "records.csv")
    rejected = pd.read_csv(tmp_path / "rejected" / "mouse" / "records.csv")
    assert paths[0].name not in {Path(p).name for p in kept["image_path"]}
    assert paths[0].name in {Path(p).name for p in rejected["image_path"]}


def test_rerun_does_not_prune_an_unrelated_plain_file(tmp_path):
    """B2: pruning must only remove stale symlinks, never a plain file."""
    csv_path, _, _ = prepare_materialization(tmp_path)
    run_materialize(write_materialize_config(csv_path.parent.parent))
    stray = tmp_path / "kept" / "mouse" / "imgs" / "human_added.jpg"
    stray.write_bytes(b"human content")

    run_materialize(write_materialize_config(csv_path.parent.parent))

    assert stray.read_bytes() == b"human content"


@given(st.lists(st.tuples(st.booleans(), st.booleans()), min_size=1, max_size=8))
def test_rerun_leaves_each_image_in_exactly_one_partition(flag_pairs):
    """Hypothesis: after any second run, every image is linked in exactly one partition."""
    first_flags = [pair[0] for pair in flag_pairs]
    second_flags = [pair[1] for pair in flag_pairs]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        species = root / "filtered" / "mouse"
        species.mkdir(parents=True)
        images = []
        for index in range(len(first_flags)):
            image = root / "images" / f"image_{index}.jpg"
            image.parent.mkdir(exist_ok=True)
            image.write_bytes(b"image")
            images.append(image)

        def write_records(flags):
            pd.DataFrame(
                {
                    "image_path": [str(image) for image in images],
                    "photo_id": range(len(images)),
                    "rejected_animal": flags,
                }
            ).to_csv(species / "records.csv", index=False)

        write_records(first_flags)
        run_materialize(write_materialize_config(species.parent))
        write_records(second_flags)
        run_materialize(write_materialize_config(species.parent))

        kept_names = {
            path.name for path in (root / "kept" / "mouse" / "imgs").iterdir()
        }
        rejected_names = {
            path.name for path in (root / "rejected" / "mouse" / "imgs").iterdir()
        }
        assert not (kept_names & rejected_names)
        for image, flag in zip(images, second_flags, strict=True):
            assert (image.name in rejected_names) == flag
            assert (image.name in kept_names) == (not flag)


def test_only_rejected_prefix_columns_control_partition(tmp_path):
    csv_path, records, _ = prepare_materialization(tmp_path)
    records["rejected_animal"] = False
    records["rejected_bird"] = False
    records["rejected_snake"] = [False, False, False, True]
    # Neither kept flags nor the old suffix naming convention reject a row.
    records["animal_rejected"] = True
    records.to_csv(csv_path, index=False)
    run_materialize(write_materialize_config(csv_path.parent.parent))
    kept = pd.read_csv(tmp_path / "kept" / "mouse" / "records.csv")
    rejected = pd.read_csv(tmp_path / "rejected" / "mouse" / "records.csv")
    assert kept["photo_id"].tolist() == [1, 2, 3]
    assert rejected["photo_id"].tolist() == [4]


def test_only_records_csv_multiple_species_relative_paths_duplicates_and_reruns(
    tmp_path, monkeypatch
):
    csv_path, records, paths = prepare_materialization(tmp_path)
    monkeypatch.chdir(tmp_path)
    records["image_path"] = [str(path.relative_to(tmp_path)) for path in paths]
    records = pd.concat([records, records.iloc[[0]]], ignore_index=True)
    records.to_csv(csv_path, index=False)
    other_species = csv_path.parent.parent / "rat"
    other_species.mkdir()
    records.to_csv(other_species / "records.csv", index=False)
    # Malformed unrelated CSVs must never be read or materialized.
    (other_species / "other.csv").write_text("unrelated\n", encoding="utf-8")
    (csv_path.parent / "additional.csv").write_text("unrelated\n", encoding="utf-8")
    (csv_path.parent.parent / "notes.txt").write_text("notes", encoding="utf-8")
    for _ in range(2):
        run_materialize(write_materialize_config(csv_path.parent.parent))
    for species in ("mouse", "rat"):
        kept = tmp_path / "kept" / species
        assert pd.read_csv(kept / "records.csv")["photo_id"].tolist() == [1, 1]
        assert (kept / "imgs" / paths[0].name).resolve() == paths[0]
        assert {path.name for path in kept.iterdir()} == {"records.csv", "imgs"}
        assert {path.name for path in (kept / "imgs").iterdir()} == {paths[0].name}
        rejected = tmp_path / "rejected" / species
        assert not (rejected / "additional.csv").exists()
        assert not (rejected / "other.csv").exists()


@pytest.mark.parametrize("conflict", ["file", "other_link", "broken_link"])
def test_existing_conflicts_are_not_overwritten(tmp_path, conflict):
    csv_path, _, paths = prepare_materialization(tmp_path)
    destination = tmp_path / "kept" / "mouse" / "imgs" / paths[0].name
    destination.parent.mkdir(parents=True)
    if conflict == "file":
        destination.write_bytes(b"original")
    elif conflict == "other_link":
        destination.symlink_to(paths[1])
    else:
        destination.symlink_to(tmp_path / "missing.jpg")
    with pytest.raises(FileExistsError, match="Conflicting output image"):
        run_materialize(write_materialize_config(csv_path.parent.parent))
    if conflict == "file":
        assert destination.read_bytes() == b"original"
    elif conflict == "other_link":
        assert destination.resolve() == paths[1]
    else:
        assert destination.is_symlink()
        assert destination.readlink() == tmp_path / "missing.jpg"


@pytest.mark.parametrize("invalid", ["missing_column", "null_path", "missing_image"])
def test_invalid_image_paths_fail_explicitly(tmp_path, invalid):
    csv_path, records, paths = prepare_materialization(tmp_path)
    if invalid == "missing_column":
        records = records.drop(columns="image_path")
        error = ValueError
    elif invalid == "null_path":
        records.loc[0, "image_path"] = None
        error = ValueError
    else:
        paths[0].unlink()
        error = FileNotFoundError
    records.to_csv(csv_path, index=False)
    with pytest.raises(error):
        run_materialize(write_materialize_config(csv_path.parent.parent))


def test_image_named_records_csv_is_separate_from_output_csv(tmp_path):
    csv_path, records, _ = prepare_materialization(tmp_path)
    image = tmp_path / "images" / "records.csv"
    image.write_bytes(b"image")
    records.loc[0, "image_path"] = str(image)
    records.to_csv(csv_path, index=False)
    run_materialize(write_materialize_config(csv_path.parent.parent))
    directory = tmp_path / "kept" / "mouse"
    link = directory / "imgs" / "records.csv"
    assert link.is_symlink()
    assert link.resolve() == image
    assert image.read_bytes() == b"image"
    assert not (directory / "records.csv").is_symlink()
    pd.testing.assert_frame_equal(
        pd.read_csv(directory / "records.csv"),
        records.iloc[[0]]
        .assign(image_path=[str(image.relative_to(tmp_path))])
        .reset_index(drop=True),
    )


def test_configured_deciding_prefix_is_preserved(tmp_path):
    csv_path, records, _ = prepare_materialization(tmp_path)
    records["excluded_custom"] = [False, False, False, True]
    records.to_csv(csv_path, index=False)
    run_materialize(
        write_materialize_config(csv_path.parent.parent, deciding_prefix="excluded_")
    )
    kept = pd.read_csv(tmp_path / "kept" / "mouse" / "records.csv")
    rejected = pd.read_csv(tmp_path / "rejected" / "mouse" / "records.csv")
    assert kept["photo_id"].tolist() == [1, 2, 3]
    assert rejected["photo_id"].tolist() == [4]


@given(st.lists(st.tuples(st.booleans(), st.booleans()), min_size=1, max_size=20))
def test_partition_matches_any_rejected_flag(flags):
    # Each generated case gets its own isolated filesystem.
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        species = root / "filtered" / "mouse"
        species.mkdir(parents=True)
        image = root / "image.jpg"
        image.write_bytes(b"image")
        records = pd.DataFrame(
            {
                "image_path": [str(image)] * len(flags),
                "photo_id": range(len(flags)),
                "rejected_animal": [flag[0] for flag in flags],
                "rejected_bird": [flag[1] for flag in flags],
            }
        )
        records.to_csv(species / "records.csv", index=False)
        run_materialize(write_materialize_config(species.parent))
        kept = pd.read_csv(root / "kept" / "mouse" / "records.csv")
        rejected = pd.read_csv(root / "rejected" / "mouse" / "records.csv")
        assert kept["photo_id"].tolist() == [
            i for i, pair in enumerate(flags) if not any(pair)
        ]
        assert rejected["photo_id"].tolist() == [
            i for i, pair in enumerate(flags) if any(pair)
        ]


@pytest.mark.parametrize("absolute_input", [False, True])
def test_materialized_csvs_and_symlinks_remain_portable_after_bundle_move(
    bundle, tmp_path, absolute_input
):
    """Both partitions reference originals through relative CSV entries and links."""
    dataset_root, records_by_species = bundle
    input_root = dataset_root / "stage3_filtered"
    for records in records_by_species.values():
        records["rejected_animal"] = [False] * 5 + [True]
    input_records = {
        species: frame.copy(deep=True) for species, frame in records_by_species.items()
    }
    if absolute_input:
        for records in input_records.values():
            records["image_path"] = records["image_path"].map(
                lambda path: str(dataset_root / path)
            )
    write_stage_records(input_root, input_records)
    output_root = dataset_root / "stage4_materialized"
    config = write_stage_config(
        tmp_path / "materialize.yaml",
        {"input_dir": str(input_root), "output_directory": str(output_root)},
    )

    run_materialize(config)

    for partition in ("kept", "rejected"):
        links = list((output_root / partition).glob("*/imgs/*"))
        assert links
        assert all(
            link.is_symlink() and not link.readlink().is_absolute() for link in links
        )
    moved_root = move_bundle(dataset_root)
    for partition, selection in (("kept", slice(0, 5)), ("rejected", slice(5, 6))):
        for species, original in records_by_species.items():
            directory = moved_root / output_root.name / partition / species
            actual = pd.read_csv(directory / "records.csv")
            expected_paths = original.iloc[selection]["image_path"].tolist()
            assert actual["image_path"].tolist() == expected_paths
            for path in expected_paths:
                link = directory / "imgs" / Path(path).name
                assert link.resolve(strict=True) == moved_root / path
                assert link.read_bytes() == (moved_root / path).read_bytes()
            pd.testing.assert_frame_equal(
                pd.read_csv(moved_root / input_root.name / species / "records.csv"),
                input_records[species],
            )


@given(species=st.from_regex(r"[a-z][a-z0-9 ]{0,12}", fullmatch=True))
def test_generated_species_names_keep_materialized_links_portable(species):
    """Shared-root resolution and relative links also work with species-name spaces."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        dataset_root = root / "dataset"
        source = dataset_root / "inaturalist" / species / "imgs" / "photo.jpg"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"original image")
        records = pd.DataFrame(
            {
                "image_path": [source.relative_to(dataset_root).as_posix()],
                "rejected_animal": [False],
            }
        )
        write_stage_records(dataset_root / "stage3_filtered", {species: records})
        config = write_stage_config(
            root / "materialize.yaml",
            {
                "input_dir": str(dataset_root / "stage3_filtered"),
                "output_directory": str(dataset_root / "stage4_materialized"),
            },
        )

        run_materialize(config)

        moved_root = move_bundle(dataset_root)
        link = (
            moved_root / "stage4_materialized" / "kept" / species / "imgs" / source.name
        )
        assert link.is_symlink()
        assert not link.readlink().is_absolute()
        assert link.read_bytes() == b"original image"
        actual = pd.read_csv(link.parent.parent / "records.csv")
        assert actual["image_path"].tolist() == records["image_path"].tolist()
