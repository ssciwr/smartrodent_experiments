"""Per-species random downsampling of record trees."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pytest
from curation_test_support import write_species_records
from hypothesis import given
from hypothesis import strategies as st

from smartrodent.curation.configuration import DownsamplingConfiguration
from smartrodent.curation.downsampling import downsample


def _configuration(root: Path, cap: int, seed: int = 42, output: str = "output"):
    """Settings that read `<root>/input` and write `<root>/<output>`."""
    return DownsamplingConfiguration.from_mapping(
        {
            "input_dir": str(root / "input"),
            "output_directory": str(root / output),
            "max_images_per_class": cap,
            "rng_seed": seed,
        }
    )


def test_a_species_at_or_below_the_cap_keeps_every_row_unchanged(tmp_path):
    small = write_species_records(tmp_path, "Mus musculus", 5)
    exact = write_species_records(tmp_path, "Rattus rattus", 10)

    downsample(_configuration(tmp_path, cap=10))

    output = tmp_path / "output"
    pd.testing.assert_frame_equal(
        pd.read_csv(output / "Mus musculus" / "records.csv"), small
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(output / "Rattus rattus" / "records.csv"), exact
    )


def test_the_result_maps_each_species_to_its_kept_and_original_counts(tmp_path):
    write_species_records(tmp_path, "Rattus rattus", 50)
    write_species_records(tmp_path, "Mus musculus", 5)

    counts = downsample(_configuration(tmp_path, cap=10))

    assert counts == {"Rattus rattus": (10, 50), "Mus musculus": (5, 5)}


@given(
    rows=st.integers(min_value=1, max_value=60),
    cap=st.integers(min_value=1, max_value=80),
    seed=st.integers(min_value=0, max_value=1000),
)
def test_the_sample_is_a_subset_in_the_original_order(rows, cap, seed):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        original = write_species_records(root, "Mus musculus", rows)

        downsample(_configuration(root, cap=cap, seed=seed))

        sampled = pd.read_csv(root / "output" / "Mus musculus" / "records.csv")
        assert len(sampled) == min(cap, rows)
        assert sampled["id"].is_monotonic_increasing
        assert sampled["id"].is_unique
        assert set(sampled["id"]) <= set(original["id"])


@given(seed=st.integers(min_value=0, max_value=1000))
def test_the_same_seed_selects_the_same_rows(seed):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        write_species_records(root, "Mus musculus", 60)

        downsample(_configuration(root, cap=10, seed=seed, output="first"))
        downsample(_configuration(root, cap=10, seed=seed, output="second"))

        pd.testing.assert_frame_equal(
            pd.read_csv(root / "first" / "Mus musculus" / "records.csv"),
            pd.read_csv(root / "second" / "Mus musculus" / "records.csv"),
        )


def test_different_seeds_can_select_different_rows(tmp_path):
    write_species_records(tmp_path, "Mus musculus", 100)

    downsample(_configuration(tmp_path, cap=10, seed=1, output="first"))
    downsample(_configuration(tmp_path, cap=10, seed=2, output="second"))

    first = pd.read_csv(tmp_path / "first" / "Mus musculus" / "records.csv")
    second = pd.read_csv(tmp_path / "second" / "Mus musculus" / "records.csv")
    assert first["id"].tolist() != second["id"].tolist()


def test_only_the_records_are_written_and_images_are_not_copied(tmp_path):
    write_species_records(tmp_path, "Mus musculus", 20)
    (tmp_path / "input" / "Mus musculus" / "0.jpg").write_bytes(b"pixels")

    downsample(_configuration(tmp_path, cap=5))

    written = {path.name for path in (tmp_path / "output" / "Mus musculus").iterdir()}
    assert written == {"records.csv"}


def test_an_input_without_species_is_refused_and_writes_nothing(tmp_path):
    (tmp_path / "input").mkdir()

    with pytest.raises(ValueError, match="no species"):
        downsample(_configuration(tmp_path, cap=10))

    assert not (tmp_path / "output").exists()


def test_a_missing_input_directory_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        downsample(_configuration(tmp_path, cap=10))


def test_a_species_directory_without_records_is_refused_before_anything_is_written(
    tmp_path,
):
    write_species_records(tmp_path, "Mus musculus", 20)
    (tmp_path / "input" / "Rattus rattus").mkdir()

    with pytest.raises(FileNotFoundError, match="Rattus rattus"):
        downsample(_configuration(tmp_path, cap=5))

    assert not (tmp_path / "output").exists()


def test_files_next_to_the_species_directories_are_not_species(tmp_path):
    write_species_records(tmp_path, "Mus musculus", 20)
    (tmp_path / "input" / "notes.txt").write_text("not a species")

    counts = downsample(_configuration(tmp_path, cap=5))

    assert set(counts) == {"Mus musculus"}


def test_a_cap_of_zero_keeps_the_header_only(tmp_path):
    write_species_records(tmp_path, "Mus musculus", 5)

    counts = downsample(_configuration(tmp_path, cap=0))

    sampled = pd.read_csv(tmp_path / "output" / "Mus musculus" / "records.csv")
    assert counts == {"Mus musculus": (0, 5)}
    assert sampled.empty
    assert sampled.columns.tolist() == ["id", "image_path"]


@pytest.mark.parametrize("cap", [-1, -10])
def test_a_negative_cap_is_refused(tmp_path, cap):
    write_species_records(tmp_path, "Mus musculus", 5)

    with pytest.raises(ValueError):
        downsample(_configuration(tmp_path, cap=cap))
