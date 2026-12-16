"""Contracts for discovering, reading, anchoring and writing species record trees."""

from pathlib import Path

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from smartrodent.core import records

SAFE_NAME = st.text(
    alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd"), max_codepoint=0x7A),
    min_size=1,
    max_size=12,
)


def _species_tree(root: Path, species: str, filenames: list[str]) -> Path:
    """Write a species directory with images and a records.csv naming them."""
    species_dir = root / species
    images_dir = species_dir / "imgs"
    images_dir.mkdir(parents=True)
    for name in filenames:
        (images_dir / name).write_bytes(b"pixels")
    frame = pd.DataFrame(
        {
            "image_path": [
                str((images_dir / name).relative_to(root)) for name in filenames
            ]
        }
    )
    species_dir.mkdir(exist_ok=True)
    frame.to_csv(species_dir / "records.csv", index=False)
    return species_dir


def test_discover_finds_every_species_records_file_sorted(tmp_path):
    """Default discovery matches one records.csv per species directory, sorted."""
    for species in ("shrew", "mouse", "rat"):
        _species_tree(tmp_path, species, ["a.png"])

    found = records.discover(tmp_path)

    assert found == sorted(tmp_path.glob("*/records.csv"))
    assert [path.parent.name for path in found] == ["mouse", "rat", "shrew"]


def test_discover_can_skip_sorting_for_callers_that_order_differently(tmp_path):
    """Callers that impose their own order can opt out of sorting."""
    for species in ("shrew", "mouse"):
        _species_tree(tmp_path, species, ["a.png"])

    found = records.discover(tmp_path, sort=False)

    assert set(found) == set(tmp_path.glob("*/records.csv"))


def test_discover_honors_a_custom_glob_pattern(tmp_path):
    """A caller with its own records_glob convention can still use discover."""
    _species_tree(tmp_path, "mouse", ["a.png"])
    nested = tmp_path / "shrew" / "batch1"
    nested.mkdir(parents=True)
    (nested / "meta.csv").write_text("species,image_path\n")
    (tmp_path / "other.csv").write_text("not a species file")

    found = records.discover(tmp_path, "*/*/meta.csv")

    assert found == [nested / "meta.csv"]


def test_read_keeps_rows_and_columns_unmodified(tmp_path):
    """Reading does not anchor paths or drop extra columns."""
    species_dir = _species_tree(tmp_path, "mouse", ["a.png", "b.png"])
    extra = records.read(species_dir / "records.csv")
    extra["confidence"] = [0.9, 0.1]
    records.write(extra, species_dir / "records.csv")

    reread = records.read(species_dir / "records.csv")

    assert list(reread.columns) == ["image_path", "confidence"]
    assert len(reread) == 2
    assert not Path(reread["image_path"].iloc[0]).is_absolute()


def test_anchor_resolves_relative_paths_under_the_dataset_root(tmp_path):
    """Anchoring turns root-relative paths into absolute, existing files."""
    species_dir = _species_tree(tmp_path, "mouse", ["a.png"])
    frame = records.read(species_dir / "records.csv")

    anchored = records.anchor(frame, tmp_path)

    resolved = Path(anchored["image_path"].iloc[0])
    assert resolved.is_absolute()
    assert resolved.is_file()
    assert resolved == (species_dir / "imgs" / "a.png").resolve()


def test_anchor_is_strict_by_default_and_can_be_relaxed(tmp_path):
    """A missing image fails strict anchoring but not a lenient one."""
    frame = pd.DataFrame({"image_path": ["mouse/imgs/missing.png"]})

    with pytest.raises(FileNotFoundError):
        records.anchor(frame, tmp_path)

    lenient = records.anchor(frame, tmp_path, strict=False)
    assert not Path(lenient["image_path"].iloc[0]).is_file()


def test_anchor_can_ignore_missing_values_instead_of_resolving_them(tmp_path):
    """A caller that validates missing paths itself (e.g. a VLM filter) can defer that."""
    frame = pd.DataFrame({"image_path": [None]})

    result = records.anchor(frame, tmp_path, na_action="ignore")

    assert pd.isna(result["image_path"].iloc[0])


def test_anchor_does_not_mutate_its_input(tmp_path):
    """The caller's original frame is never modified in place."""
    species_dir = _species_tree(tmp_path, "mouse", ["a.png"])
    frame = records.read(species_dir / "records.csv")
    original = frame["image_path"].copy()

    records.anchor(frame, tmp_path)

    pd.testing.assert_series_equal(frame["image_path"], original)


def test_write_creates_missing_parent_directories(tmp_path):
    """A caller writing a new species' records.csv need not mkdir first."""
    frame = pd.DataFrame({"image_path": ["mouse/imgs/a.png"]})
    destination = tmp_path / "new" / "species" / "records.csv"

    records.write(frame, destination)

    assert destination.is_file()


def test_relativize_can_ignore_missing_values(tmp_path):
    """A caller distinguishing skipped downloads passes na_action='ignore'."""
    frame = pd.DataFrame(
        {"image_path": [str(tmp_path / "mouse" / "imgs" / "a.png"), None]}
    )

    result = records.relativize(frame, tmp_path, na_action="ignore")

    assert result["image_path"].iloc[0] == "mouse/imgs/a.png"
    assert pd.isna(result["image_path"].iloc[1])


@given(species=SAFE_NAME, filename=SAFE_NAME)
def test_anchor_then_relativize_round_trips_the_original_path(
    tmp_path_factory, species, filename
):
    """Anchoring and relativizing are inverses: the stored path survives the round trip."""
    tmp_path = tmp_path_factory.mktemp("round-trip")
    species_dir = _species_tree(tmp_path, species, [f"{filename}.png"])
    original = records.read(species_dir / "records.csv")

    anchored = records.anchor(original, tmp_path)
    restored = records.relativize(anchored, tmp_path)

    assert restored["image_path"].iloc[0] == original["image_path"].iloc[0]


@given(species=SAFE_NAME, filename=SAFE_NAME)
def test_a_moved_species_bundle_still_anchors_correctly(
    tmp_path_factory, species, filename
):
    """Relocating a species' whole directory (records.csv + imgs/) as one unit
    keeps every path resolvable, since nothing in records.csv names the old root."""
    original_root = tmp_path_factory.mktemp("original")
    species_dir = _species_tree(original_root, species, [f"{filename}.png"])
    frame = records.read(species_dir / "records.csv")

    new_root = tmp_path_factory.mktemp("moved")
    species_dir.rename(new_root / species)

    anchored = records.anchor(frame, new_root)

    resolved = Path(anchored["image_path"].iloc[0])
    assert resolved.is_file()
    assert resolved == (new_root / species / "imgs" / f"{filename}.png").resolve()
