"""Typed settings of the curation steps, built from loaded configuration documents."""

from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from smartrodent.curation.configuration import (
    DownsamplingConfiguration,
    MaterializationConfiguration,
    ReconciliationConfiguration,
)

DOWNSAMPLING = {
    "input_dir": "in",
    "output_directory": "out",
    "max_images_per_class": 10,
}
MATERIALIZATION = {"input_dir": "in", "output_directory": "out"}
RECONCILIATION = {
    "input_directory": "in",
    "output_directory": "out",
    "relevant_subdirs": ["kept", "rejected"],
    "output_columns": ["kept_human", "rejected_human"],
    "allowed_suffixes": [".jpg"],
}


def _without(document, key):
    """Return a copy of the document that lacks one key."""
    return {name: value for name, value in document.items() if name != key}


# --------------------------------------------------------------- downsampling


def test_downsampling_settings_are_typed_and_the_seed_defaults():
    configuration = DownsamplingConfiguration.from_mapping(DOWNSAMPLING)

    assert configuration.input_dir == Path("in")
    assert configuration.output_directory == Path("out")
    assert configuration.max_images_per_class == 10
    assert configuration.rng_seed == 42


def test_downsampling_seed_can_be_configured():
    configuration = DownsamplingConfiguration.from_mapping(
        {**DOWNSAMPLING, "rng_seed": 7}
    )

    assert configuration.rng_seed == 7


@pytest.mark.parametrize(
    "key", ["input_dir", "output_directory", "max_images_per_class"]
)
def test_downsampling_requires_each_of_its_settings(key):
    with pytest.raises(KeyError, match=key):
        DownsamplingConfiguration.from_mapping(_without(DOWNSAMPLING, key))


def test_downsampling_rejects_a_mistyped_key():
    """D2: a mistyped key must fail loudly, not be silently ignored."""
    with pytest.raises(ValueError, match="max_imags_per_class"):
        DownsamplingConfiguration.from_mapping(
            {**DOWNSAMPLING, "max_imags_per_class": 10}
        )


# ------------------------------------------------------------ materialization


def test_materialization_paths_are_absolute_and_the_dataset_root_is_the_parent():
    configuration = MaterializationConfiguration.from_mapping(MATERIALIZATION)

    assert configuration.input_dir == Path("in").resolve()
    assert configuration.output_directory == Path("out").resolve()
    assert configuration.dataset_root == Path("in").resolve().parent


def test_materialization_deciding_prefix_defaults_to_rejected():
    configuration = MaterializationConfiguration.from_mapping(MATERIALIZATION)

    assert configuration.deciding_column_name_start == "rejected"


def test_materialization_deciding_prefix_can_be_configured():
    configuration = MaterializationConfiguration.from_mapping(
        {**MATERIALIZATION, "deciding_column_name_start": "excluded_"}
    )

    assert configuration.deciding_column_name_start == "excluded_"


@pytest.mark.parametrize("key", ["input_dir", "output_directory"])
def test_materialization_requires_its_directories(key):
    with pytest.raises(KeyError, match=key):
        MaterializationConfiguration.from_mapping(_without(MATERIALIZATION, key))


def test_materialization_rejects_a_mistyped_key():
    """D2: a mistyped key must fail loudly, not be silently ignored."""
    with pytest.raises(ValueError, match="decidign_column_name_start"):
        MaterializationConfiguration.from_mapping(
            {**MATERIALIZATION, "decidign_column_name_start": "rejected"}
        )


# ------------------------------------------------------------- reconciliation


def test_reconciliation_settings_are_typed_and_resolved():
    configuration = ReconciliationConfiguration.from_mapping(RECONCILIATION)

    assert configuration.input_directory == Path("in").resolve()
    assert configuration.output_directory == Path("out").resolve()
    assert configuration.dataset_root == Path("in").resolve().parent
    assert configuration.relevant_subdirs == ("kept", "rejected")
    assert configuration.output_columns == ("kept_human", "rejected_human")
    assert configuration.allowed_suffixes == (".jpg",)


@pytest.mark.parametrize("key", sorted(RECONCILIATION))
def test_reconciliation_requires_each_of_its_settings(key):
    with pytest.raises(KeyError, match=key):
        ReconciliationConfiguration.from_mapping(_without(RECONCILIATION, key))


def test_reconciliation_rejects_a_mistyped_key():
    """D2: a mistyped key must fail loudly, not be silently ignored."""
    document = _without(RECONCILIATION, "relevant_subdirs")
    document["relevent_subdirs"] = ["kept", "rejected"]

    with pytest.raises(ValueError, match="relevent_subdirs"):
        ReconciliationConfiguration.from_mapping(document)


@given(subdirs=st.integers(0, 6), columns=st.integers(0, 6))
def test_reconciliation_accepts_exactly_the_equal_length_pairings(subdirs, columns):
    document = {
        **RECONCILIATION,
        "relevant_subdirs": [f"partition_{index}" for index in range(subdirs)],
        "output_columns": [f"column_{index}" for index in range(columns)],
    }

    if subdirs == columns:
        configuration = ReconciliationConfiguration.from_mapping(document)
        assert len(configuration.relevant_subdirs) == len(configuration.output_columns)
    else:
        with pytest.raises(ValueError, match="same number of items"):
            ReconciliationConfiguration.from_mapping(document)
