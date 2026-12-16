"""Typed settings for the bundle-export scripts."""

from pathlib import Path

import pytest

from smartrodent.bundle.configuration import (
    OnnxBundleConfiguration,
    UltralyticsBundleConfiguration,
)

TAXONOMY = {"mouse": {"common_name": "house mouse"}}
INFO = {"name": "rodent-classifier", "version": "0.1", "description": "d"}


def test_onnx_bundle_configuration_round_trips_with_defaults():
    """Optional keys have the exporter's own defaults; required ones are typed."""
    configuration = OnnxBundleConfiguration.from_mapping(
        {
            "tracking_uri": "sqlite:///mlflow.db",
            "registered_model_name": "species-classifier",
            "output_directory": "bundles/species-classifier",
            "taxonomy": TAXONOMY,
        }
    )

    assert configuration.tracking_uri == "sqlite:///mlflow.db"
    assert configuration.registered_model_name == "species-classifier"
    assert configuration.output_directory == Path("bundles/species-classifier")
    assert configuration.taxonomy == TAXONOMY
    assert configuration.alias == "champion"
    assert configuration.version is None


def test_onnx_bundle_configuration_keeps_an_explicit_version():
    """An explicit version overrides the alias default."""
    configuration = OnnxBundleConfiguration.from_mapping(
        {
            "tracking_uri": "sqlite:///mlflow.db",
            "registered_model_name": "species-classifier",
            "output_directory": "bundles/species-classifier",
            "taxonomy": TAXONOMY,
            "alias": "approved",
            "version": 3,
        }
    )

    assert configuration.alias == "approved"
    assert configuration.version == 3


@pytest.mark.parametrize(
    "missing",
    ["tracking_uri", "registered_model_name", "output_directory", "taxonomy"],
)
def test_onnx_bundle_configuration_requires_its_keys(missing):
    """A missing required key raises a bare KeyError, not a silent default."""
    values = {
        "tracking_uri": "sqlite:///mlflow.db",
        "registered_model_name": "species-classifier",
        "output_directory": "bundles/species-classifier",
        "taxonomy": TAXONOMY,
    }
    del values[missing]

    with pytest.raises(KeyError):
        OnnxBundleConfiguration.from_mapping(values)


def test_onnx_bundle_configuration_rejects_a_mistyped_key():
    """A typo (e.g. alias/alais) must fail loudly, not silently keep the default."""
    values = {
        "tracking_uri": "sqlite:///mlflow.db",
        "registered_model_name": "species-classifier",
        "output_directory": "bundles/species-classifier",
        "taxonomy": TAXONOMY,
        "alais": "approved",
    }

    with pytest.raises(ValueError, match="alais"):
        OnnxBundleConfiguration.from_mapping(values)


def test_ultralytics_bundle_configuration_round_trips_with_defaults():
    """Optional keys have the exporter's own defaults; required ones are typed."""
    configuration = UltralyticsBundleConfiguration.from_mapping(
        {
            "checkpoint": "runs/best.pt",
            "model_card_template": "configs/model_card_template.yaml",
            "output_directory": "bundles/rodent-classifier",
            "info": INFO,
        }
    )

    assert configuration.checkpoint == Path("runs/best.pt")
    assert configuration.model_card_template == Path("configs/model_card_template.yaml")
    assert configuration.output_directory == Path("bundles/rodent-classifier")
    assert configuration.info == INFO
    assert configuration.taxonomy is None
    assert configuration.confidence is None


def test_ultralytics_bundle_configuration_keeps_detector_options():
    """A detector's taxonomy-free, confidence-bearing settings are kept as given."""
    configuration = UltralyticsBundleConfiguration.from_mapping(
        {
            "checkpoint": "runs/best.pt",
            "model_card_template": "configs/model_card_template.yaml",
            "output_directory": "bundles/rodent-detector",
            "info": INFO,
            "confidence": 0.001,
        }
    )

    assert configuration.taxonomy is None
    assert configuration.confidence == 0.001


@pytest.mark.parametrize(
    "missing", ["checkpoint", "model_card_template", "output_directory", "info"]
)
def test_ultralytics_bundle_configuration_requires_its_keys(missing):
    """A missing required key raises a bare KeyError, not a silent default."""
    values = {
        "checkpoint": "runs/best.pt",
        "model_card_template": "configs/model_card_template.yaml",
        "output_directory": "bundles/rodent-classifier",
        "info": INFO,
    }
    del values[missing]

    with pytest.raises(KeyError):
        UltralyticsBundleConfiguration.from_mapping(values)


def test_ultralytics_bundle_configuration_rejects_a_mistyped_key():
    """A typo must fail loudly, not silently keep the default."""
    values = {
        "checkpoint": "runs/best.pt",
        "model_card_template": "configs/model_card_template.yaml",
        "output_directory": "bundles/rodent-classifier",
        "info": INFO,
        "confidance": 0.001,
    }

    with pytest.raises(ValueError, match="confidance"):
        UltralyticsBundleConfiguration.from_mapping(values)
