"""Bundle export of Ultralytics checkpoints for the sentinel-rat-ml-pipeline contract.

The checkpoints are untrained nano models built from Ultralytics' model YAML files,
saved with the fields a training run stores: no training and no downloads.
"""

import hashlib
import runpy
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import pytest
import torch
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image
from torchvision.transforms import v2
from ultralytics import YOLO
from ultralytics.data.augment import classify_transforms
from ultralytics.nn.tasks import ClassificationModel, DetectionModel, SegmentationModel

from smartrodent.onnx_bundle import OnnxBundleError
from smartrodent.ultralytics_bundle import UltralyticsBundleExporter

IMAGE_SIZE = 64
CLASS_NAMES = ("mouse", "rat", "shrew")
TAXONOMY = {
    "shrew": {"genus": "Sorex", "common_name": "shrew"},
    "mouse": {"genus": "Mus", "species": "musculus", "common_name": "house mouse"},
    "rat": {"genus": "Rattus", "species": "rattus", "common_name": "black rat"},
}
INFO = {"name": "rat-model", "version": "0.1", "description": "Rodent test model"}
TRAINING_DATA = "/home/someone/datasets/private_rodents"
METRICS = {"metrics/accuracy_top1": 0.5, "val/loss": 1.25}
TEMPLATE = {
    "model": {"name": None, "version": None, "base_model": None, "task": None},
    "intended_use": "Testing the exporter.",
    "limitations": "The model is untrained.",
    "out_of_scope": ["Any real decision"],
    "license": "agpl-3.0",
    "classes": {},
    "validation": {"status": None, "metrics": {}},
    "provenance": {"checkpoint": None, "checkpoint_sha256": None},
}
MODELS = {
    "classify": (ClassificationModel, "yolo26n-cls.yaml"),
    "detect": (DetectionModel, "yolo26n.yaml"),
    "segment": (SegmentationModel, "yolo26n-seg.yaml"),
}


def _checkpoint(directory: Path, *, task="classify", names=CLASS_NAMES) -> Path:
    """Save an untrained nano checkpoint as a training run would leave it."""
    model_class, architecture = MODELS[task]
    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = model_class(architecture, nc=len(names), verbose=False)
        # A fresh head scores every candidate the same; spread the scores.
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(torch.randn_like(parameter) * 0.02)
    model.names = dict(enumerate(names))
    path = directory / "run" / "weights" / "best.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": deepcopy(model).half(),
            "train_args": {
                "task": task,
                "imgsz": IMAGE_SIZE,
                "model": f"/home/someone/weights/{architecture}",
                "data": TRAINING_DATA,
            },
            "epoch": -1,
            "train_metrics": METRICS,
        },
        path,
    )
    return path


def _template(directory: Path) -> Path:
    """Write the test model-card template into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "template.yaml"
    path.write_text(yaml.safe_dump(TEMPLATE, sort_keys=False), encoding="utf-8")
    return path


def _exporter(source: Path, directory: Path, /, **overrides):
    """Build an exporter writing into ``directory/bundle``; classifier by default."""
    options = {
        "checkpoint": source,
        "model_card_template": _template(directory),
        "output_directory": directory / "bundle",
        "info": INFO,
        "taxonomy": TAXONOMY,
    } | overrides
    return UltralyticsBundleExporter(**options)


def _manifest(bundle: Path) -> dict:
    """Read a bundle's ``config.yaml``."""
    return yaml.safe_load((bundle / "config.yaml").read_text())


def _rebuild(preprocessing) -> v2.Compose:
    """Rebuild torchvision v2 transforms from manifest entries, as a consumer would."""
    steps = []
    for entry in preprocessing:
        args = [
            torch.float32 if value == "float32" else value
            for value in entry.get("args", [])
        ]
        steps.append(getattr(v2, entry["name"])(*args, **entry.get("kwargs", {})))
    return v2.Compose(steps)


def _snapshot(directory: Path) -> dict:
    """Read every file below a directory."""
    return {
        path.relative_to(directory): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


@pytest.fixture(scope="module")
def classifier(tmp_path_factory) -> Path:
    return _checkpoint(tmp_path_factory.mktemp("classifier"))


@pytest.fixture(scope="module")
def classifier_bundle(classifier, tmp_path_factory) -> Path:
    return _exporter(classifier, tmp_path_factory.mktemp("classified")).export()


def test_a_classifier_bundle_has_three_files_and_its_manifest(classifier_bundle):
    manifest = _manifest(classifier_bundle)
    model = onnx.load(str(classifier_bundle / "model.onnx"))
    (opset,) = model.opset_import

    assert {path.name for path in classifier_bundle.iterdir()} == {
        "config.yaml",
        "model.onnx",
        "README.md",
    }
    assert manifest["schema_version"] == 1
    assert manifest["role"] == "classifier"
    assert manifest["info"] == INFO
    assert manifest["model_file"] == "model.onnx"
    assert manifest["opsets"] == {"ai.onnx": opset.version}
    assert manifest["input"] == {
        "name": model.graph.input[0].name,
        "dtype": "float32",
        "shape": [1, 3, IMAGE_SIZE, IMAGE_SIZE],
    }
    assert manifest["output"] == {
        "name": model.graph.output[0].name,
        "dtype": "float32",
        "shape": [1, len(CLASS_NAMES)],
        "score_semantics": "probabilities",
    }
    assert manifest["classes"] == [TAXONOMY[name] for name in CLASS_NAMES]


@settings(max_examples=60, deadline=None)
@given(
    width=st.integers(1, 200),
    height=st.integers(1, 200),
    seed=st.integers(0, 2**32 - 1),
)
def test_classifier_preprocessing_matches_ultralytics(
    classifier_bundle, width, height, seed
):
    pixels = np.random.default_rng(seed).integers(
        0, 256, (height, width, 3), dtype=np.uint8
    )
    image = Image.fromarray(pixels)

    actual = _rebuild(_manifest(classifier_bundle)["preprocessing"])(image)

    expected = classify_transforms(IMAGE_SIZE)(image)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)


def test_runtime_on_a_classifier_bundle_matches_the_checkpoint(
    classifier, classifier_bundle
):
    tensor = torch.rand(
        1, 3, IMAGE_SIZE, IMAGE_SIZE, generator=torch.Generator().manual_seed(1)
    )
    network = YOLO(classifier).model.float().eval()
    with torch.no_grad():
        # The classify head returns (probabilities, logits) in eval mode.
        expected = network(tensor)[0]
    session = onnxruntime.InferenceSession(
        str(classifier_bundle / "model.onnx"), providers=["CPUExecutionProvider"]
    )

    (actual,) = session.run(None, {"images": tensor.numpy()})

    np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-4, atol=1e-5)


def _detector_bundle(checkpoint: Path, directory: Path, confidence: float) -> Path:
    """Export a detector bundle with the given confidence."""
    return _exporter(
        checkpoint, directory, taxonomy=None, confidence=confidence
    ).export()


def _scores(bundle: Path) -> np.ndarray:
    """Return the scores of the rows a detector bundle keeps for one image."""
    session = onnxruntime.InferenceSession(
        str(bundle / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    tensor = torch.rand(
        1, 3, IMAGE_SIZE, IMAGE_SIZE, generator=torch.Generator().manual_seed(1)
    )
    (rows,) = session.run(None, {"images": tensor.numpy()})
    scores = rows[0, :, 4]
    return scores[scores > 0]


def test_a_detector_bundle_lists_its_labels_and_pixel_boxes(tmp_path):
    checkpoint = _checkpoint(tmp_path, task="detect", names=("rat", "mouse"))

    bundle = _detector_bundle(checkpoint, tmp_path, 0.05)

    manifest = _manifest(bundle)
    assert manifest["role"] == "detector"
    assert manifest["classes"] == ["rat", "mouse"]
    assert manifest["output"]["box_coordinates"] == "input_pixels"
    assert manifest["output"]["shape"][2] == 6
    assert [step["name"] for step in manifest["preprocessing"]] == [
        "Resize",
        "PILToTensor",
        "ToDtype",
    ]
    card = (bundle / "README.md").read_text()
    assert yaml.safe_load(card.split("---\n")[1])["pipeline_tag"] == "object-detection"
    assert "**Confidence Threshold:** 0.05" in card
    metadata = onnx.load(str(bundle / "model.onnx")).metadata_props
    assert {p.key: p.value for p in metadata}["conf"] == "0.05"


def test_the_detector_drops_boxes_below_its_confidence_inside_the_graph(tmp_path):
    checkpoint = _checkpoint(tmp_path, task="detect", names=("rat",))
    everything = _scores(_detector_bundle(checkpoint, tmp_path / "low", 1e-6))
    threshold = float(np.median(everything))

    kept = _scores(_detector_bundle(checkpoint, tmp_path / "high", threshold))

    assert len(everything) > len(kept) > 0
    assert kept.min() >= threshold


def test_a_detector_without_a_confidence_is_rejected(tmp_path):
    checkpoint = _checkpoint(tmp_path, task="detect", names=("rat",))

    with pytest.raises(OnnxBundleError, match="confidence"):
        _exporter(checkpoint, tmp_path, taxonomy=None).export()
    assert not (tmp_path / "bundle").exists()


def test_the_run_folder_and_its_onnx_file_are_left_unchanged(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    checkpoint.with_suffix(".onnx").write_bytes(b"from the training run")
    before = _snapshot(tmp_path / "run")

    _exporter(checkpoint, tmp_path).export()

    assert _snapshot(tmp_path / "run") == before


def test_the_card_is_filled_from_the_checkpoint(classifier, classifier_bundle):
    card = (classifier_bundle / "README.md").read_text()

    _, front_matter, body = card.split("---\n", 2)
    assert yaml.safe_load(front_matter) == {
        "library_name": "onnx",
        "pipeline_tag": "image-classification",
        "license": "agpl-3.0",
    }
    checksum = hashlib.sha256(classifier.read_bytes()).hexdigest()
    for expected in (
        "**Name:** rat-model",
        "**Version:** 0.1",
        "**Base Model:** yolo26n-cls.yaml",
        "**Task:** image-classification",
        TEMPLATE["intended_use"],
        "- Any real decision",
        "**0:** mouse",
        "**Status:** evaluated",
        "**Val/Loss:** 1.25",
        "**Checkpoint:** best.pt",
        f"**Checkpoint Sha256:** {checksum}",
    ):
        assert expected in body


def test_a_checkpoint_without_metrics_gives_an_unvalidated_card(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    stored = torch.load(checkpoint, weights_only=False)
    torch.save(stored | {"train_metrics": None}, checkpoint)

    bundle = _exporter(checkpoint, tmp_path).export()

    assert "**Status:** not_validated" in (bundle / "README.md").read_text()


def test_the_training_data_path_does_not_reach_the_bundle(classifier_bundle):
    metadata = onnx.load(str(classifier_bundle / "model.onnx")).metadata_props
    assert {p.key: p.value for p in metadata}["description"] == INFO["description"]
    published = b"".join(path.read_bytes() for path in classifier_bundle.iterdir())
    assert b"/home/someone" not in published


def test_an_unsupported_task_is_rejected(tmp_path):
    checkpoint = _checkpoint(tmp_path, task="segment")

    with pytest.raises(OnnxBundleError, match="segment"):
        _exporter(checkpoint, tmp_path).export()
    assert not (tmp_path / "bundle").exists()


def test_a_non_empty_output_directory_is_left_alone(classifier, tmp_path):
    target = tmp_path / "bundle"
    target.mkdir()
    (target / "keep.txt").write_text("x")

    with pytest.raises(OnnxBundleError, match="not empty"):
        _exporter(classifier, tmp_path).export()

    assert _snapshot(target) == {Path("keep.txt"): b"x"}


def test_the_script_writes_the_bundle_its_configuration_describes(
    classifier, tmp_path, monkeypatch, capsys
):
    configuration = tmp_path / "export.yaml"
    configuration.write_text(
        yaml.safe_dump(
            {
                "checkpoint": str(classifier),
                "model_card_template": str(_template(tmp_path)),
                "output_directory": str(tmp_path / "scripted"),
                "info": INFO,
                "taxonomy": TAXONOMY,
            }
        ),
        encoding="utf-8",
    )
    script = Path("scripts/export_ultralytics_bundle.py")
    monkeypatch.setattr(sys, "argv", [str(script), str(configuration)])

    runpy.run_path(str(script), run_name="__main__")

    assert _manifest(tmp_path / "scripted")["info"] == INFO
    assert f"Bundle written: {tmp_path / 'scripted'}" in capsys.readouterr().out
