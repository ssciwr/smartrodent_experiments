"""Conventions shared by every CLI command: positional config, lazy imports, copies."""

import importlib
import os
import subprocess
import sys
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml
from cli_test_support import invoke

from smartrodent.acquisition.acquisition import ImageAcquisition
from smartrodent.cli import cli

COMMANDS = [
    "download",
    "filter",
    "materialize",
    "reconcile",
    "split",
    "sample",
    "downsample",
    "create-dataset",
    "train-supcon",
    "train-classifier",
    "train-two-stage",
    "train-yolo",
    "tune-yolo",
    "export-onnx",
    "export-ultralytics",
]


@pytest.mark.parametrize("command", COMMANDS)
def test_commands_require_a_positional_config_argument(command):
    """Omitting the config fails with click's own usage error, not a traceback."""
    from click.testing import CliRunner

    result = CliRunner().invoke(cli, [command])

    assert result.exit_code == 2
    assert "Missing argument" in result.output


@pytest.mark.parametrize(
    ("command", "import_path", "worker_name", "method", "input_key", "output_key"),
    [
        (
            "filter",
            "smartrodent.curation.vlm_filter",
            "VLMFilter",
            "filter_data",
            "input_root",
            "output_root",
        ),
        (
            "split",
            "smartrodent.curation.dataset_splitting",
            "DatasetSplitter",
            "split",
            "dataset_splitter_input",
            "dataset_splitter_output",
        ),
        (
            "sample",
            "smartrodent.curation.dataset_splitting",
            "TrainingDatasetSampler",
            "sample",
            "training_dataset_sampler_input",
            "training_dataset_sampler_output",
        ),
    ],
)
def test_processing_commands_copy_supplied_yaml(
    tmp_path,
    monkeypatch,
    command,
    import_path,
    worker_name,
    method,
    input_key,
    output_key,
):
    module = importlib.import_module(import_path)
    input_root = tmp_path / "input"
    species_dir = input_root / "mouse"
    species_dir.mkdir(parents=True)
    records = pd.DataFrame({"photo_id": [1], "image_path": ["image.jpg"]})
    records.to_csv(species_dir / "records.csv", index=False)
    output_root = tmp_path / "output"
    config_path = tmp_path / "settings.yaml"
    config = {
        "paths": {input_key: str(input_root), output_key: str(output_root)},
    }
    if command == "split":
        config["paths"]["records_glob"] = "*/records.csv"
    config_path.write_text(
        "# supplied configuration\n" + yaml.safe_dump(config), encoding="utf-8"
    )

    def process(records_by_species, *, on_species=None):
        assert (output_root / config_path.name).read_bytes() == config_path.read_bytes()
        if on_species is not None:
            for species, frame in records_by_species.items():
                on_species(species, frame)
        return records_by_species

    worker = Mock()
    getattr(worker, method).side_effect = process
    factory = Mock()
    factory.from_yaml.return_value = worker
    monkeypatch.setattr(module, worker_name, factory)
    invoke(command, config_path)
    pd.testing.assert_frame_equal(
        pd.read_csv(output_root / "mouse" / "records.csv"), records
    )

    # Ordinary copies replace the config on reruns rather than adding new policy.
    with config_path.open("a", encoding="utf-8") as config_file:
        config_file.write("# updated run\n")
    invoke(command, config_path)
    assert (output_root / config_path.name).read_bytes() == config_path.read_bytes()


@pytest.mark.parametrize(
    "source",
    [
        {"name": "InaturalistSource", "parameters": {"years": [2024]}},
        {
            "name": "LilaSource",
            "parameters": {
                "datasets": {"Alpha Traps": "cdla"},
                "classes": ["Rattus"],
                "allowed_licenses": ["cdla"],
                "index_url": "https://lila.test/index.csv",
                "taxonomy_url": "https://lila.test/taxonomy.csv",
            },
        },
    ],
)
def test_download_logs_to_a_file_in_the_output(
    tmp_path, monkeypatch, package_logger, source
):
    """The acquisition's messages reach a log file next to the downloaded data."""
    output_root = tmp_path / "downloaded"
    config_path = tmp_path / "download.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "output_path": str(output_root),
                "names": ["Mus musculus"],
                "source": source,
            }
        )
    )

    def download(acquisition):
        acquisition.logger.info("probe message")

    monkeypatch.setattr(ImageAcquisition, "download", download)

    result = invoke("download", config_path)

    assert result.exit_code == 0
    assert "probe message" in (output_root / "download.log").read_text()


def test_download_copies_config_before_downloading(
    tmp_path, monkeypatch, package_logger
):
    output_root = tmp_path / "downloaded"
    config_path = tmp_path / "download.yaml"
    config_path.write_text(
        "# original download settings\n"
        + yaml.safe_dump(
            {
                "output_path": str(output_root),
                "names": ["Mus musculus"],
                "source": {
                    "name": "InaturalistSource",
                    "parameters": {"years": [2024]},
                },
            }
        ),
        encoding="utf-8",
    )
    downloads = []

    def download(acquisition):
        assert (output_root / config_path.name).read_bytes() == config_path.read_bytes()
        downloads.append(acquisition.output_path)

    monkeypatch.setattr(ImageAcquisition, "download", download)

    result = invoke("download", config_path)

    assert result.exit_code == 0
    assert downloads == [output_root.resolve()]


@pytest.mark.parametrize(
    ("command", "operation", "project_attribute"),
    [
        ("train-yolo", "train", "train_project"),
        ("tune-yolo", "tune", "tune_project"),
    ],
)
def test_yolo_commands_copy_original_config_to_project_before_running(
    tmp_path, monkeypatch, command, operation, project_attribute
):
    """Config copied byte-for-byte into the project; only training exports; no CUDA env."""
    from smartrodent.training.ultralytics import yolo_training

    # Device choice belongs to the config: an unset variable must stay unset.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    config_path = tmp_path / "yolo_config.yaml"
    config_path.write_text("# original configuration\ntask: detect\n", encoding="utf-8")
    project = tmp_path / "outputs" / "nested"
    trainer = Mock()
    setattr(trainer, project_attribute, project)

    def run():
        assert (project / config_path.name).read_bytes() == config_path.read_bytes()
        return project

    getattr(trainer, operation).side_effect = run
    factory = Mock()
    factory.from_yaml.return_value = trainer
    monkeypatch.setattr(yolo_training, "UltralyticsTrainer", factory)

    result = invoke(command, config_path)

    assert result.exit_code == 0
    factory.from_yaml.assert_called_once_with(config_path)
    getattr(trainer, operation).assert_called_once()
    assert trainer.export.call_count == (1 if operation == "train" else 0)
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


@pytest.mark.parametrize(
    "module_name",
    ["smartrodent.acquisition.sources", "smartrodent.curation.dataset_splitting"],
)
def test_importing_one_stem_module_does_not_load_unrelated_heavy_dependencies(
    module_name,
):
    """The package root (`smartrodent/__init__.py`) must import nothing, so that
    importing any one module never pulls in another stem's dependencies (S1)."""
    heavy_third_party = ("mlflow", "ultralytics", "onnxruntime")
    script = (
        "import sys\n"
        f"import {module_name}\n"
        "loaded = sorted(\n"
        "    name for name in sys.modules\n"
        f"    if name.split('.')[0] in {heavy_third_party!r}\n"
        ")\n"
        "print(','.join(loaded))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    # A plain import failure (e.g. a stale module path) must not masquerade as the
    # heavy-dependency regression this test exists to catch.
    assert result.returncode == 0, result.stderr
    loaded = [name for name in result.stdout.strip().split(",") if name]
    assert loaded == []


def test_importing_the_cli_module_loads_no_heavy_dependency():
    """`cli.py` imports only click at module level; commands import their stem lazily
    (S1), so loading the CLI itself must not pull in any command's dependencies."""
    heavy_third_party = ("mlflow", "ultralytics", "onnxruntime", "torch", "lightning")
    script = (
        "import sys\n"
        "import smartrodent.cli\n"
        "loaded = sorted(\n"
        "    name for name in sys.modules\n"
        f"    if name.split('.')[0] in {heavy_third_party!r}\n"
        ")\n"
        "print(','.join(loaded))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    loaded = [name for name in result.stdout.strip().split(",") if name]
    assert loaded == []
