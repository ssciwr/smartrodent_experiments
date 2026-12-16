"""SmartRodent pipeline command line.

One click command per pipeline step, replacing the former `scripts/` entry points
(U6, D12; replaces P9). Every command imports its own stem only once it runs, so
invoking one command never loads another stem's dependencies (S1).
"""

from pathlib import Path

import click


@click.group()
def cli():
    """SmartRodent pipeline."""


CONFIG = click.argument(
    "config", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)


@cli.command("download")
@CONFIG
def download(config: Path) -> None:
    """Download the configured iNaturalist or LILA dataset (source in the config)."""
    from smartrodent.acquisition.configuration import AcquisitionPlan
    from smartrodent.core.config.output_checks import snapshot_config
    from smartrodent.core.logging_setup import log_to_console_and_file

    acquisition = AcquisitionPlan.from_yaml(config).build()
    snapshot_config(config, acquisition.output_path)
    log_to_console_and_file(acquisition.output_path / "download.log")
    acquisition.download()


@cli.command("filter")
@CONFIG
def filter_(config: Path) -> None:
    """Annotate per-species metadata records using a configured VLM filter."""
    from smartrodent.curation.filtering import filter_records

    filter_records(config)


@cli.command("materialize")
@CONFIG
def materialize_(config: Path) -> None:
    """Partition species records and symlink images under a configured output.

    The original YAML is copied into output_directory for traceability.
    """
    import yaml

    from smartrodent.curation.configuration import MaterializationConfiguration
    from smartrodent.curation.materialization import materialize

    config_contents = config.read_bytes()
    configuration = MaterializationConfiguration.from_mapping(
        yaml.safe_load(config_contents)
    )
    if not configuration.input_dir.is_dir():
        raise NotADirectoryError(configuration.input_dir)

    configuration.output_directory.mkdir(parents=True, exist_ok=True)
    _save_config_snapshot(config_contents, configuration.output_directory / config.name)
    materialize(configuration)


def _save_config_snapshot(contents: bytes, destination: Path) -> None:
    """Save the exact config bytes without replacing a different run's snapshot."""
    if destination.exists() or destination.is_symlink():
        # Identical snapshots allow reruns, including using the saved config.
        # Never follow an output symlink when writing traceability metadata.
        if (
            destination.is_symlink()
            or not destination.is_file()
            or destination.read_bytes() != contents
        ):
            raise FileExistsError(f"Conflicting output config: {destination}")
        else:
            return
    else:
        destination.write_bytes(contents)


@cli.command("reconcile")
@CONFIG
def reconcile_(config: Path) -> None:
    """Record human image decisions in parameterized corrected-record files."""
    import shutil

    import yaml

    from smartrodent.curation.configuration import ReconciliationConfiguration
    from smartrodent.curation.reconciliation import reconcile

    document = yaml.safe_load(config.read_text(encoding="utf-8"))
    configuration = ReconciliationConfiguration.from_mapping(document)

    corrected_root = configuration.output_directory
    if config.resolve() != (corrected_root / config.name).resolve():
        shutil.copy2(config, corrected_root / config.name)
    reconcile(configuration)


@cli.command("split")
@CONFIG
def split_(config: Path) -> None:
    """Split configured per-species records and write annotated CSV files."""
    from smartrodent.curation.splitting import split_records

    split_records(config)


@cli.command("sample")
@CONFIG
def sample_(config: Path) -> None:
    """Oversample training records and save metadata, config, and rule snapshots."""
    from smartrodent.curation.sampling import sample_records

    sample_records(config)


@cli.command("downsample")
@CONFIG
def downsample_(config: Path) -> None:
    """Keep at most max_images_per_class random rows of each species' records.csv.

    Writes <output_directory>/<species>/records.csv and a copy of the config.
    Species with fewer rows keep all of them. Images are not copied.
    """
    import shutil

    import yaml

    from smartrodent.curation.configuration import DownsamplingConfiguration
    from smartrodent.curation.downsampling import downsample

    document = yaml.safe_load(config.read_text())
    configuration = DownsamplingConfiguration.from_mapping(document)

    # The config is copied only after a successful run, so a rejected input
    # leaves no output directory behind.
    counts = downsample(configuration)
    configuration.output_directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config, configuration.output_directory / config.name)

    for species, (kept, original) in counts.items():
        click.echo(f"{species}: kept {kept} of {original}")


@cli.command("create-dataset")
@CONFIG
def create_dataset(config: Path) -> None:
    """Create the configured YOLO datasets."""
    from smartrodent.cropping.configuration import DatasetCreationPlan

    DatasetCreationPlan.from_yaml(config).create()


@cli.command("train-supcon")
@CONFIG
def train_supcon(config: Path) -> None:
    """Run standalone multiview SupCon training, or an Optuna study."""
    import torch

    from smartrodent.core.logging_setup import log_training_run
    from smartrodent.training.lightning.supcon_training import SupConExperiment
    from smartrodent.training.pipelines.pipelines import run_stage_from_yaml
    from smartrodent.training.study.study import StudyResult

    torch.set_float32_matmul_precision("high")
    result = run_stage_from_yaml(
        SupConExperiment, config, on_configured=log_training_run
    )
    if isinstance(result, StudyResult):
        for trial in result.results:
            click.echo(f"Final checkpoint: {trial.last_checkpoint}")
        click.echo(f"Selected checkpoint: {result.selected.best_checkpoint}")
    else:
        click.echo(f"Final checkpoint: {result.last_checkpoint}")


@cli.command("train-classifier")
@CONFIG
def train_classifier(config: Path) -> None:
    """Run a Lightning classifier run or Optuna study; report checkpoints."""
    import torch

    from smartrodent.core.logging_setup import log_training_run
    from smartrodent.training.lightning.classifier_training import (
        ClassifierExperiment,
    )
    from smartrodent.training.pipelines.pipelines import run_stage_from_yaml
    from smartrodent.training.study.study import StudyResult

    torch.set_float32_matmul_precision("high")
    result = run_stage_from_yaml(
        ClassifierExperiment, config, on_configured=log_training_run
    )
    if isinstance(result, StudyResult):
        for classifier in result.results:
            click.echo(f"Final checkpoint: {classifier.last_checkpoint}")
        click.echo(f"Selected classifier checkpoint: {result.selected.best_checkpoint}")
    else:
        click.echo(f"Final checkpoint: {result.last_checkpoint}")


@cli.command("train-two-stage")
@CONFIG
def train_two_stage(config: Path) -> None:
    """Run the SupCon stage, select its best encoder, and train the classifier stage."""
    import torch

    from smartrodent.core.logging_setup import log_training_run
    from smartrodent.training.pipelines.configuration import TwoStageConfiguration
    from smartrodent.training.pipelines.pipelines import run_two_stage

    torch.set_float32_matmul_precision("high")
    configuration = TwoStageConfiguration.from_yaml(config)
    log_training_run(configuration.output_directory, configuration.logging)
    result = run_two_stage(configuration)
    for classifier in result.classifier_results:
        click.echo(f"Final classifier checkpoint: {classifier.last_checkpoint}")
    click.echo(
        f"Selected classifier checkpoint: {result.selected_classifier.best_checkpoint}"
    )


@cli.command("train-yolo")
@CONFIG
def train_yolo(config: Path) -> None:
    """Train a model and export it using the supplied configuration."""
    from smartrodent.core.config.output_checks import snapshot_config
    from smartrodent.training.ultralytics.yolo_training import UltralyticsTrainer

    trainer = UltralyticsTrainer.from_yaml(config)
    trainer.train_project.mkdir(parents=True, exist_ok=True)
    snapshot_config(config, trainer.train_project)
    trainer.train()
    click.echo(f"model exported to: {trainer.export()}")


@cli.command("tune-yolo")
@CONFIG
def tune_yolo(config: Path) -> None:
    """Run Ultralytics' hyperparameter tuner using the supplied configuration.

    Nothing is exported: the tuner does not load its best weights into the model, so
    the best weights and ``best_hyperparameters.yaml`` stay in the tuner's output
    directory, ``<tune project>/<name>`` (``tune`` when no name is configured),
    numbered on reruns.
    """
    from smartrodent.core.config.output_checks import snapshot_config
    from smartrodent.training.ultralytics.yolo_training import UltralyticsTrainer

    trainer = UltralyticsTrainer.from_yaml(config)
    trainer.tune_project.mkdir(parents=True, exist_ok=True)
    snapshot_config(config, trainer.tune_project)
    click.echo(
        f"tuning project: {trainer.tune()} (results in <name or tune>[N]/ inside)"
    )


@cli.command("export-onnx")
@CONFIG
def export_onnx(config: Path) -> None:
    """Write the ONNX bundle described by the configuration and print its directory."""
    from dataclasses import asdict

    import yaml

    from smartrodent.bundle.configuration import OnnxBundleConfiguration
    from smartrodent.bundle.onnx_bundle import OnnxBundleExporter

    configuration = OnnxBundleConfiguration.from_mapping(
        yaml.safe_load(config.read_text(encoding="utf-8"))
    )
    bundle = OnnxBundleExporter(**asdict(configuration)).export()
    click.echo(f"Bundle written: {bundle}")


@cli.command("export-ultralytics")
@CONFIG
def export_ultralytics(config: Path) -> None:
    """Write the Ultralytics bundle described by the configuration and print its directory."""
    from dataclasses import asdict

    import yaml

    from smartrodent.bundle.configuration import UltralyticsBundleConfiguration
    from smartrodent.bundle.ultralytics_bundle import UltralyticsBundleExporter

    configuration = UltralyticsBundleConfiguration.from_mapping(
        yaml.safe_load(config.read_text(encoding="utf-8"))
    )
    bundle = UltralyticsBundleExporter(**asdict(configuration)).export()
    click.echo(f"Bundle written: {bundle}")


if __name__ == "__main__":
    cli()
