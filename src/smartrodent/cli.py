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

    configuration.output_directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config, configuration.output_directory / config.name)

    for species, (kept, original) in downsample(configuration).items():
        click.echo(f"{species}: kept {kept} of {original}")


@cli.command("create-dataset")
@CONFIG
def create_dataset(config: Path) -> None:
    """Create the configured YOLO datasets."""
    from smartrodent.cropping.configuration import DatasetCreationPlan

    DatasetCreationPlan.from_yaml(config).create()
