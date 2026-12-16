"""Run one configured stage: tracking, training, export, model card and publication."""

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

import lightning as L
import mlflow
import yaml
from torch.utils.data import DataLoader

from smartrodent.core.model_card import load_training_template, write_training_card
from smartrodent.training.lightning.configuration import (
    CheckpointEncoder,
    StageConfiguration,
)
from smartrodent.training.lightning.onnx_export import OnnxExporter
from smartrodent.training.lightning.stage_runner import StageRunner
from smartrodent.training.mlops.registry import ModelRegistry
from smartrodent.training.mlops.tracking import Tracking, best_effort_git_commit
from smartrodent.training.types import TrainingResult, TrialConfigurationError


def _digest(path: Path) -> str:
    """Return a file's SHA-256."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class StageExperiment(ABC):
    """Prepare a stage's task and data once, then train and publish it.

    Subclasses supply the task, loaders and what is exported or registered.

    Satisfies ``study.Trainable`` through the classmethods below, so a study can
    train this stage without importing it (D16).

    Args:
        configuration: Validated stage settings.
    """

    # Text of the model card's task entry.
    card_task: ClassVar[str]
    # Whether registering a validated model moves the champion alias immediately.
    promotes_on_publication: ClassVar[bool] = False
    # Set by each concrete subclass; lets configure() build it from a document.
    configuration_class: ClassVar[type[StageConfiguration]]

    task: L.LightningModule
    train_loader: DataLoader
    validation_loader: DataLoader | None
    label_names: dict[str, int]

    def __init__(self, configuration: StageConfiguration):
        """Fail on malformed templates and export settings before any training."""
        self.configuration = configuration
        self.card_template = load_training_template(
            Path(configuration.model_card_template)
        )
        self.exporter = (
            OnnxExporter(configuration.onnx_export, configuration.transforms.image_size)
            if configuration.onnx_export is not None
            else None
        )

    @abstractmethod
    def _export(self, checkpoint: Path) -> Path:
        """Write the stage's ONNX file next to the checkpoint."""

    @abstractmethod
    def _base_model(self) -> str:
        """Describe where the encoder came from, for the model card."""

    def _publication_tags(self, result: TrainingResult) -> dict:
        """Return stage-specific registry tags; none by default."""
        return {}

    @classmethod
    def promote(
        cls, configuration: StageConfiguration, result: TrainingResult
    ) -> str | None:
        """Compare a study's winner with the registered champion; none by default."""
        return None

    # ------------------------------------------------------------- Trainable

    @classmethod
    def protected(cls) -> tuple[str, ...]:
        """Return dotted paths that may not carry a search tag."""
        return cls.configuration_class.protected

    @classmethod
    def configure(cls, document: Mapping, directory: Path) -> StageConfiguration:
        """Build one validated configuration from a resolved document."""
        return cls.configuration_class.from_mapping(
            {**document, "output_directory": directory}
        )

    @classmethod
    def train(
        cls,
        configuration: StageConfiguration,
        epoch_callback: Callable[[int, float], None] | None,
        *,
        parent_run_id: str | None = None,
        **experiment_kwargs,
    ) -> TrainingResult:
        """Build this stage on the configuration and train it once.

        Args:
            configuration: Validated stage settings.
            epoch_callback: Optional per-epoch observer, e.g. an Optuna pruner.
            parent_run_id: Explicit active pipeline parent for a tracked child run.
            **experiment_kwargs: Extra constructor arguments, e.g. a classifier's
                ``encoder_provenance``.

        Raises:
            TrialConfigurationError: An otherwise valid sampled combination (e.g.
                an encoder policy or provenance mismatch) does not fit this
                stage. Training, export and publication errors propagate
                unchanged: a study must not mistake them for a bad sample.
        """
        try:
            experiment = cls(configuration, **experiment_kwargs)
        except (ValueError, TypeError) as error:
            raise TrialConfigurationError(
                f"Sampled configuration is invalid: {error}"
            ) from error
        return experiment.run_with_result(
            parent_run_id=parent_run_id,
            defer_promotion=True,
            epoch_callback=epoch_callback,
        )

    @classmethod
    def identity_extra(cls, configurations: Sequence[StageConfiguration]) -> dict:
        """Trials on different encoder bytes are not comparable.

        Every candidate is included, so a searched encoder choice is covered too.
        """
        digests = {
            _digest(Path(configuration.encoder.checkpoint))
            for configuration in configurations
            if isinstance(configuration.encoder, CheckpointEncoder)
        }
        if not digests:
            return {}
        # Identified by content, not path: moving an unchanged file, or listing it
        # twice, keeps the identity.
        return {"encoder checkpoints": sorted(digests)}

    def run(self) -> Path:
        """Train once and return the final epoch's checkpoint path."""
        return self.run_with_result().last_checkpoint

    def run_with_result(
        self,
        *,
        parent_run_id: str | None = None,
        defer_promotion: bool = False,
        epoch_callback: Callable[[int, float], None] | None = None,
    ) -> TrainingResult:
        """Train once, export and publish the best checkpoint.

        Args:
            parent_run_id: Explicit active pipeline parent for a tracked child run.
            defer_promotion: Leave champion promotion to the owning study.
            epoch_callback: Optional observer called as ``(epoch, tracked_value)``
                after each scored epoch; its exceptions stop training unchanged.

        Returns:
            The completed run's checkpoints, score and optional registry version.
        """
        config = self.configuration
        tracking = Tracking(config.mlflow) if config.mlflow else None
        context = (
            tracking.start_run(
                config.output_directory.name, parent_run_id=parent_run_id
            )
            if tracking is not None
            else nullcontext()
        )
        with context as run:
            run_id = run.info.run_id if run is not None else None
            source_tags = (
                tracking.run_tags()
                if tracking is not None
                else {"git_commit": best_effort_git_commit()}
            )
            if tracking is not None:
                mlflow.set_tags(source_tags)
                mlflow.log_params(
                    {
                        "tracked_metric": self.task.objective.metric,
                        "tracked_mode": self.task.objective.mode,
                        "seed": config.seed,
                    }
                )
            artifacts = config.artifacts
            artifacts.directory.mkdir(parents=True, exist_ok=True)
            artifacts.config.write_text(
                yaml.safe_dump(config.to_dict()), encoding="utf-8"
            )
            result = StageRunner(
                artifacts, trainer=config.trainer, early_stopping=config.early_stopping
            ).fit(
                self.task,
                train_loader=self.train_loader,
                validation_loader=self.validation_loader,
                validation_dataset=config.validation_dataset,
                epoch_callback=epoch_callback,
                mlflow_run_id=run_id,
            )
            # Export before any publication: a failed export must leave nothing published.
            if self.exporter is not None:
                result = replace(
                    result, onnx_model=self._export(result.best_checkpoint)
                )
            checksum = hashlib.sha256(result.best_checkpoint.read_bytes()).hexdigest()
            snapshot = {
                "epoch": result.best_epoch,
                "label_names": self.label_names,
                "history": [
                    {
                        "validation": {result.tracked_metric: result.best_value}
                        if config.validation_dataset is not None
                        else {}
                    }
                ],
            }
            self._write_card(result, snapshot, checksum, source_tags)
            if tracking is not None:
                version = self._log_and_publish(
                    tracking, result, snapshot, checksum, source_tags, run_id
                )
                if version is not None:
                    result = replace(result, registered_model_version=version)
                    if not defer_promotion:
                        self.promote(config, result)
            return result

    def _log_and_publish(
        self, tracking: Tracking, result, snapshot, checksum, source_tags, run_id
    ) -> str | None:
        """Log metrics and artifacts; register the run's best_model/ when a name is configured.

        No model is pickled (D13): a registered version's source is the run's own
        ``best_model/`` artifact folder, logged here before registration.

        Returns:
            The registry version, or None when nothing is registered.
        """
        config = self.configuration
        prefix = (
            "best_validation_"
            if config.validation_dataset is not None
            else "best_training_"
        )
        mlflow.log_metric(
            prefix + result.tracked_metric, result.best_value, step=result.best_epoch
        )
        mlflow.log_metric("best_epoch", result.best_epoch)
        tracking.log_best_artifacts(config.artifacts)
        registered_model_name = config.mlflow.registered_model_name
        if registered_model_name is None:
            return None

        def describe(version: str) -> str:
            cards = self._write_card(result, snapshot, checksum, source_tags, version)
            tracking.log_best_artifacts(config.artifacts)
            return cards[1].read_text(encoding="utf-8")

        return ModelRegistry(config.mlflow).register(
            run_id,
            registered_model_name=registered_model_name,
            best_epoch=result.best_epoch,
            validated=config.validation_dataset is not None,
            tags={**source_tags, **self._publication_tags(result)},
            describe=describe,
            promote=self.promotes_on_publication,
        )

    def _write_card(
        self, result, snapshot, checksum, provenance: Mapping, version=None
    ) -> tuple[Path, Path]:
        """Describe the exact selected snapshot using the shared template writer."""
        config = self.configuration
        return write_training_card(
            self.card_template,
            config.artifacts,
            snapshot,
            model_details={
                "name": (config.mlflow.registered_model_name if config.mlflow else None)
                or config.output_directory.name,
                "registry_version": version,
                "base_model": self._base_model(),
                "task": self.card_task,
            },
            validation_dataset=config.validation_dataset,
            provenance={
                **provenance,
                "run_id": result.mlflow_run_id,
                "checkpoint_sha256": checksum,
                "dataset_revision": (
                    config.mlflow.dataset_revision if config.mlflow else None
                ),
            },
        )
