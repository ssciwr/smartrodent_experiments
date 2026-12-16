"""Compose a training framework, study and mlops with functions, not classes (D16).

``run_stage`` runs one stage document, as a study or a single run, with
tracking, export and publication; ``run_two_stage`` chains a SupCon stage into
a classifier stage through the selected encoder checkpoint.
"""

import hashlib
import logging
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import asdict, replace
from dataclasses import dataclass as result_dataclass
from pathlib import Path

import mlflow
import yaml

from smartrodent.core.config import loading as config_loading
from smartrodent.core.config.output_checks import validate_output_paths
from smartrodent.core.logging_setup import LoggingConfiguration
from smartrodent.core.model_card import load_training_template
from smartrodent.training.lightning.classifier_training import ClassifierExperiment
from smartrodent.training.lightning.configuration import (
    ClassifierConfiguration,
    SupConConfiguration,
)
from smartrodent.training.lightning.encoders import build_encoder, preflight_encoders
from smartrodent.training.lightning.supcon_training import SupConExperiment
from smartrodent.training.mlops.tracking import Tracking
from smartrodent.training.pipelines.configuration import TwoStageConfiguration
from smartrodent.training.study.search_space import reject_search_tags
from smartrodent.training.study.study import Study, StudyResult, Trainable
from smartrodent.training.types import TrainingResult


def run_stage(
    trainable: Trainable,
    document: Mapping,
    *,
    parent_run_id: str | None = None,
    on_configured: Callable[[Path, LoggingConfiguration], None] | None = None,
    **experiment_kwargs,
) -> TrainingResult | StudyResult:
    """Run one stage's document as an Optuna study or a single run.

    Args:
        trainable: The stage's class (e.g. ``SupConExperiment``), satisfying
            ``study.Trainable``.
        document: A resolved stage configuration, with or without a ``tuning``
            section and search tags.
        parent_run_id: Active pipeline parent run, when composed by a caller
            that already opened one; standalone callers leave this None.
        on_configured: Called with ``(output_directory, logging)`` before
            anything trains, e.g. ``log_training_run`` itself. For a study
            this is the study's own root and its reference candidate's
            ``logging`` section, never a trial subdirectory.
        **experiment_kwargs: Extra keyword arguments forwarded to training,
            e.g. a classifier's ``encoder_provenance``.

    Returns:
        The single run's result, or the study's full report.
    """
    if _is_study_document(document):
        study = Study.from_document(trainable, document, **experiment_kwargs)
        if on_configured is not None:
            on_configured(study.output_directory, study.reference.logging)
        return study.run(parent_run_id=parent_run_id)
    # A single run needs concrete values; from_yaml's own rejection is bypassed
    # here since the document is already loaded, so repeat the same check.
    reject_search_tags(document)
    if document.get("output_directory") is None:
        raise ValueError("A stage configuration requires an output_directory")
    configuration = trainable.configure(document, Path(document["output_directory"]))
    if on_configured is not None:
        on_configured(configuration.output_directory, configuration.logging)
    result = trainable.train(
        configuration, None, parent_run_id=parent_run_id, **experiment_kwargs
    )
    # A study defers promotion to compare only its winner (Study._finish); a
    # single run has no such comparison waiting, so promote it here. The
    # return value is the retained-or-promoted champion, which may be the
    # incumbent rather than this run's own version (ModelRegistry.promote),
    # so it is discarded rather than overwriting registered_model_version.
    promote = getattr(trainable, "promote", None)
    if promote is not None:
        promote(configuration, result)
    return result


def run_stage_from_yaml(
    trainable: Trainable, path: str | Path, **experiment_kwargs
) -> TrainingResult | StudyResult:
    """Load a stage configuration file and run it as ``run_stage`` would.

    Args:
        trainable: The stage's class, satisfying ``study.Trainable``.
        path: Configuration file; paths inside are relative to the working directory.
        **experiment_kwargs: Extra keyword arguments forwarded to training, and
            optionally ``on_configured`` (see ``run_stage``).

    Returns:
        The single run's result, or the study's full report.
    """
    return run_stage(trainable, config_loading.load_yaml(path), **experiment_kwargs)


def _is_study_document(document: Mapping) -> bool:
    """Return whether an already-loaded document defines an Optuna study."""
    return isinstance(document, Mapping) and "tuning" in document


class TwoStagePlan:
    """Validate every stage candidate of a pipeline before anything trains or is written.

    The SupCon winner is unknown until SupCon has run, so classifier candidates are
    validated against a placeholder encoder checkpoint, and their encoder policies
    must fit every SupCon candidate's encoder.

    Args:
        configuration: Parsed pipeline settings.
    """

    def __init__(self, configuration: TwoStageConfiguration):
        """Prepare both stages' candidate configurations and check their inputs."""
        self.configuration = configuration
        root = configuration.output_directory
        self.supcon_root = root / "supcon"
        self.classifier_root = root / "classifier"
        supcon_study = configuration.study("supcon")
        self.supcon_study = (
            Study.from_document(
                SupConExperiment,
                self._stage_document("supcon", self.supcon_root, supcon_study),
                prefix="supcon",
            )
            if supcon_study is not None
            else None
        )
        # A study's candidates are its prevalidated reference and edge configurations.
        self.supcon_configurations = (
            self.supcon_study.configurations
            if self.supcon_study is not None
            else (self._supcon_run(),)
        )
        # The selected encoder does not exist yet; classifiers are validated against
        # the path of the reference SupCon candidate's best.ckpt instead.
        placeholder = self.supcon_configurations[0].artifacts.best_checkpoint
        if configuration.study("classifier") is not None:
            self.classifier_candidates = self.classifier_study(
                placeholder, None
            ).configurations
        else:
            # Checked once here: classifier_run is called again for the real
            # checkpoint, but only to re-parse concrete values, not to re-reject tags.
            reject_search_tags(self.configuration.classifier, prefix="classifier")
            self.classifier_candidates = (self.classifier_run(placeholder),)
        self._validate_output_paths()
        self._preflight_encoders()
        # Read every template now: a malformed one must not fail after SupCon trained.
        for candidate in self.classifier_candidates:
            load_training_template(Path(candidate.model_card_template))

    def classifier_run(self, checkpoint: Path) -> ClassifierConfiguration:
        """Return the single classifier run on a SupCon encoder.

        Search tags are rejected once, by the caller that first builds this
        configuration (``__init__``'s placeholder candidate), not repeated here
        for the real checkpoint.

        Args:
            checkpoint: The selected SupCon best.ckpt, or a placeholder for validation.

        Returns:
            Ordinary standalone CE configuration using that SupCon source.
        """
        return ClassifierConfiguration.from_mapping(
            self._classifier_document(checkpoint, self.classifier_root)
        )

    def classifier_study(
        self,
        checkpoint: Path,
        encoder_key: str | None,
        encoder_provenance: Mapping | None = None,
    ) -> Study:
        """Prepare the classifier study on one SupCon encoder.

        Each selected encoder gets its own study: trials on different encoders are
        not comparable, so a new SupCon winner starts a fresh classifier study while
        an unchanged winner can resume its own.

        Args:
            checkpoint: Selected SupCon best.ckpt, or a placeholder for validation.
            encoder_key: Short checksum of the selected encoder; it names the study
                (``<study_name>-<key>``) and its directory (``classifier/<key>``).
                None validates against the whole classifier stage directory.
            encoder_provenance: Selected encoder and parent-run metadata.

        Returns:
            A prevalidated study whose trials all use this encoder.
        """
        document = self._classifier_document(
            checkpoint,
            self.classifier_root / encoder_key
            if encoder_key is not None
            else self.classifier_root,
            self.configuration.study("classifier"),
        )
        if encoder_key is not None:
            document["tuning"]["study_name"] += f"-{encoder_key}"
        return Study.from_document(
            ClassifierExperiment,
            document,
            prefix="classifier",
            encoder_provenance=encoder_provenance,
        )

    def _supcon_run(self) -> SupConConfiguration:
        """Return the single SupCon run, which writes to the stage directory."""
        reject_search_tags(self.configuration.supcon, prefix="supcon")
        return SupConConfiguration.from_mapping(
            self._stage_document("supcon", self.supcon_root)
        )

    def _stage_document(
        self,
        section: str,
        output_directory: Path,
        study=None,
    ) -> dict:
        """Merge a stage with the shared data, its outputs and tracking, and its study."""
        document = {
            **deepcopy(getattr(self.configuration, section)),
            **self.configuration.data,
            "output_directory": output_directory,
            "mlflow": self._tracking(section),
        }
        if study is not None:
            document["tuning"] = study.to_dict()
        return document

    def _classifier_document(
        self,
        checkpoint: Path,
        output_directory: Path,
        study=None,
    ) -> dict:
        """Return the classifier stage document with the SupCon checkpoint as its encoder."""
        document = self._stage_document("classifier", output_directory, study)
        document["encoder"] = {"checkpoint": str(checkpoint)}
        return document

    def _tracking(self, section: str) -> dict | None:
        """Return a stage's tracking settings; only classifiers become registry versions."""
        tracking = self.configuration.mlflow
        if tracking is None:
            return None
        elif section == "supcon":
            return asdict(replace(tracking, registered_model_name=None))
        return asdict(tracking)  # the classifier stage

    def _validate_output_paths(self) -> None:
        """Protect shared datasets and model inputs from every generated artifact."""
        candidates = [*self.supcon_configurations, *self.classifier_candidates]
        # A study's candidates share their reference trial's directory.
        runs = list(dict.fromkeys(c.artifacts for c in candidates))
        # The selected encoder is an output of the SupCon stage, not an external input.
        sources = [
            *(f for c in self.supcon_configurations for f in c.input_files()),
            *(
                f
                for c in self.classifier_candidates
                for f in c.input_files()
                if f != c.encoder.checkpoint
            ),
        ]
        data = self.configuration.data
        root = self.configuration.output_directory
        validate_output_paths(
            runs,
            (data["train_dataset"], data["validation_dataset"]),
            sources,
            files=(root / "config.yaml", root / "selection.yaml"),
        )

    def _preflight_encoders(self) -> None:
        """Check every classifier candidate's encoder policies against every SupCon encoder.

        The winning encoder is unknown until the SupCon stage finishes, so a policy
        that fits only some candidates would fail after all SupCon training.
        """
        encoders = [
            build_encoder(configuration.encoder)
            for configuration in self.supcon_configurations
        ]
        for classifier in self.classifier_candidates:
            preflight_encoders(
                encoders,
                freeze=classifier.freeze,
                reinitialization=classifier.reinitialization,
                native=classifier.native_checkpoint,
                full_head=classifier.head == "full",
            )


@result_dataclass(frozen=True)
class TwoStageResult:
    """Report completed stage results without rescoring or scanning artifacts.

    Args:
        output_directory: Pipeline artifact root.
        supcon_results: Completed SupCon runs or trials in order.
        selected_supcon: Configured-metric winner, retaining the first exact tie.
        classifier_results: Completed CE runs or trials in order.
        selected_classifier: Best validated CE result for this invocation.
        mlflow_run_id: Pipeline parent run ID, or None for untracked execution.
    """

    output_directory: Path
    supcon_results: tuple[TrainingResult, ...]
    selected_supcon: TrainingResult
    classifier_results: tuple[TrainingResult, ...]
    selected_classifier: TrainingResult
    mlflow_run_id: str | None = None


def run_two_stage(configuration: TwoStageConfiguration) -> TwoStageResult:
    """Validate, then run, the SupCon stage, select its best.ckpt, and train the classifier stage.

    Args:
        configuration: Parsed pipeline settings; preparation validates every stage.

    Returns:
        Structured results for all candidates, their winner, and the classifier.

    Raises:
        ValueError: Reported candidate metadata is incompatible for ranking.
        OSError: Artifacts cannot be read or written. Stage exceptions propagate
            unchanged; failed candidates are never skipped.
    """
    plan = TwoStagePlan(configuration)
    if plan.supcon_study is not None:
        plan.supcon_study.preflight()
    supcon_experiment = (
        SupConExperiment(plan.supcon_configurations[0])
        if plan.supcon_study is None
        else None
    )
    if configuration.mlflow is None:
        return _run_pipeline(configuration, plan, supcon_experiment)
    tracking = Tracking(configuration.mlflow)
    with tracking.start_run(configuration.output_directory.name) as run:
        mlflow.set_tags(tracking.run_tags())
        result = _run_pipeline(configuration, plan, supcon_experiment, run.info.run_id)
        for name in ("config.yaml", "selection.yaml"):
            mlflow.log_artifact(str(configuration.output_directory / name))
        return result


def _run_pipeline(
    configuration: TwoStageConfiguration,
    plan: TwoStagePlan,
    supcon_experiment: SupConExperiment | None,
    run_id: str | None = None,
) -> TwoStageResult:
    """Run stage composition, using explicit child ownership only when tracking is enabled."""
    root = configuration.output_directory
    root.mkdir(parents=True, exist_ok=True)
    summary_path = root / "selection.yaml"
    empty_summary = {
        "supcon_results": [],
        "selected_supcon": None,
        "classifier_results": [],
        "selected_classifier": None,
    }
    if summary_path.exists():
        # Invalidate only this invocation's active summary before replacing
        # config/checkpoints. Retain prior stage files and unrelated runs.
        summary_path.write_text(yaml.safe_dump(empty_summary), encoding="utf-8")
    (root / "config.yaml").write_text(
        yaml.safe_dump(configuration.to_dict()), encoding="utf-8"
    )
    results, selected = _run_supcon_stage(plan, supcon_experiment, run_id)
    with selected.best_checkpoint.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    logging.getLogger(__name__).info(
        "SupCon selected: %s=%.6g at epoch %d, checkpoint sha256 %s",
        selected.tracked_metric,
        selected.best_value,
        selected.best_epoch,
        checksum[:12],
    )
    summary = {
        **empty_summary,
        "supcon_results": [result.to_dict() for result in results],
        "selected_supcon": {**selected.to_dict(), "checkpoint_sha256": checksum},
        "mlflow_run_id": run_id,
    }
    summary_path.write_text(yaml.safe_dump(summary), encoding="utf-8")
    encoder_provenance = {
        "encoder_run_id": selected.mlflow_run_id,
        "encoder_epoch": selected.best_epoch,
        "encoder_tracked_metric": selected.tracked_metric,
        "encoder_tracked_mode": selected.tracked_mode,
        "encoder_best_value": selected.best_value,
        "pipeline_run_id": run_id,
    }
    classifier_results, selected_classifier, champion_version = _run_classifier_stage(
        configuration, plan, selected, checksum, encoder_provenance, run_id
    )
    summary.update(
        classifier_results=[result.to_dict() for result in classifier_results],
        selected_classifier=selected_classifier.to_dict(),
        registered_champion_version=champion_version,
    )
    summary_path.write_text(yaml.safe_dump(summary), encoding="utf-8")
    return TwoStageResult(
        root,
        tuple(results),
        selected,
        tuple(classifier_results),
        selected_classifier,
        run_id,
    )


def _run_supcon_stage(
    plan: TwoStagePlan, supcon_experiment: SupConExperiment | None, run_id: str | None
) -> tuple[list[TrainingResult], TrainingResult]:
    """Run the SupCon study or single run and return its results and winner."""
    logging.getLogger(__name__).info("Stage 1/2: SupCon")
    if plan.supcon_study is not None:
        study = plan.supcon_study.run(parent_run_id=run_id)
        return list(study.results), study.selected
    else:
        result = supcon_experiment.run_with_result(parent_run_id=run_id)
        return [result], result


def _run_classifier_stage(
    configuration: TwoStageConfiguration,
    plan: TwoStagePlan,
    selected: TrainingResult,
    checksum: str,
    encoder_provenance: Mapping,
    run_id: str | None,
) -> tuple[tuple[TrainingResult, ...], TrainingResult, str | None]:
    """Train the classifier study or single run on the selected encoder.

    Args:
        configuration: Parsed pipeline settings.
        plan: The validated plan built from ``configuration``.
        selected: Selected SupCon result.
        checksum: SHA-256 of the selected best.pt; keys the classifier study.
        encoder_provenance: Selected encoder and parent-run metadata.
        run_id: Pipeline parent run, or None when untracked.

    Returns:
        All completed results, the winner, and the champion version after promotion.
    """
    logging.getLogger(__name__).info("Stage 2/2: classifier")
    encoder = selected.best_checkpoint.resolve()
    if configuration.study("classifier") is not None:
        study = plan.classifier_study(encoder, checksum[:12], encoder_provenance).run(
            parent_run_id=run_id
        )
        return study.results, study.selected, study.registered_champion_version
    classifier_configuration = plan.classifier_run(encoder)
    experiment = ClassifierExperiment(
        classifier_configuration, encoder_provenance=encoder_provenance
    )
    # Promote explicitly, as a study does, to report the champion version.
    result = experiment.run_with_result(parent_run_id=run_id, defer_promotion=True)
    champion = ClassifierExperiment.promote(classifier_configuration, result)
    return (result,), result, champion
