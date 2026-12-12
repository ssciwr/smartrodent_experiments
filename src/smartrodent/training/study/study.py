"""Run Optuna studies of one search space with any training framework.

``Study`` is trainer-independent: it samples a search space, resolves each trial
into a concrete document, and asks a ``Trainable`` to turn that document into a
validated configuration and train it. A framework satisfies ``Trainable`` without
importing this module (D16): any object with ``protected()``, ``configure()`` and
``train()`` works, whether those are classmethods of a stage class (as every
current Lightning stage provides) or plain methods of a test double.
"""

import itertools
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass as result_dataclass
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, Protocol

import optuna
import yaml

from smartrodent.core.config import loading as config_loading
from smartrodent.training.study.configuration import StudyConfiguration
from smartrodent.training.study.search_space import SearchSpace
from smartrodent.training.types import (
    Objective,
    TrainingResult,
    TrialConfigurationError,
)

type EpochCallback = Callable[[int, float], None]
type TrialRunner = Callable[[dict, Path, EpochCallback], TrainingResult]


class Trainable(Protocol):
    """What ``Study.from_document`` needs from a framework's stage.

    Structural: a framework satisfies this without importing ``study`` (D16). The
    three required members may be classmethods of a stage class, as Lightning's
    stages provide, or plain methods of any other object; ``Study`` only calls
    them. Two further members are optional and read with ``getattr``, so a
    `Trainable` need not provide them: ``promote(reference, selected)`` compares
    a study's winner with a registry and returns the retained version, and
    ``identity_extra(configurations)`` returns extra JSON-compatible identity
    data (e.g. an encoder checksum) that a resumed study must still match.
    """

    def protected(self) -> tuple[str, ...]:
        """Return dotted paths that may not carry a search tag."""
        ...

    def configure(self, document: Mapping, directory: Path) -> Any:
        """Build one validated configuration from a resolved document."""
        ...

    def train(
        self, configuration: Any, epoch_callback: EpochCallback, **kwargs
    ) -> TrainingResult:
        """Train one configuration, reporting epochs to the callback."""
        ...


def is_study_configuration(path: str | Path) -> bool:
    """Return whether a configuration file defines an Optuna study (a tuning section).

    Args:
        path: Configuration file.

    Returns:
        True when the document is a mapping with a ``tuning`` key.
    """
    document = config_loading.load_yaml(path)
    return isinstance(document, Mapping) and "tuning" in document


@result_dataclass(frozen=True)
class StudyResult:
    """All trials of a study, its completed results, and the selected winner.

    Args:
        output_directory: Study root containing ``study.yaml`` and trial directories.
        study_name: Optuna study name.
        direction: ``maximize`` or ``minimize``.
        trials: Report rows for every trial, in trial-number order, with decoded
            parameter values.
        results: Completed trial results, in trial-number order.
        selected: Best completed result (earliest on exact ties), or None.
        selected_trial_number: Trial number of ``selected``, or None.
        best_params: Decoded parameter values of ``selected``, or None.
        registered_champion_version: Registry alias version after promotion, when
            a classifier study registers models; not part of ``study.yaml``.
    """

    output_directory: Path
    study_name: str
    direction: str
    trials: tuple[dict, ...]
    results: tuple[TrainingResult, ...]
    selected: TrainingResult | None
    selected_trial_number: int | None
    best_params: dict | None
    registered_champion_version: str | None = None

    def to_dict(self) -> dict:
        """Return the portable ``study.yaml`` report.

        Returns:
            YAML-compatible study metadata.
        """
        selected = (
            {
                "number": self.selected_trial_number,
                "params": dict(self.best_params),
                "result": self.selected.to_dict(),
            }
            if self.selected is not None
            else None
        )
        return {
            "output_directory": str(self.output_directory),
            "study_name": self.study_name,
            "direction": self.direction,
            "trials": [dict(trial) for trial in self.trials],
            "selected_trial": selected,
        }


class _PruningReporter:
    """Epoch callback that reports values to a trial and stops it when pruned."""

    def __init__(self, trial: optuna.Trial):
        """Bind the callback to the running trial."""
        self.trial = trial

    def __call__(self, epoch: int, value: float) -> None:
        """Report one epoch's tracked value; raise TrialPruned when told to prune."""
        self.trial.report(value, epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned(f"Pruned after epoch {epoch} with value {value}")


class Study:
    """Run trials of one search space with Optuna and report and rank them.

    Optuna's own ``study.optimize`` loop runs the trials: it honors n_trials and
    timeout, records pruned and failed trials, and lets exhaustive samplers stop
    the study, which a hand-written ask-and-tell loop would have to replicate. A
    grid is a space of categorical parameters searched by ``BruteForceSampler``.

    Construct directly for the generic loop (any framework, including a plain
    test double); use ``from_document`` to study a framework's stage from a raw
    configuration document, as every current Lightning script does.

    Args:
        space: Parameters to sample.
        settings: Study settings.
        run_trial: Trains one resolved document in the given directory, reporting
            epochs to the callback, and returns its result.
        output_directory: Study root for ``study.yaml`` and ``trial_NNNN`` directories.
        objective: Ranking every result must report.
        validation_dataset: Shared validation split; required to rank trials.
        identity: Further label -> JSON-compatible value pairs that a resumed study must
            match, e.g. the checksum of the encoder every trial trains on.
        trainable: The stage studied, when built via ``from_document``; used only
            to promote a champion after the run. None for the generic loop.
        reference: The reference configuration (all parameters at their first
            value), when built via ``from_document``.
    """

    # Anticipated per-trial failures: a diverging configuration and an invalid
    # combination of individually valid values. Both fail one trial only.
    _anticipated_failures: ClassVar[tuple] = (
        FloatingPointError,
        TrialConfigurationError,
    )

    def __init__(
        self,
        space: SearchSpace,
        settings: StudyConfiguration,
        run_trial: TrialRunner,
        *,
        output_directory: str | Path,
        objective: Objective,
        validation_dataset: Path,
        identity: Mapping[str, Any] | Callable[[], Mapping[str, Any]] | None = None,
        trainable: Trainable | None = None,
        reference: Any = None,
    ):
        """Store the study's parts; nothing is created before ``run``.

        Args:
            identity: Either the extra identity mapping itself, or a zero-argument
                callable returning it lazily (``from_document`` uses the latter,
                since a classifier's encoder checksum must not be computed before
                the encoder exists; see ``_identities``).
        """
        if validation_dataset is None:
            raise ValueError(
                "An Optuna study requires a validation_dataset to rank its trials"
            )
        self.space = space
        self.settings = settings
        self.output_directory = Path(output_directory)
        self.objective = objective
        self.validation_dataset = validation_dataset
        self._identity_extra = (
            identity if callable(identity) else (lambda: identity or {})
        )
        self.trainable = trainable
        self.reference = reference
        self.configurations: tuple = ()
        # A fresh run_trial per run() call, so each carries that invocation's own
        # parent_run_id (as the old per-call glue class did); the generic path
        # ignores the parent id and always returns the same fixed callable.
        self._build_run_trial: Callable[[str | None], TrialRunner] = (
            lambda _parent_run_id: run_trial
        )

    @classmethod
    def from_document(
        cls,
        trainable: Trainable,
        document: Mapping,
        *,
        prefix: str = "",
        **experiment_kwargs,
    ) -> "Study":
        """Prepare a study over one stage's standalone configuration document.

        The document is prevalidated here; ``run`` trains the trials.

        Args:
            trainable: The stage whose configuration and training the trials use.
            document: Configuration with ``!suggest-*`` tags and a tuning section.
            prefix: Dotted path of the stage inside a pipeline document, for naming.
            **experiment_kwargs: Extra keyword arguments forwarded to every trial's
                training call, e.g. a classifier's ``encoder_provenance``.

        Returns:
            The prepared study.
        """
        if not isinstance(document, Mapping):
            raise ValueError("A study configuration must be a mapping")
        values = dict(document)
        if "tuning" not in values:
            raise ValueError("An Optuna study requires a tuning section")
        settings = StudyConfiguration.from_mapping(values.pop("tuning"))
        # The space first: it rejects a tag on output_directory with a clear message.
        space = SearchSpace.from_document(
            values, protected=trainable.protected(), prefix=prefix
        )
        if values.get("output_directory") is None:
            raise ValueError("An Optuna study requires an output_directory")
        output_directory = Path(values["output_directory"])
        reference_directory = output_directory / "trial_0000"
        configurations = tuple(
            space.validate_candidates(
                partial(trainable.configure, directory=reference_directory)
            )
        )
        cls._reject_inputs_inside_outputs(configurations, output_directory)
        reference = configurations[0]
        objective = Objective(reference.objective.metric, reference.objective.mode)

        def build_run_trial(parent_run_id: str | None) -> TrialRunner:
            """Bind this invocation's parent run, as the per-call glue once did."""

            def run_trial(doc: dict, directory: Path, epoch_callback) -> TrainingResult:
                """Validate one sampled document, then train it unwrapped.

                Only building the configuration is an anticipated per-trial
                failure (an unfitting sampled combination); once a valid
                configuration exists, any error from actually training,
                exporting or publishing it must stop the study, not be
                misreported as a bad sample.
                """
                try:
                    configuration = trainable.configure(doc, directory)
                except (ValueError, TypeError) as error:
                    raise TrialConfigurationError(
                        f"Sampled configuration is invalid: {error}"
                    ) from error
                return trainable.train(
                    configuration,
                    epoch_callback,
                    parent_run_id=parent_run_id,
                    **experiment_kwargs,
                )

            return run_trial

        identity_extra = getattr(trainable, "identity_extra", None)
        study = cls(
            space,
            settings,
            build_run_trial(None),
            output_directory=output_directory,
            objective=objective,
            validation_dataset=reference.validation_dataset,
            identity=(
                partial(identity_extra, configurations)
                if identity_extra is not None
                else None
            ),
            trainable=trainable,
            reference=reference,
        )
        study.configurations = configurations
        study._build_run_trial = build_run_trial
        return study

    @classmethod
    def from_yaml(
        cls, trainable: Trainable, path: str | Path, **experiment_kwargs
    ) -> "Study":
        """Load and prevalidate a study configuration file.

        Args:
            trainable: The stage to study.
            path: YAML file; paths inside are relative to the working directory.
            **experiment_kwargs: Extra keyword arguments forwarded to training.

        Returns:
            The prepared study.
        """
        return cls.from_document(
            trainable, config_loading.load_yaml(path), **experiment_kwargs
        )

    @staticmethod
    def _reject_inputs_inside_outputs(configurations, output_directory: Path) -> None:
        """Keep every candidate's inputs out of the study directory.

        Trials and ``study.yaml`` are written there under names only known at run
        time, so an input inside it could be overwritten by a later trial.
        """
        root = output_directory.resolve()
        for configuration in configurations:
            for source in configuration.input_files():
                if source is not None and Path(source).resolve().is_relative_to(root):
                    raise ValueError(
                        f"Input {source} lies inside the study output directory {root}, "
                        "where trials write their artifacts"
                    )

    @property
    def direction(self) -> str:
        """Return Optuna's direction name for the objective's mode."""
        return "maximize" if self.objective.mode == "max" else "minimize"

    def preflight(self) -> None:
        """Check the output directory and stored study without running or recording anything.

        Used before long earlier work, e.g. the SupCon stage of a pipeline. The extra
        identity is not checked: it may only be known once that work is done.

        Raises:
            ValueError: ``run`` would refuse the output directory or the stored study.
        """
        self._check_output_directory()
        if self.settings.storage is None:
            return  # an in-memory study is always new
        try:
            study = optuna.load_study(
                study_name=self.settings.study_name, storage=self.settings.storage
            )
        except KeyError:
            return  # a new study in persistent storage
        if not self.settings.load_if_exists:
            raise self._duplicate_error()
        self._verify_direction(study)
        self._verify_identities(
            study, self._identities(include_extra=False), record=False
        )

    def run(self, *, parent_run_id: str | None = None) -> StudyResult:
        """Run this invocation's trials, tracking under one parent run when configured.

        Args:
            parent_run_id: Active pipeline run to parent trials to; when None and
                tracking is enabled, the study opens its own parent run.

        Returns:
            The study's report, including trials of earlier invocations when resumed,
            and the champion version when the trainable registers and promotes models.

        Raises:
            ValueError: The study cannot be created or resumed as configured, a result
                disagrees with the objective, or no trial completed.
            Exception: Unanticipated trial errors propagate unchanged after the trial
                is recorded as failed and the report is written.
        """
        # A framework's reference configuration may carry mlops settings (every
        # current Lightning stage configuration does); a non-Lightning trainable
        # (or the generic constructor path) has no `.mlflow`, so tracking stays off.
        mlflow_settings = getattr(self.reference, "mlflow", None)
        if mlflow_settings is None or parent_run_id is not None:
            return self._finish(self._run(parent_run_id))
        import mlflow

        from smartrodent.training.mlops.tracking import Tracking

        tracking = Tracking(mlflow_settings)
        with tracking.start_run(self.output_directory.name) as run:
            mlflow.set_tags(tracking.run_tags())
            try:
                result = self._run(run.info.run_id)
            finally:
                report = self.output_directory / "study.yaml"
                if report.is_file():
                    mlflow.log_artifact(str(report))
            if result.selected is not None:
                mlflow.log_metric(
                    f"best_validation_{self.objective.metric}",
                    result.selected.best_value,
                )
            return self._finish(result)

    def _finish(self, result: StudyResult) -> StudyResult:
        """Compare only the study winner against the registered champion, if any."""
        if self.trainable is None or result.selected is None:
            return result
        promote = getattr(self.trainable, "promote", None)
        if promote is None:
            return result
        version = promote(self.reference, result.selected)
        if version is None:
            return result
        return replace(result, registered_champion_version=version)

    def _run(self, parent_run_id: str | None) -> StudyResult:
        """Run the Optuna loop itself, independent of any tracking wrapper."""
        self._check_output_directory()
        study = self._open_study()
        self.output_directory.mkdir(parents=True, exist_ok=True)
        # Optuna's own "Trial N finished" line shows categoricals as raw indices; the
        # trial lines of this class show the decoded values instead.
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        # Position within this invocation, so a resumed study counts from 1 again.
        self._positions = itertools.count(1)
        run_trial = self._build_run_trial(parent_run_id)
        try:
            study.optimize(
                partial(self._objective, run_trial=run_trial),
                n_trials=self.settings.n_trials,
                timeout=self.settings.timeout,
                catch=self._anticipated_failures,
                callbacks=[
                    lambda study, trial: self._write_report(self._summarize(study))
                ],
            )
        finally:
            # Optuna skips callbacks for re-raised errors; keep the report accurate.
            report = self._summarize(study)
            self._write_report(report)
        if report.selected is None:
            raise ValueError(
                f"Study '{self.settings.study_name}' has no completed trial"
            )
        return report

    def _check_output_directory(self) -> None:
        """Refuse a directory holding another study's trials, which would be overwritten."""
        report = self.output_directory / "study.yaml"
        if not report.is_file():
            return
        values = yaml.safe_load(report.read_text(encoding="utf-8"))
        existing = values.get("study_name") if isinstance(values, Mapping) else None
        if existing != self.settings.study_name:
            raise ValueError(
                f"{self.output_directory} holds trials of study '{existing}'; use another "
                f"output_directory for study_name '{self.settings.study_name}'"
            )

    def _open_study(self) -> optuna.Study:
        """Create or resume the study, refusing a changed direction or search space."""
        settings = self.settings
        try:
            study = optuna.create_study(
                study_name=settings.study_name,
                storage=settings.storage,
                sampler=settings.build_sampler(),
                pruner=settings.build_pruner(),
                direction=self.direction,
                load_if_exists=settings.load_if_exists,
            )
        except optuna.exceptions.DuplicatedStudyError as error:
            raise self._duplicate_error() from error
        self._verify_direction(study)
        self._verify_identities(
            study, self._identities(include_extra=True), record=True
        )
        return study

    def _duplicate_error(self) -> ValueError:
        """Describe an existing study that was not requested to be resumed."""
        return ValueError(
            f"Study '{self.settings.study_name}' already exists in {self.settings.storage}; "
            "set load_if_exists: true to resume it or choose another study_name"
        )

    def _verify_direction(self, study: optuna.Study) -> None:
        """Refuse a stored study optimizing in the other direction."""
        stored_direction = study.direction.name.lower()
        if stored_direction != self.direction:
            raise ValueError(
                f"Stored study '{self.settings.study_name}' has direction {stored_direction}, "
                f"but mode '{self.objective.mode}' requires {self.direction}"
            )

    def _identities(self, *, include_extra: bool) -> dict[str, Any]:
        """Return label -> value pairs that define which trials are comparable.

        The extra identity (e.g. a classifier's encoder checksum) is computed
        only here, on an actual run, never during ``from_document``'s
        prevalidation: preflight checks a placeholder encoder that may not
        exist yet, so digesting it would fail before the encoder is trained.
        """
        identities = {
            "search space": self.space.to_dict(),
            "objective": {
                "tracked_metric": self.objective.metric,
                "tracked_mode": self.objective.mode,
                "validation_dataset": str(self.validation_dataset.resolve()),
            },
        }
        if include_extra:
            identities.update(
                json.loads(json.dumps(self._identity_extra(), default=str))
            )
        return identities

    def _verify_identities(
        self, study: optuna.Study, identities: Mapping, *, record: bool
    ) -> None:
        """Compare stored identities; record missing ones of a new study when requested."""
        name = self.settings.study_name
        for label, expected in identities.items():
            key = label.replace(" ", "_")
            stored = study.user_attrs.get(key)
            if stored is None and study.trials:
                raise ValueError(
                    f"Stored study '{name}' has trials but no recorded {label}"
                )
            elif stored is None and record:
                study.set_user_attr(key, json.loads(json.dumps(expected, default=str)))
            elif stored is None:
                pass  # a new study: recorded when it runs
            elif stored != json.loads(json.dumps(expected, default=str)):
                raise ValueError(
                    f"Stored study '{name}' uses a different {label}; "
                    "start a new study (new study_name and output_directory) instead"
                )
            else:
                pass  # resuming with the same identity

    def _objective(self, trial: optuna.Trial, *, run_trial: TrialRunner) -> float:
        """Train one sampled configuration and return its configured best value."""
        params = self.space.sample(trial)
        directory = self.output_directory / f"trial_{trial.number:04d}"
        label = f"trial {next(self._positions)}/{self.settings.n_trials}"
        described = ", ".join(
            f"{name}={value}" for name, value in self.space.decode(params).items()
        )
        logger = logging.getLogger(__name__)
        logger.info("%s started: %s", label, described)
        try:
            result = run_trial(
                self.space.resolve(params),
                directory,
                _PruningReporter(trial),
            )
            self.objective.check(result, self.validation_dataset)
        except optuna.TrialPruned:
            raise
        except self._anticipated_failures as error:
            # Re-raised unchanged so Optuna's catch= marks the trial FAIL and continues.
            self._record_failure(trial, error, label)
            raise
        except Exception as error:
            # Deliberately unwrapped: unanticipated errors stop the study and reach the
            # caller as raised; Optuna marks the trial FAIL on the way out.
            self._record_failure(trial, error, label)
            raise
        logger.info(
            "%s finished: %s=%.6g (%s)",
            label,
            result.tracked_metric,
            result.best_value,
            described,
        )
        trial.set_user_attr("result", result.to_dict())
        return result.best_value

    @staticmethod
    def _record_failure(trial: optuna.Trial, error: Exception, label: str) -> None:
        """Keep a failed trial's reason for the report and show it in the log."""
        reason = f"{type(error).__name__}: {error}"
        trial.set_user_attr("error", reason)
        logging.getLogger(__name__).error("%s failed: %s", label, reason)

    def _summarize(self, study: optuna.Study) -> StudyResult:
        """Rebuild the report and winner from storage, covering resumed trials."""
        rows, completed = [], []
        for trial in sorted(
            study.get_trials(deepcopy=False), key=lambda item: item.number
        ):
            result = self._completed_result(trial)
            rows.append(
                {
                    "number": trial.number,
                    "state": trial.state.name,
                    "params": self.space.decode(trial.params),
                    "value": trial.value,
                    "intermediate_values": dict(trial.intermediate_values),
                    "result": result.to_dict() if result is not None else None,
                    "error": trial.user_attrs.get("error"),
                }
            )
            if result is not None:
                completed.append((trial, result))
        results = [result for _, result in completed]
        # Configured direction; the earliest trial wins an exact tie.
        selected = self.objective.select_best(results) if results else None
        winner = next(
            (trial for trial, result in completed if result is selected), None
        )
        return StudyResult(
            output_directory=self.output_directory,
            study_name=self.settings.study_name,
            direction=self.direction,
            trials=tuple(rows),
            results=tuple(results),
            selected=selected,
            selected_trial_number=winner.number if winner is not None else None,
            best_params=self.space.decode(winner.params)
            if winner is not None
            else None,
        )

    @staticmethod
    def _completed_result(trial: optuna.trial.FrozenTrial) -> TrainingResult | None:
        """Return a completed trial's stored result, or None for any other state."""
        if trial.state != optuna.trial.TrialState.COMPLETE:
            return None
        elif "result" not in trial.user_attrs:
            raise ValueError(f"Completed trial {trial.number} has no recorded result")
        else:
            return TrainingResult(**trial.user_attrs["result"])

    def _write_report(self, report: StudyResult) -> None:
        """Persist the current report, replacing the previous one."""
        (self.output_directory / "study.yaml").write_text(
            yaml.safe_dump(report.to_dict(), sort_keys=False), encoding="utf-8"
        )
