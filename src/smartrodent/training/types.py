"""Cross-framework training outputs: what every framework returns.

Shared by every training block (``study``, ``mlops``, ``pipelines``) and every
framework. A framework returns a ``TrainingResult``; the rest read it.
"""

from collections.abc import Sequence
from pathlib import Path

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from smartrodent.core.config.settings import FiniteNumber, Mode, Nonblank, settings_dict


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class Objective:
    """Identify the metric and direction used to compare trained results.

    Args:
        metric: Metric reported by the result.
        mode: Whether lower or higher values of the metric are better.
    """

    metric: Nonblank
    mode: Mode

    def check(self, result: "TrainingResult", split: Path) -> None:
        """Reject a result that reports a different objective or validation split.

        Args:
            result: Completed training result.
            split: Validation split every compared result must share.

        Raises:
            ValueError: The result's metric, direction, or split differs.
        """
        if result.tracked_metric != self.metric:
            raise ValueError(
                f"Result reported tracked metric '{result.tracked_metric}', "
                f"expected '{self.metric}'"
            )
        if result.tracked_mode != self.mode:
            raise ValueError(
                f"Result reported tracked mode '{result.tracked_mode}', "
                f"expected '{self.mode}'"
            )
        if result.validation_dataset is None or (
            result.validation_dataset.resolve() != split.resolve()
        ):
            raise ValueError("Result validation dataset does not match")

    def select_best(self, results: Sequence["TrainingResult"]) -> "TrainingResult":
        """Choose a result using this objective and a shared validation split.

        Args:
            results: Nonempty completed runs ordered by the caller's tie preference.

        Returns:
            The original winning result. The first result wins an exact tie.

        Raises:
            ValueError: No results, a result has a different objective or split,
                or lacks one.
        """
        if not results:
            raise ValueError("Cannot select a winner from an empty set of results")
        split = results[0].validation_dataset
        if split is None:
            raise ValueError("Automatic experiment ranking requires validation data")
        split = split.resolve()
        for result in results:
            self.check(result, split)
        rank = min if self.mode == "min" else max
        return rank(results, key=lambda result: result.best_value)


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class TrainingResult:
    """Describe a completed run without inspecting checkpoint files.

    Args:
        output_directory: Directory containing the run's artifacts.
        last_checkpoint: Latest completed checkpoint.
        best_checkpoint: Checkpoint selected by the configured tracking metric.
        best_epoch: Epoch stored in the best checkpoint.
        tracked_metric: Name of the metric used to choose the best epoch.
        tracked_mode: ``min`` or ``max`` comparison direction.
        best_value: Original metric value, not an internally sign-inverted score.
        validation_dataset: Validation split, or ``None`` for training-only runs.
        mlflow_run_id: Tracking run ID when MLflow is enabled.
        registered_model_version: Published classifier version, when registered.
        onnx_model: ONNX file exported from the best checkpoint, when export is configured.
    """

    output_directory: Path
    last_checkpoint: Path
    best_checkpoint: Path
    best_epoch: int
    tracked_metric: Nonblank
    tracked_mode: Mode
    best_value: FiniteNumber
    validation_dataset: Path | None = None
    mlflow_run_id: str | None = None
    registered_model_version: str | None = None
    onnx_model: Path | None = None

    def to_dict(self) -> dict:
        """Serialize result paths without changing scores or optional registry metadata.

        Returns:
            YAML-compatible fields retaining the original, unnormalized paths.
        """
        return settings_dict(self)


class TrialConfigurationError(ValueError):
    """A sampled combination of otherwise valid values is not a valid configuration.

    Framework-independent so both ``study`` (around building a configuration from a
    document) and a framework's own ``Trainable.train`` (around building its stage
    from that configuration) can raise it without either importing the other.
    """
