"""Validated configuration of one Ultralytics training / tuning / export setup."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

import mlflow
from pydantic import AfterValidator, ConfigDict, Field, model_validator, with_config
from pydantic.dataclasses import dataclass
from ultralytics import settings
from ultralytics.cfg import DEFAULT_CFG_DICT, get_cfg

from smartrodent.core.config.settings import (
    Count,
    Name,
    Nonblank,
    PathSetting,
    Probability,
)

# Arguments that the settings own: passing them through the kwargs would let two
# places decide the same fact.
_RESERVED_KEYS = ("data", "model", "task")


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class MlflowTrackingConfiguration:
    """Configure local MLflow tracking for training and tuning operations.

    Args:
        tracking_uri: MLflow tracking URI, e.g. ``sqlite:///mlflow.db``.
        train_experiment_name: Experiment that training runs are logged to.
        tune_experiment_name: Experiment that tuning runs are logged to.
    """

    tracking_uri: Nonblank
    train_experiment_name: Nonblank
    tune_experiment_name: Nonblank

    def configure(self, operation: Literal["train", "tune"]) -> None:
        """Configure MLflow and Ultralytics for one tracked operation.

        Args:
            operation: Whether the imminent operation is training or tuning.
        """
        experiment_name = (
            self.train_experiment_name
            if operation == "train"
            else self.tune_experiment_name
        )
        # Ultralytics' MLflow callback reads these process settings when it starts
        # its run, while the direct calls create/select the configured experiment.
        os.environ["MLFLOW_TRACKING_URI"] = self.tracking_uri
        os.environ["MLFLOW_EXPERIMENT_NAME"] = experiment_name
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(experiment_name)
        settings.update({"mlflow": True})


def _reject_reserved_keys(kwargs):
    """Reject keys that are configured through dedicated settings fields."""
    reserved = [key for key in _RESERVED_KEYS if key in kwargs]
    if reserved:
        raise ValueError(f"set {reserved} as top-level settings, not in the kwargs")
    return kwargs


def _reject_opset(kwargs):
    """Reject ``opset`` so Ultralytics keeps using its own best ONNX opset."""
    if "opset" in kwargs:
        raise ValueError("opset must not be set: Ultralytics picks its best opset")
    return kwargs


def _check_bounds(bounds):
    """Require ``low <= high`` in a search-space range."""
    if bounds[0] > bounds[1]:
        raise ValueError(f"low bound {bounds[0]} is above high bound {bounds[1]}")
    return bounds


# int | float (not float alone) keeps integer ranges such as close_mosaic as given.
type Bound = (
    Annotated[int, Field(strict=True)]
    | Annotated[float, Field(strict=True, allow_inf_nan=False)]
)
# (low, high) or (low, high, mutation gain). Lists from YAML become tuples, which is
# the range format Ultralytics' tuner expects.
type Bounds = Annotated[
    tuple[Bound, Bound] | tuple[Bound, Bound, Probability],
    AfterValidator(_check_bounds),
]


@with_config(ConfigDict(extra="allow"))
class _TrainKwargs(TypedDict):
    """Native ``YOLO.train`` arguments; only the ones we depend on are required."""

    project: PathSetting
    optimizer: Name


@with_config(ConfigDict(extra="allow"))
class _ExportKwargs(TypedDict):
    """Native ``YOLO.export`` arguments."""

    format: Name


@with_config(ConfigDict(extra="allow"))
class _TuneKwargs(TypedDict):
    """Tuner options; every other key overrides the matching ``train_kwargs`` value."""

    iterations: Count
    space: Annotated[dict[Name, Bounds], Field(min_length=1)]


# The keys that configure the tuner itself; every other tune key overrides a train one.
_TUNER_KEYS = tuple(_TuneKwargs.__annotations__)

type TrainKwargs = Annotated[_TrainKwargs, AfterValidator(_reject_reserved_keys)]
type ExportKwargs = Annotated[_ExportKwargs, AfterValidator(_reject_opset)]
type TuneKwargs = Annotated[_TuneKwargs, AfterValidator(_reject_reserved_keys)]


def _validate_with_ultralytics(label: str, arguments: Mapping[str, Any]) -> None:
    """Let Ultralytics' own config validation judge names and value types.

    Args:
        label: Which kwargs are validated, for the error message.
        arguments: Native Ultralytics arguments.

    Raises:
        ValueError: If Ultralytics rejects an argument name or type.
    """
    try:
        get_cfg(overrides=dict(arguments))
    except (SyntaxError, TypeError, ValueError) as error:
        raise ValueError(f"{label}: {error}") from error


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class UltralyticsSettings:
    """Validated configuration of one Ultralytics training / tuning / export setup.

    Args:
        task: ``detect`` or ``classify``.
        model: Weights file or Ultralytics model name.
        dataset: Dataset root as created by the ``create-dataset`` CLI command.
        train_kwargs: Arguments of ``YOLO.train``; ``project`` and ``optimizer``
            are required.
        export_kwargs: Arguments of ``YOLO.export``; ``format`` is required.
        tune_kwargs: ``iterations``, ``space`` and any real overrides of
            ``train_kwargs`` for ``YOLO.tune``; ``None`` disables tuning.
        mlflow: Optional MLflow tracking; ``None`` turns Ultralytics' MLflow off.
    """

    task: Literal["detect", "classify"]
    model: PathSetting
    dataset: PathSetting
    train_kwargs: TrainKwargs
    export_kwargs: ExportKwargs
    tune_kwargs: TuneKwargs | None = None
    mlflow: MlflowTrackingConfiguration | None = None

    @model_validator(mode="after")
    def _validate_against_ultralytics(self):
        """Check kwargs against Ultralytics and the tune/train overlap rules."""
        _validate_with_ultralytics("train_kwargs", self.train_kwargs)
        if self.tune_kwargs is None:
            return self

        unknown = self.tune_kwargs["space"].keys() - DEFAULT_CFG_DICT.keys()
        if unknown:
            raise ValueError(
                f"tune space: not Ultralytics arguments: {sorted(unknown)}"
            )
        repeated = [
            key
            for key, value in self._tune_overrides.items()
            if key in self.train_kwargs and self.train_kwargs[key] == value
        ]
        if repeated:
            raise ValueError(
                f"tune_kwargs repeat the train_kwargs values of {repeated}: "
                "list only real overrides"
            )
        _validate_with_ultralytics("tune_kwargs", self._merged_train_arguments)
        return self

    @property
    def _tune_overrides(self) -> dict[str, Any]:
        """The tune kwargs that are overrides of train arguments."""
        return {
            key: value
            for key, value in self.tune_kwargs.items()
            if key not in _TUNER_KEYS
        }

    @property
    def _merged_train_arguments(self) -> dict[str, Any]:
        """Train arguments with the tune overrides applied on top."""
        return {**self.train_kwargs, **self._tune_overrides}

    @property
    def train_project(self) -> Path:
        """Absolute training project; a relative one resolves against the cwd."""
        # Ultralytics would put a relative project under its own runs_dir. absolute()
        # rather than resolve() so symlinks (e.g. DVC-managed dirs) are not followed.
        return Path(self.train_kwargs["project"]).absolute()

    @property
    def tune_project(self) -> Path:
        """Absolute tuning project: the tune override, else the train project."""
        if self.tune_kwargs is not None and "project" in self.tune_kwargs:
            return Path(self.tune_kwargs["project"]).absolute()
        return self.train_project

    @property
    def tune_arguments(self) -> dict[str, Any]:
        """Arguments for ``YOLO.tune`` besides ``data``.

        ``project`` is the one given in the settings; ``UltralyticsTrainer`` overrides
        it with the absolute, working-directory-based ``tune_project``.

        Raises:
            ValueError: If no ``tune_kwargs`` are configured.
        """
        if self.tune_kwargs is None:
            raise ValueError("no tune_kwargs configured: tuning is not set up")
        return {
            **self._merged_train_arguments,
            **{key: self.tune_kwargs[key] for key in _TUNER_KEYS},
        }
