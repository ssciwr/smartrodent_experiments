"""Settings of the two-stage SupCon -> classifier pipeline."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, field
from pathlib import Path
from typing import TypedDict

from pydantic import ConfigDict, with_config
from pydantic.dataclasses import dataclass

from smartrodent.core.config import loading as config_loading
from smartrodent.core.config.settings import (
    ClassNames,
    MappingInput,
    parse_settings,
    settings_dict,
)
from smartrodent.core.logging_setup import LoggingConfiguration
from smartrodent.training.mlops.configuration import MlflowConfiguration
from smartrodent.training.study.configuration import StudyConfiguration


@with_config(ConfigDict(extra="forbid"))
class SharedData(TypedDict):
    """Keep pipeline data concrete while stage settings may still contain search tags."""

    train_dataset: Path
    validation_dataset: Path
    class_names: ClassNames


def _plain_values(value):
    """Copy configuration/result containers into YAML-compatible builtins."""
    if isinstance(value, Mapping):
        return {key: _plain_values(item) for key, item in value.items()}
    elif isinstance(value, (list, tuple)):
        return [_plain_values(item) for item in value]
    elif isinstance(value, Path):
        return str(value)
    else:
        return deepcopy(value)


def _validate_stage_ownership(settings: Mapping, section: str) -> None:
    """Reject stage overrides of the settings the pipeline owns or supplies."""
    reserved = {
        "train_dataset",
        "validation_dataset",
        "class_names",
        "output_directory",
        "mlflow",
        "tuning",
        "logging",
    }
    if section == "classifier":
        reserved.add("encoder")  # supplied by the pipeline: the winning SupCon encoder
    conflicts = reserved & set(settings)
    if conflicts:
        raise ValueError(
            f"{section} cannot override shared or deferred settings: {sorted(conflicts)}"
        )


@dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class StageStudies:
    """Optuna study settings per pipeline stage; an omitted stage runs once.

    Args:
        supcon: Study settings for the SupCon stage, or None.
        classifier: Study settings for the classifier stage, or None.
    """

    supcon: MappingInput[StudyConfiguration] | None = None
    classifier: MappingInput[StudyConfiguration] | None = None

    def __post_init__(self):
        """An empty section is a mistake rather than a request for single runs."""
        if self.supcon is None and self.classifier is None:
            raise ValueError("tuning must configure a study for at least one stage")


@dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class TwoStageConfiguration:
    """The settings of one pipeline, as written; ``TwoStagePlan`` prepares its stages.

    Paths follow the standalone scripts: relative to the working directory. Coupled
    targets use full document paths.

    Args:
        output_directory: Root for the unified configuration and stage artifacts.
        data: Shared training/validation paths and class names, never a test split.
        supcon: Standalone SupCon settings without data or output overrides.
        classifier: Standalone CE settings without an encoder, which SupCon supplies.
        mlflow: Optional shared tracking; registry publication applies only to CE.
        tuning: Optional per-stage Optuna study settings; tagged stages need one.
        logging: Console noise filter of the training script.
    """

    output_directory: Path
    data: SharedData
    supcon: dict[str, object]
    classifier: dict[str, object]
    mlflow: MappingInput[MlflowConfiguration] | None = None
    tuning: MappingInput[StageStudies] | None = None
    logging: MappingInput[LoggingConfiguration] = field(
        default_factory=LoggingConfiguration
    )

    def __post_init__(self):
        """Keep shared data, outputs, tracking and the encoder owned by the pipeline root."""
        for section in ("supcon", "classifier"):
            _validate_stage_ownership(getattr(self, section), section)

    def study(self, stage: str) -> StudyConfiguration | None:
        """Return a stage's study settings, or None when the stage runs once.

        Args:
            stage: ``supcon`` or ``classifier``.

        Returns:
            The stage's ``tuning`` settings, if any.
        """
        return getattr(self.tuning, stage) if self.tuning is not None else None

    @classmethod
    def from_mapping(cls, values: Mapping) -> "TwoStageConfiguration":
        """Parse a complete unified configuration.

        Args:
            values: Root mapping containing output_directory, data, supcon, classifier.

        Returns:
            Independent configuration; its stages are prepared by ``TwoStagePlan``.

        Raises:
            ValueError: Required settings are missing, unknown, or owned by the root.
        """
        return parse_settings(cls, values)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TwoStageConfiguration":
        """Load a unified YAML document with the study tags.

        Args:
            path: Configuration filename, with paths relative to the working directory.

        Returns:
            The parsed pipeline settings.
        """
        return cls.from_mapping(config_loading.load_yaml(path))

    def to_dict(self) -> dict:
        """Return an independent YAML-compatible document, retaining search tags.

        Returns:
            Unified settings; the classifier encoder is supplied at run time.
        """
        values = {
            "output_directory": self.output_directory,
            "data": self.data,
            "supcon": self.supcon,
            "classifier": self.classifier,
            "logging": asdict(self.logging),
        }
        if self.mlflow is not None:
            values["mlflow"] = asdict(self.mlflow)
        if self.tuning is not None:
            values["tuning"] = settings_dict(self.tuning)
        return _plain_values(values)
