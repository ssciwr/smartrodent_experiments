"""Settings of a stage's MLflow tracking and registry publication."""

from collections.abc import Mapping

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from smartrodent.core.config.settings import Nonblank, parse_settings


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class MlflowConfiguration:
    """Configure MLflow tracking for a standalone experiment.

    Args:
        tracking_uri: MLflow tracking server or local database URI.
        experiment_name: Experiment receiving all runs, including study trials.
        registered_model_name: Optional registry name for each run's best model.
        champion_alias: Alias assigned to the best validated registered version.
        dataset_revision: Optional immutable dataset revision recorded as a tag.
    """

    tracking_uri: Nonblank
    experiment_name: Nonblank
    registered_model_name: Nonblank | None = None
    champion_alias: Nonblank = "champion"
    dataset_revision: Nonblank | None = None

    @classmethod
    def from_mapping(cls, values: Mapping | None) -> "MlflowConfiguration | None":
        """Build optional MLflow settings from YAML-compatible values.

        Args:
            values: Optional nested ``mlflow`` configuration mapping.

        Returns:
            Validated MLflow settings, or ``None`` when tracking is disabled.

        Raises:
            ValueError: The schema rejects missing, unexpected, or invalid fields.
        """
        if values is None:
            return None
        return parse_settings(cls, values)
