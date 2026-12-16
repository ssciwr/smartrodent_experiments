"""Register a trained run's artifacts and promote the champion alias.

No model is pickled (D13): a version's source is the run's own ``best_model/``
artifact folder (checkpoint, ONNX, config, cards), already written there by
``Tracking.log_best_artifacts``. Loading a version means loading its checkpoint
into the task class named by the stage; that needs only the current code, not
the module path the model was trained under.
"""

import json
from collections.abc import Callable, Mapping, Sequence

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from smartrodent.core.config.settings import FiniteNumber, parse_settings
from smartrodent.core.output_paths import BEST_MODEL_ARTIFACT_DIRECTORY
from smartrodent.training.mlops.configuration import MlflowConfiguration
from smartrodent.training.types import TrainingResult


class ModelRegistry:
    """Register a run's artifacts and, for classifiers, compare against the champion.

    Args:
        configuration: Registry identity, alias, and optional dataset revision.
        metric_definition: Exact scoring function and configured options; only
            needed to compare and promote a classifier champion.
        class_names: Evaluated species population, canonically ordered by label;
            only needed to compare and promote a classifier champion.
        client: Optional existing client, preserving standalone publication callers.
    """

    def __init__(
        self,
        configuration: MlflowConfiguration,
        metric_definition: Mapping | None = None,
        class_names: Sequence[str] | None = None,
        client: MlflowClient | None = None,
    ):
        """Keep registration separate from the training run that produced it."""
        self.configuration = configuration
        # Stable JSON preserves function/options across processes and invocations;
        # a shared display name must not make different scoring functions comparable.
        self.metric_definition = (
            json.dumps(dict(metric_definition), sort_keys=True, separators=(",", ":"))
            if metric_definition is not None
            else None
        )
        self.class_names = (
            json.dumps(sorted(class_names), separators=(",", ":"))
            if class_names is not None
            else None
        )
        self.client = (
            client
            if client is not None
            else MlflowClient(tracking_uri=configuration.tracking_uri)
        )

    def register(
        self,
        run_id: str,
        *,
        registered_model_name: str,
        best_epoch: int,
        validated: bool,
        tags: Mapping,
        describe: Callable[[str], str],
        promote: bool = True,
    ) -> str:
        """Register the run's ``best_model/`` folder as a new version.

        Args:
            run_id: Owning MLflow run; its ``best_model/`` artifacts must already
                be logged (``Tracking.log_best_artifacts``).
            registered_model_name: Registry name a version is created under; the
                caller already knows this is configured before deciding to
                publish at all, so it is required here rather than re-checked.
            best_epoch: Epoch represented by the registered checkpoint.
            validated: Whether validation was performed; only then promote the alias.
            tags: Source revisions and selected-encoder provenance.
            describe: Called with the created version to render its model card
                (the version number is only known once this method creates it,
                so the card embedding it cannot be rendered any earlier); the
                returned Markdown becomes the version's description.
            promote: Assign the alias immediately for validated models. Classifier
                studies disable this until every trial has published successfully.

        Returns:
            The created registry version.
        """
        self._ensure_registered_model(registered_model_name)
        version = str(
            self.client.create_model_version(
                name=registered_model_name,
                source=f"runs:/{run_id}/{BEST_MODEL_ARTIFACT_DIRECTORY}",
                run_id=run_id,
            ).version
        )
        version_tags = {
            **tags,
            "validation_status": "passed" if validated else "not_validated",
            "best_epoch": best_epoch,
        }
        for key, value in version_tags.items():
            if value is not None:
                self.client.set_model_version_tag(
                    registered_model_name, version, key, str(value)
                )
        self.client.update_model_version(
            name=registered_model_name,
            version=version,
            description=describe(version),
        )
        if validated and promote:
            self.client.set_registered_model_alias(
                registered_model_name, self.configuration.champion_alias, version
            )
        return version

    def _ensure_registered_model(self, name: str) -> None:
        """Create the registered model if it does not exist yet."""
        try:
            self.client.create_registered_model(name)
        except MlflowException as error:
            if error.error_code != "RESOURCE_ALREADY_EXISTS":
                raise

    def comparison_tags(self, result: TrainingResult) -> dict:
        """Describe the original score and validation identity in portable registry tags.

        Args:
            result: Completed classifier's best-epoch result.

        Returns:
            Comparison metadata, excluding absent validation paths and revisions.
        """
        tags = {
            "tracked_metric": result.tracked_metric,
            "tracked_mode": result.tracked_mode,
            "tracked_metric_definition": self.metric_definition,
            "class_names": self.class_names,
            "best_value": result.best_value,
        }
        if result.validation_dataset is not None:
            tags["validation_dataset"] = str(result.validation_dataset.resolve())
        if self.configuration.dataset_revision is not None:
            tags["dataset_revision"] = self.configuration.dataset_revision
        return tags

    def promote(self, result: TrainingResult) -> str | None:
        """Compare and optionally move the champion alias after successful publication.

        Args:
            result: Validated winner with its already-registered version.

        Returns:
            The retained or newly promoted version; None for training-only runs.

        Raises:
            ValueError: The incumbent is not safely comparable, or no registered
                version identifies the candidate. Choose another alias/model or
                explicitly resolve historical metadata rather than overwriting it.
            MlflowException: Registry errors other than an absent model/alias.
        """
        if result.validation_dataset is None:
            return None
        config = self.configuration
        if (
            config.registered_model_name is None
            or result.registered_model_version is None
        ):
            raise ValueError(
                "Champion promotion requires a registered classifier version"
            )
        try:
            incumbent = self.client.get_model_version_by_alias(
                config.registered_model_name, config.champion_alias
            )
        except MlflowException as error:
            # MLflow's SQLite registry reports an absent alias as an invalid
            # parameter rather than RESOURCE_DOES_NOT_EXIST. Match that exact
            # response; other parameter/backend errors must still propagate.
            missing_alias = (
                error.error_code == "INVALID_PARAMETER_VALUE"
                and error.message
                == f"Registered model alias {config.champion_alias} not found."
            )
            if error.error_code != "RESOURCE_DOES_NOT_EXIST" and not missing_alias:
                raise
            incumbent = None
        if incumbent is not None:
            score = self._incumbent_score(incumbent.tags, result)
            improved = (
                result.best_value < score
                if result.tracked_mode == "min"
                else result.best_value > score
            )
            if not improved:
                return str(incumbent.version)
        self.client.set_registered_model_alias(
            config.registered_model_name,
            config.champion_alias,
            result.registered_model_version,
        )
        return result.registered_model_version

    def _incumbent_score(self, tags: dict, candidate: TrainingResult) -> float:
        """Fail closed for legacy, unvalidated, or incompatible historical metadata."""
        expected = self.comparison_tags(candidate)
        # Compare the published identity fields, not the score being ranked.
        # An unspecified revision must still reject a specified historical one.
        del expected["best_value"]
        expected["validation_status"] = "passed"
        expected["dataset_revision"] = self.configuration.dataset_revision
        if any(tags.get(name) != value for name, value in expected.items()):
            raise ValueError(
                "Existing champion validation metadata is incompatible or missing; an explicit decision is required"
            )
        try:
            return parse_settings(FiniteNumber, float(tags["best_value"]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "Existing champion needs finite score metadata; an explicit decision is required"
            ) from error
