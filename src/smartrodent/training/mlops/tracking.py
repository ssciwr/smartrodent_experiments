"""Open and populate MLflow runs around a stage's training."""

import os
import subprocess

import mlflow

from smartrodent.core.output_paths import BEST_MODEL_ARTIFACT_DIRECTORY, RunArtifacts
from smartrodent.training.mlops.configuration import MlflowConfiguration


def git_commit() -> str:
    """Return the exact Git commit associated with a tracked run."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    commit = result.stdout.strip()
    if not commit:
        raise RuntimeError("Git returned an empty commit revision")
    return commit


def best_effort_git_commit() -> str | None:
    """Return the Git commit, or None outside a checkout.

    Unlike ``git_commit()``, this never requires a Git checkout: an untracked
    run records whatever source identity is available instead of failing
    training over an optional provenance detail.

    Returns:
        The commit, or None when Git or a checkout is unavailable.
    """
    try:
        return git_commit()
    except (subprocess.CalledProcessError, FileNotFoundError, RuntimeError):
        return None


class Tracking:
    """Open, populate and close one stage's MLflow run.

    Args:
        configuration: Tracking and registry settings for this stage.
    """

    def __init__(self, configuration: MlflowConfiguration):
        """Keep tracking mechanics separate from the settings themselves."""
        self.configuration = configuration

    def configure(self) -> None:
        """Select the configured tracking backend and experiment."""
        mlflow.set_tracking_uri(self.configuration.tracking_uri)
        mlflow.set_experiment(self.configuration.experiment_name)

    def start_run(self, run_name: str, *, parent_run_id: str | None = None):
        """Start an owned root run or an explicitly authorized pipeline child.

        Args:
            run_name: Display name for the new run.
            parent_run_id: Active pipeline parent, or None for standalone execution.

        Returns:
            MLflow's active-run context, which closes only this newly owned run.

        Raises:
            ValueError: Implicit resumption is requested, an unrelated run is active,
                or the requested parent is absent.
        """
        if os.environ.get("MLFLOW_RUN_ID"):
            raise ValueError(
                "Implicit run resumption via MLFLOW_RUN_ID is not supported"
            )
        active = mlflow.active_run()
        if parent_run_id is None and active is not None:
            raise ValueError("An unrelated MLflow run is already active")
        if parent_run_id is not None and (
            active is None or active.info.run_id != parent_run_id
        ):
            raise ValueError("The requested MLflow parent run must be active")
        self.configure()
        return mlflow.start_run(run_name=run_name, nested=parent_run_id is not None)

    def log_best_artifacts(self, artifacts: RunArtifacts) -> None:
        """Publish the run's published artifacts (best checkpoint, cards, config, export).

        Args:
            artifacts: The stage's artifact paths; ``artifacts.published`` names
                exactly what is logged here.
        """
        for path in artifacts.published:
            mlflow.log_artifact(str(path), artifact_path=BEST_MODEL_ARTIFACT_DIRECTORY)

    def run_tags(self) -> dict[str, str]:
        """Return source revisions that make a tracked run reproducible.

        Returns:
            Git commit and, when configured, dataset revision tags.
        """
        tags = {"git_commit": git_commit()}
        if self.configuration.dataset_revision is not None:
            tags["dataset_revision"] = self.configuration.dataset_revision
        return tags
