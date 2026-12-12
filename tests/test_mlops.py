"""Behavioral contracts for the MLflow settings and tracking shared by both stages."""

import subprocess

from smartrodent.training.mlops.configuration import MlflowConfiguration
from smartrodent.training.mlops.tracking import (
    Tracking,
    best_effort_git_commit,
    git_commit,
)


def test_shared_mlflow_configuration_retains_optional_fields_and_tags():
    """Shared tracking configuration preserves current names, defaults, and provenance."""
    settings = {
        "tracking_uri": "sqlite:///unused-test.db",
        "experiment_name": "two-stage",
        "registered_model_name": "encoder",
        "champion_alias": "candidate",
        "dataset_revision": "data-revision-123",
    }
    config = MlflowConfiguration.from_mapping(settings)
    for name, value in settings.items():
        assert getattr(config, name) == value
    tags = Tracking(config).run_tags()
    assert tags["dataset_revision"] == "data-revision-123"
    assert tags["git_commit"]
    assert MlflowConfiguration.from_mapping(None) is None
    default = MlflowConfiguration.from_mapping(
        {"tracking_uri": "sqlite:///unused-test.db", "experiment_name": "two-stage"}
    )
    assert default.registered_model_name is None
    assert default.champion_alias == "champion"


def test_model_artifact_name_is_no_longer_a_setting():
    """D13: no model is pickled, so there is nothing to name a logged model artifact."""
    assert "model_artifact_name" not in MlflowConfiguration.__dataclass_fields__


def test_best_effort_git_commit_matches_git_commit_inside_a_checkout():
    """B8: inside a real checkout, the best-effort variant returns the same commit."""
    assert best_effort_git_commit() == git_commit()


def test_best_effort_git_commit_is_none_outside_a_checkout(tmp_path, monkeypatch):
    """B8: training without tracking must not require a Git checkout."""
    monkeypatch.chdir(tmp_path)

    assert best_effort_git_commit() is None


def test_best_effort_git_commit_is_none_without_git_installed(monkeypatch):
    """B8: a missing git binary must not be fatal for an untracked run either."""

    def _missing_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", _missing_git)

    assert best_effort_git_commit() is None
