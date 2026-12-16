"""Contracts of the stage experiment base class, tested through a minimal stub stage.

The stub trains the shared tiny classifier task and exports a placeholder file, so
every behavior here belongs to ``StageExperiment`` itself and not to a concrete stage.
"""

import hashlib
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import yaml
from classifier_task_test_support import (
    LABEL_NAMES,
    TRAINER,
    classifier_document,
    classifier_task,
    encoder_spec,
    loaders,
)
from hypothesis import given
from hypothesis import strategies as st
from mlflow.exceptions import MlflowException

from smartrodent.training.lightning.configuration import ClassifierConfiguration
from smartrodent.training.lightning.encoders import CheckpointEncoder
from smartrodent.training.lightning.stage_experiment import StageExperiment
from smartrodent.training.types import TrialConfigurationError

ONNX = {"dynamic": True, "simplify": False}

pytestmark = pytest.mark.usefixtures("bounded_cpu_threads")


class StubExperiment(StageExperiment):
    """A stage whose task, data and export are the smallest that can run."""

    card_task = "stub task"
    configuration_class = ClassifierConfiguration

    def __init__(
        self,
        configuration,
        *,
        construction_error: Exception | None = None,
        fail_export: bool = False,
    ):
        if construction_error is not None:
            raise construction_error
        super().__init__(configuration)
        self.task = classifier_task()
        self.train_loader, self.validation_loader = loaders()
        if configuration.validation_dataset is None:
            self.validation_loader = None
        self.label_names = LABEL_NAMES
        self.fail_export = fail_export

    def _export(self, checkpoint: Path) -> Path:
        if self.fail_export:
            raise ValueError("export failure")
        model = checkpoint.with_suffix(".onnx")
        model.write_bytes(b"onnx")
        return model

    def _base_model(self) -> str:
        return "stub encoder"


def _stage(**class_attributes):
    """Create a fresh stub stage class with the given class-level settings."""
    return type("Stage", (StubExperiment,), class_attributes)


def _recording_stage(**class_attributes):
    """Create a stage class that records the versions its promotion hook receives."""
    promotions = []

    def promote(cls, configuration, result):
        promotions.append(result.registered_model_version)

    return _stage(promote=classmethod(promote), **class_attributes), promotions


def _configuration(tmp_path, **overrides):
    """Build a validated stage configuration over the tiny data."""
    return ClassifierConfiguration.from_mapping(
        classifier_document(tmp_path, **overrides)
    )


def _champion(store):
    """Return the version the champion alias points to, or None when it is unset."""
    try:
        version = store.client.get_model_version_by_alias(
            store.registry_name, store.configuration["champion_alias"]
        )
    except MlflowException:
        return None
    return str(version.version)


def _versions(store) -> list:
    """Return every registered version of the store's model."""
    return store.client.search_model_versions(f"name='{store.registry_name}'")


def _card(configuration) -> dict:
    """Load the written YAML model card."""
    return yaml.safe_load(configuration.artifacts.card_yaml.read_text(encoding="utf-8"))


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


# ------------------------------------------------------- construction and class


def test_configure_builds_the_configuration_class_in_the_given_directory(tmp_path):
    document = classifier_document(tmp_path)
    document.pop("output_directory")

    configuration = StubExperiment.configure(document, tmp_path / "trial-3")

    assert isinstance(configuration, ClassifierConfiguration)
    assert configuration.output_directory == tmp_path / "trial-3"


def test_configure_replaces_an_output_directory_of_the_document(tmp_path):
    document = classifier_document(
        tmp_path, output_directory=str(tmp_path / "document")
    )

    configuration = StubExperiment.configure(document, tmp_path / "trial-3")

    assert configuration.output_directory == tmp_path / "trial-3"


def test_protected_settings_are_those_of_the_configuration_class():
    assert StubExperiment.protected() == ClassifierConfiguration.protected


def test_a_malformed_model_card_template_fails_before_anything_is_written(tmp_path):
    template = tmp_path / "template.yaml"
    template.write_text(yaml.safe_dump({"model": {}, "validation": {}}))
    configuration = _configuration(tmp_path, model_card_template=str(template))

    with pytest.raises(ValueError, match="provenance"):
        StubExperiment(configuration)

    assert not configuration.output_directory.exists()


def test_there_is_no_exporter_when_export_is_not_configured(tmp_path):
    assert StubExperiment(_configuration(tmp_path)).exporter is None


# ------------------------------------------------------------------------ train


@pytest.mark.parametrize("error", [ValueError("bad value"), TypeError("bad type")])
def test_train_reports_a_sample_the_stage_cannot_be_built_from_as_a_bad_trial(
    tmp_path, error
):
    with pytest.raises(
        TrialConfigurationError, match="Sampled configuration"
    ) as raised:
        StubExperiment.train(_configuration(tmp_path), None, construction_error=error)

    assert raised.value.__cause__ is error
    assert str(error) in str(raised.value)


def test_train_reports_an_unknown_constructor_argument_as_a_bad_trial(tmp_path):
    with pytest.raises(TrialConfigurationError):
        StubExperiment.train(_configuration(tmp_path), None, nonsense=1)


def test_train_does_not_hide_other_construction_failures(tmp_path):
    with pytest.raises(RuntimeError, match="broken environment"):
        StubExperiment.train(
            _configuration(tmp_path),
            None,
            construction_error=RuntimeError("broken environment"),
        )


def test_train_lets_a_failing_export_propagate_as_itself(tmp_path):
    """A study must not mistake an export failure for a bad sample."""
    configuration = _configuration(tmp_path, onnx_export=ONNX)

    with pytest.raises(ValueError, match="export failure") as raised:
        StubExperiment.train(configuration, None, fail_export=True)

    assert type(raised.value) is ValueError


def test_train_passes_the_epoch_callback_to_every_scored_epoch(tmp_path):
    configuration = _configuration(tmp_path, trainer={**TRAINER, "max_epochs": 2})
    calls = []

    StubExperiment.train(
        configuration, lambda epoch, value: calls.append((epoch, value))
    )

    # Epochs are reported 1-based, like ``best_epoch`` in the result.
    assert [epoch for epoch, _ in calls] == [1, 2]
    assert all(isinstance(value, float) for _, value in calls)


def test_train_leaves_promotion_to_the_owning_study(tmp_path, mlflow_store):
    stage, promotions = _recording_stage()
    configuration = _configuration(tmp_path, mlflow=mlflow_store.configuration)

    result = stage.train(configuration, None)

    assert result.registered_model_version is not None
    assert promotions == []


# --------------------------------------------------------------- identity_extra


def _checkpoint_configuration(path: Path):
    """Stand in for a configuration whose encoder is restored from `path`."""
    return SimpleNamespace(encoder=CheckpointEncoder(checkpoint=str(path)))


def test_identity_is_empty_without_checkpoint_encoders():
    configurations = [SimpleNamespace(encoder=encoder_spec())]

    assert StubExperiment.identity_extra(configurations) == {}


def test_identity_is_the_content_digest_of_the_checkpoint(tmp_path):
    checkpoint = tmp_path / "encoder.ckpt"
    checkpoint.write_bytes(b"weights")

    identity = StubExperiment.identity_extra([_checkpoint_configuration(checkpoint)])

    assert identity == {"encoder checkpoints": [_digest(b"weights")]}


def test_only_checkpoint_encoders_contribute_to_the_identity(tmp_path):
    checkpoint = tmp_path / "encoder.ckpt"
    checkpoint.write_bytes(b"weights")
    configurations = [
        SimpleNamespace(encoder=encoder_spec()),
        _checkpoint_configuration(checkpoint),
    ]

    assert StubExperiment.identity_extra(configurations) == {
        "encoder checkpoints": [_digest(b"weights")]
    }


@given(
    contents=st.lists(st.binary(min_size=1, max_size=16), min_size=1, max_size=4),
    seed=st.integers(),
)
def test_identity_ignores_the_order_repetition_and_location_of_candidates(
    contents, seed
):
    with TemporaryDirectory() as directory:
        paths = []
        for index, content in enumerate(contents):
            path = Path(directory) / f"encoder_{index}.ckpt"
            path.write_bytes(content)
            paths.append(path)
        candidates = paths + paths[:1]
        random.Random(seed).shuffle(candidates)

        identity = StubExperiment.identity_extra(
            [_checkpoint_configuration(path) for path in candidates]
        )

    assert identity == {"encoder checkpoints": sorted(set(map(_digest, contents)))}


# ------------------------------------------------------------ untracked run


def test_an_untracked_run_writes_its_configuration_and_a_card_named_after_the_directory(
    tmp_path,
):
    configuration = _configuration(tmp_path, output_directory=str(tmp_path / "my-run"))

    result = StubExperiment(configuration).run_with_result()

    written = yaml.safe_load(configuration.artifacts.config.read_text(encoding="utf-8"))
    assert written == yaml.safe_load(yaml.safe_dump(configuration.to_dict()))
    card = _card(configuration)
    assert card["model"]["name"] == "my-run"
    assert card["model"]["base_model"] == "stub encoder"
    assert card["model"]["task"] == "stub task"
    assert card["model"]["registry_version"] is None
    assert card["validation"]["status"] == "evaluated"
    assert card["provenance"]["checkpoint_sha256"] == _digest(
        result.best_checkpoint.read_bytes()
    )
    assert card["provenance"]["run_id"] is None


def test_an_untracked_run_registers_nothing(tmp_path):
    result = StubExperiment(_configuration(tmp_path)).run_with_result()

    assert result.registered_model_version is None
    assert result.mlflow_run_id is None


def test_run_returns_the_last_checkpoint(tmp_path):
    configuration = _configuration(tmp_path)

    path = StubExperiment(configuration).run()

    assert path == configuration.artifacts.last_checkpoint


def test_the_export_is_part_of_the_result_when_an_exporter_is_configured(tmp_path):
    configuration = _configuration(tmp_path, onnx_export=ONNX)

    result = StubExperiment(configuration).run_with_result()

    assert result.onnx_model == configuration.artifacts.onnx_model
    assert result.onnx_model.read_bytes() == b"onnx"


def test_without_an_exporter_the_result_has_no_export(tmp_path):
    result = StubExperiment(_configuration(tmp_path)).run_with_result()

    assert result.onnx_model is None


def test_an_epoch_callback_failure_stops_training_unchanged(tmp_path):
    configuration = _configuration(tmp_path, trainer={**TRAINER, "max_epochs": 3})
    calls = []

    def stop(epoch, value):
        calls.append(epoch)
        raise RuntimeError("pruned")

    with pytest.raises(RuntimeError, match="pruned"):
        StubExperiment(configuration).run_with_result(epoch_callback=stop)

    assert calls == [1]


# -------------------------------------------------------------- tracked run


def test_a_tracked_run_logs_its_identity_and_best_validation_score(
    tmp_path, tracking_store
):
    configuration = _configuration(tmp_path, mlflow=tracking_store.configuration)

    result = StubExperiment(configuration).run_with_result()

    run = tracking_store.client.get_run(result.mlflow_run_id)
    identity = {
        "tracked_metric": configuration.objective.metric,
        "tracked_mode": configuration.objective.mode,
        "seed": str(configuration.seed),
    }
    assert identity.items() <= run.data.params.items()
    assert run.data.metrics[
        f"best_validation_{result.tracked_metric}"
    ] == pytest.approx(result.best_value)
    assert run.data.metrics["best_epoch"] == result.best_epoch
    assert run.data.tags["git_commit"]
    assert run.data.tags["dataset_revision"] == "dvc-fixture-123"
    provenance = _card(configuration)["provenance"]
    assert provenance["run_id"] == result.mlflow_run_id
    assert run.info.run_name == configuration.output_directory.name


def test_a_run_without_validation_logs_the_best_training_score(
    tmp_path, tracking_store
):
    configuration = _configuration(
        tmp_path, mlflow=tracking_store.configuration, validation_dataset=None
    )

    result = StubExperiment(configuration).run_with_result()

    metrics = tracking_store.client.get_run(result.mlflow_run_id).data.metrics
    assert f"best_training_{result.tracked_metric}" in metrics
    assert _card(configuration)["validation"]["status"] == "not_validated"
    assert not [name for name in metrics if name.startswith("best_validation_")]


def test_a_tracked_run_publishes_its_best_artifacts(tmp_path, tracking_store):
    configuration = _configuration(
        tmp_path, mlflow=tracking_store.configuration, onnx_export=ONNX
    )

    result = StubExperiment(configuration).run_with_result()

    logged = {
        artifact.path
        for artifact in tracking_store.client.list_artifacts(
            result.mlflow_run_id, "best_model"
        )
    }
    assert logged == {
        f"best_model/{path.name}" for path in configuration.artifacts.published
    }


def test_a_tracked_run_without_a_registered_name_has_no_version(
    tmp_path, tracking_store
):
    configuration = _configuration(tmp_path, mlflow=tracking_store.configuration)

    result = StubExperiment(configuration).run_with_result()

    assert result.registered_model_version is None
    assert _card(configuration)["model"]["registry_version"] is None


# ------------------------------------------------------------- publication


def test_a_registered_run_returns_its_version_and_describes_it_with_the_card(
    tmp_path, mlflow_store
):
    configuration = _configuration(tmp_path, mlflow=mlflow_store.configuration)

    result = StubExperiment(configuration).run_with_result()

    (version,) = _versions(mlflow_store)
    assert result.registered_model_version == str(version.version)
    assert _card(configuration)["model"]["registry_version"] == str(version.version)
    assert _card(configuration)["model"]["name"] == mlflow_store.registry_name
    assert version.description == configuration.artifacts.card_markdown.read_text(
        encoding="utf-8"
    )


def test_stage_specific_tags_are_added_to_the_source_tags_of_the_version(
    tmp_path, mlflow_store
):
    configuration = _configuration(tmp_path, mlflow=mlflow_store.configuration)

    stage = _stage(_publication_tags=lambda self, result: {"stage_tag": "value"})

    stage(configuration).run_with_result()

    (version,) = _versions(mlflow_store)
    assert version.tags["stage_tag"] == "value"
    assert version.tags["git_commit"]


@pytest.mark.parametrize("promotes", [True, False])
def test_publication_moves_the_alias_only_for_stages_that_promote_on_publication(
    tmp_path, mlflow_store, promotes
):
    stage = _stage(promotes_on_publication=promotes)
    configuration = _configuration(tmp_path, mlflow=mlflow_store.configuration)

    result = stage(configuration).run_with_result()

    expected = result.registered_model_version if promotes else None
    assert _champion(mlflow_store) == expected


@pytest.mark.parametrize("defer", [False, True])
def test_the_stage_promotes_a_registered_version_unless_the_study_defers(
    tmp_path, mlflow_store, defer
):
    stage, promotions = _recording_stage()
    configuration = _configuration(tmp_path, mlflow=mlflow_store.configuration)

    result = stage(configuration).run_with_result(defer_promotion=defer)

    assert promotions == ([] if defer else [result.registered_model_version])


def test_nothing_is_promoted_when_nothing_was_registered(tmp_path, tracking_store):
    stage, promotions = _recording_stage()
    configuration = _configuration(tmp_path, mlflow=tracking_store.configuration)

    stage(configuration).run_with_result()

    assert promotions == []


def test_a_failing_export_leaves_nothing_published(tmp_path, mlflow_store):
    configuration = _configuration(
        tmp_path, mlflow=mlflow_store.configuration, onnx_export=ONNX
    )

    with pytest.raises(ValueError, match="export failure"):
        StubExperiment(configuration, fail_export=True).run_with_result()

    assert _versions(mlflow_store) == []
    runs = mlflow_store.client.search_runs(
        [
            experiment.experiment_id
            for experiment in mlflow_store.client.search_experiments()
        ]
    )
    for run in runs:
        assert mlflow_store.client.list_artifacts(run.info.run_id, "best_model") == []
