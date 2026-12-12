"""Bundle for sentinel-rat-ml-pipeline (schema 1): the MLflow-registered classifier export."""

import shutil
from collections.abc import Mapping
from pathlib import Path

import onnx
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from smartrodent.bundle.base import (
    BundleExporter,
    OnnxBundleError,
    describe_graph,
    describe_transforms,
    order_classes,
    read_names,
)
from smartrodent.core.output_paths import BEST_MODEL_ARTIFACT_DIRECTORY, RunArtifacts
from smartrodent.core.transforms import ImageTransforms, TransformSettings


class OnnxBundleExporter(BundleExporter):
    """Write a bundle directory for one registered classifier version.

    Args:
        tracking_uri: MLflow tracking and registry URI.
        registered_model_name: Registry name; becomes ``info.name``.
        output_directory: New or empty directory receiving the bundle.
        taxonomy: Label to ``Taxon`` fields for every class.
        alias: Registry alias to resolve when no version is given.
        version: Explicit registry version, overriding the alias.
    """

    def __init__(
        self,
        *,
        tracking_uri: str,
        registered_model_name: str,
        output_directory: Path,
        taxonomy: Mapping[str, Mapping],
        alias: str = "champion",
        version: str | int | None = None,
    ):
        """Keep the settings; nothing is contacted until ``export``."""
        super().__init__(output_directory=output_directory)
        self.tracking_uri = tracking_uri
        self.name = registered_model_name
        self.taxonomy = taxonomy
        self.alias = alias
        self.version = str(version) if version is not None else None

    def _collect(self, scratch: Path) -> dict:
        """Resolve the registry version and download its best_model/ files."""
        client = MlflowClient(
            tracking_uri=self.tracking_uri, registry_uri=self.tracking_uri
        )
        version = self._resolve(client)
        run_id = self._run_id(version)
        return {
            "files": self._download(client, run_id, scratch),
            "version": str(version.version),
        }

    def _manifest(self, collected: Mapping) -> dict:
        """Build the full manifest; every graph and taxonomy check happens here."""
        files = collected["files"]
        model = onnx.load(str(files["onnx"]), load_external_data=False)
        return {
            "schema_version": 1,
            "role": "classifier",
            "info": {"name": self.name, "version": collected["version"]},
            "model_file": "model.onnx",
            **describe_graph(model),
            "classes": order_classes(read_names(model), self.taxonomy),
            "preprocessing": self._preprocessing(files["config"]),
        }

    def _write(self, collected: Mapping, manifest: Mapping) -> None:
        """Create the bundle directory from the downloaded files and the manifest."""
        files = collected["files"]
        shutil.copy(files["onnx"], self.output_directory / "model.onnx")
        shutil.copy(files["card"], self.output_directory / "README.md")
        (self.output_directory / "config.yaml").write_text(
            yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
        )

    def _resolve(self, client: MlflowClient):
        """Return the explicit version, or the one behind the alias."""
        try:
            if self.version is not None:
                return client.get_model_version(self.name, self.version)
            return client.get_model_version_by_alias(self.name, self.alias)
        except MlflowException as error:
            target = (
                f"version {self.version}"
                if self.version is not None
                else f"alias {self.alias!r}"
            )
            raise OnnxBundleError(
                f"Registered model {self.name!r} {target} not found: {error}"
            ) from error

    @staticmethod
    def _run_id(version) -> str:
        """Return the run that logged the registered version."""
        if not version.run_id:
            raise OnnxBundleError(f"Version {version.version} has no source run")
        return version.run_id

    @staticmethod
    def _download(client: MlflowClient, run_id: str, scratch: Path) -> dict[str, Path]:
        """Fetch the ONNX file, model card and run config of the run's best model."""
        listed = {
            Path(artifact.path).name
            for artifact in client.list_artifacts(run_id, BEST_MODEL_ARTIFACT_DIRECTORY)
        }
        # Names RunArtifacts assigns (S6): the published names are read from the
        # single place that also names them when the run is logged.
        names = RunArtifacts(Path("."), onnx=True)
        required = {
            "onnx": names.onnx_model.name,
            "card": names.card_markdown.name,
            "config": names.config.name,
        }
        files = {}
        for key, filename in required.items():
            if filename not in listed:
                reason = "ONNX export was disabled" if key == "onnx" else "missing"
                raise OnnxBundleError(
                    f"Run {run_id} has no {BEST_MODEL_ARTIFACT_DIRECTORY}/{filename} "
                    f"({reason}); the ONNX file, model card and config.yaml are required"
                )
            files[key] = Path(
                client.download_artifacts(
                    run_id,
                    f"{BEST_MODEL_ARTIFACT_DIRECTORY}/{filename}",
                    str(scratch),
                )
            )
        return files

    @staticmethod
    def _preprocessing(config_path: Path) -> list[dict]:
        """Describe the run's eval transform as ordered torchvision v2 steps."""
        transforms = yaml.safe_load(config_path.read_text(encoding="utf-8"))[
            "transforms"
        ]
        settings = TransformSettings(
            image_size=transforms["image_size"], resize=transforms.get("resize", {})
        )
        return describe_transforms(ImageTransforms(settings).validation().transforms)
