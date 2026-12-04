"""Export an Ultralytics checkpoint as a bundle for sentinel-rat-ml-pipeline (schema 1)."""

import hashlib
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

import onnx
import torch
import yaml
from torchvision.transforms import v2
from ultralytics import YOLO

from smartrodent.model_card import load_training_template, render_model_card
from smartrodent.onnx_bundle import (
    OnnxBundleError,
    describe_graph,
    describe_transforms,
    order_classes,
    read_metadata,
    read_names,
    require_free_directory,
)


class UltralyticsBundleExporter:
    """Write a bundle directory for one Ultralytics classifier or detector checkpoint.

    Args:
        checkpoint: Trained ``best.pt``; its folder is only read.
        model_card_template: Model-card template with the narrative filled in.
        output_directory: New or empty directory receiving the bundle.
        info: The model's ``name``, ``version`` and ``description``.
        taxonomy: Label to ``Taxon`` fields for every class; classifiers only.
        confidence: Minimum score a detector's embedded NMS keeps; detectors only.
    """

    PIPELINE_TAGS: ClassVar = {
        "classifier": "image-classification",
        "detector": "object-detection",
    }

    def __init__(
        self,
        *,
        checkpoint: Path,
        model_card_template: Path,
        output_directory: Path,
        info: Mapping[str, str],
        taxonomy: Mapping[str, Mapping] | None = None,
        confidence: float | None = None,
    ):
        """Keep the settings; nothing is read until ``export``."""
        self.checkpoint = Path(checkpoint)
        self.model_card_template = Path(model_card_template)
        self.output_directory = Path(output_directory)
        self.info = dict(info)
        self.taxonomy = taxonomy
        self.confidence = confidence

    def export(self) -> Path:
        """Export the checkpoint to ONNX and write the bundle.

        Returns:
            The bundle directory.

        Raises:
            OnnxBundleError: The output directory is not empty, a detector has no
                confidence, or the task is neither classify nor detect.
        """
        require_free_directory(self.output_directory)
        with tempfile.TemporaryDirectory() as scratch:
            # Ultralytics writes the ONNX file beside the checkpoint, so it gets a
            # copy: nothing in the run folder is written or overwritten.
            network = YOLO(shutil.copy(self.checkpoint, scratch))
            options = {"format": "onnx", "imgsz": network.ckpt["train_args"]["imgsz"]}
            if network.task == "detect":
                options |= self._nms_options()
            model = onnx.load(network.export(**options))
        # Only a detector's export has a confidence; a classifier has none.
        confidence = options.get("conf")
        # Ultralytics' description names the local training data.
        metadata = read_metadata(model) | {"description": self.info["description"]}
        if confidence is not None:
            # Ultralytics does not record the threshold it builds into the graph.
            metadata["conf"] = str(confidence)
        onnx.helper.set_model_props(model, metadata)
        names = read_names(model)
        manifest = self._manifest(
            model, network.task, names, yaml.safe_load(metadata["imgsz"])
        )
        card = self._card(network.ckpt, manifest["role"], names, confidence)

        self.output_directory.mkdir(parents=True, exist_ok=True)
        onnx.save(model, str(self.output_directory / "model.onnx"))
        (self.output_directory / "README.md").write_text(card, encoding="utf-8")
        (self.output_directory / "config.yaml").write_text(
            yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return self.output_directory

    def _nms_options(self) -> dict:
        """Embed the NMS head and its suppression, which return [batch, 300, 6] rows."""
        if self.confidence is None:
            raise OnnxBundleError(
                "A detector needs a confidence: the minimum score its embedded NMS keeps"
            )
        return {"nms": True, "conf": self.confidence}

    def _manifest(
        self,
        model: onnx.ModelProto,
        task: str,
        names: Mapping[int, str],
        image_size: list[int],
    ) -> dict:
        """Build the manifest; the role follows the model's task."""
        height, width = image_size
        if task == "classify":
            role = "classifier"
            classes = order_classes(names, self.taxonomy)
            output = {}
            steps = [v2.Resize([height]), v2.CenterCrop([height])]
        elif task == "detect":
            role = "detector"
            classes = [names[index] for index in sorted(names)]
            output = {"box_coordinates": "input_pixels"}
            steps = [v2.Resize([height, width])]
        else:
            raise OnnxBundleError(
                f"Task {task!r} is not supported; expected classify or detect"
            )
        steps += [v2.PILToTensor(), v2.ToDtype(torch.float32, scale=True)]
        graph = describe_graph(model)
        graph["output"] |= output
        return {
            "schema_version": 1,
            "role": role,
            "info": self.info,
            "model_file": "model.onnx",
            **graph,
            "classes": classes,
            "preprocessing": describe_transforms(steps),
        }

    def _card(
        self,
        training: Mapping,
        role: str,
        names: Mapping[int, str],
        confidence: float | None,
    ) -> str:
        """Fill the template from the checkpoint and add the Hugging Face front matter."""
        card = load_training_template(self.model_card_template)
        task = self.PIPELINE_TAGS[role]
        metrics = training.get("train_metrics") or {}
        card["model"].update(
            name=self.info["name"],
            version=self.info["version"],
            # Only the file name: the stored value is a local path.
            base_model=Path(training["train_args"]["model"]).name,
            task=task,
        )
        if confidence is not None:
            card["model"]["confidence_threshold"] = confidence
        card["classes"] = dict(names)
        card["validation"].update(
            status="evaluated" if metrics else "not_validated", metrics=metrics
        )
        card["provenance"].update(
            checkpoint=self.checkpoint.name,
            checkpoint_sha256=hashlib.sha256(self.checkpoint.read_bytes()).hexdigest(),
        )
        front_matter = yaml.safe_dump(
            {"library_name": "onnx", "pipeline_tag": task, "license": card["license"]},
            sort_keys=False,
        )
        return f"---\n{front_matter}---\n\n{render_model_card(card)}"
