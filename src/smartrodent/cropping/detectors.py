"""Detectors that find the boxes to keep in source images.

Bare detector names in a dataset-creation configuration (``cropping.configuration``)
resolve against this module.
"""

from abc import abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch
from PIL import Image
from pydantic import validate_call
from speciesnet import DEFAULT_MODEL, SpeciesNet
from torchvision.ops import box_convert, nms

from smartrodent.core.config.settings import Nonblank, NonnegativeNumber, Probability

type DetectorLabels = tuple[Nonblank, ...]


@runtime_checkable
class Detector(Protocol):
    """Finds the boxes to keep in source images."""

    @abstractmethod
    def detect(self, image_paths: Sequence[str | Path]) -> dict[str, list[dict]]:
        """Return the accepted detections of each image.

        Args:
            image_paths: Source images, inferred together.

        Returns:
            Full source-path strings mapped to their accepted detections. Each
            detection has a normalized top-left xywh ``bbox``, ``confidence``,
            ``label``, the model's ``detection_index`` and an in-memory PIL
            ``crop``. Images without accepted detections map to empty lists.
        """
        ...


class SpeciesNetDetector(Detector):
    """SpeciesNet's detector, filtered by confidence and label, then by NMS.

    Weights load on the first nonempty ``detect`` call, so creating the detector
    (and every dataset creator that shares it) stays cheap.

    Args:
        model: An existing SpeciesNet-compatible model (Python only).
        model_name: Identifier or local weights directory to load; None selects
            SpeciesNet's default model.
        confidence_threshold: Inclusive minimum detection confidence.
        allowed_classes: Detector labels to keep; an empty tuple keeps none.
        iou_threshold: Overlap above which a weaker box is suppressed.
        pad_width: Fraction of a box's own width to grow it by, split evenly on
            both sides around its center; 0.0 keeps the detected box as is. A
            box shifted inward to stay inside the image never shrinks below
            this requested size; growth is capped at the full image width.
        pad_height: Same as ``pad_width``, for height.

    Raises:
        ValueError: Both ``model`` and ``model_name`` are given, or a setting is
            invalid.
    """

    @validate_call
    def __init__(
        self,
        *,
        model: Any | None = None,
        model_name: Nonblank | None = None,
        confidence_threshold: Probability = 0.1,
        allowed_classes: DetectorLabels = ("animal",),
        iou_threshold: Probability = 0.45,
        pad_width: NonnegativeNumber = 0.0,
        pad_height: NonnegativeNumber = 0.0,
    ):
        """Keep inference settings; see the class docstring for their meaning."""
        if model is not None and model_name is not None:
            raise ValueError("Supply either model or model_name, not both")
        self.model = model
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.allowed_classes = allowed_classes
        self.iou_threshold = iou_threshold
        self.pad_width = pad_width
        self.pad_height = pad_height

    def detect(self, image_paths: Sequence[str | Path]) -> dict[str, list[dict]]:
        """Run SpeciesNet in one call and extract the accepted crops, writing nothing.

        Args:
            image_paths: Source images; the caller bounds how many are passed.

        Returns:
            See ``Detector.detect``. Crops are not JSON-serializable; exclude
            them when serializing.

        Raises:
            ValueError: The model does not return one prediction per image.
        """
        filepaths = [str(Path(path).resolve()) for path in image_paths]
        if not filepaths:
            return {}
        results = {}
        for prediction in self._predict(filepaths):
            source_path = str(Path(prediction["filepath"]).resolve())
            accepted = self._accepted(prediction["detections"])
            results[source_path] = self._crops(source_path, accepted)
        return results

    def _predict(self, filepaths: list[str]) -> list[dict]:
        """Run one detector-only SDK call and verify one prediction per image."""
        if self.model is None:
            self.model = SpeciesNet(
                self.model_name if self.model_name is not None else DEFAULT_MODEL,
                components="detector",
            )
        # The SDK drops boxes below its class-level threshold before returning.
        # Disable that cutoff so every box keeps its original index for filtering
        # and NMS here, and restore it even on failure for other model users.
        detector_type = type(self.model.detector)
        previous_threshold = detector_type.DETECTION_THRESHOLD
        try:
            detector_type.DETECTION_THRESHOLD = 0.0
            predictions = self.model.detect(filepaths=filepaths)["predictions"]
        finally:
            detector_type.DETECTION_THRESHOLD = previous_threshold

        predicted_paths = [
            str(Path(item["filepath"]).resolve()) for item in predictions
        ]
        if sorted(predicted_paths) != sorted(filepaths):
            raise ValueError("SpeciesNet must return one prediction per input image")
        return predictions

    def _accepted(self, detections: list[dict]) -> list[tuple[int, dict]]:
        """Filter by confidence and label, then NMS, keeping the original indices."""
        # Original indices matter: crop filenames include the detection index.
        candidates = [
            (index, detection)
            for index, detection in enumerate(detections)
            if detection["conf"] >= self.confidence_threshold
            and detection["label"] in self.allowed_classes
        ]
        if not candidates:
            return []
        boxes = box_convert(
            torch.tensor([detection["bbox"] for _, detection in candidates]),
            in_fmt="xywh",
            out_fmt="xyxy",
        )
        scores = torch.tensor([detection["conf"] for _, detection in candidates])
        # Greedy NMS: kept boxes come back in decreasing confidence order.
        kept = nms(boxes, scores, self.iou_threshold)
        return [candidates[position] for position in kept.tolist()]

    def _crops(self, source_path: str, accepted: list[tuple[int, dict]]) -> list[dict]:
        """Build metadata and independent crops for an image's accepted detections."""
        if not accepted:
            return []

        with Image.open(source_path) as source:
            image = source.convert("RGB")

        records = []
        for index, detection in accepted:
            x, y, width, height = detection["bbox"]

            # Grow the box by pad_width/pad_height times its own size, centered
            # on its own middle, then shift it back inside the image if that
            # pushed it past an edge. All four values are normalized (0-1).
            center_x, center_y = x + width / 2, y + height / 2
            width = min(width * (1.0 + self.pad_width), 1.0)
            height = min(height * (1.0 + self.pad_height), 1.0)
            x = max(0.0, min(center_x - width / 2, 1.0 - width))
            y = max(0.0, min(center_y - height / 2, 1.0 - height))
            bbox = [x, y, width, height]

            # PIL crops use pixel xyxy coordinates, not normalized xywh.
            crop = image.crop(
                (
                    x * image.width,
                    y * image.height,
                    (x + width) * image.width,
                    (y + height) * image.height,
                )
            )
            records.append(
                {
                    "bbox": bbox,
                    "confidence": detection["conf"],
                    "label": detection["label"],
                    "detection_index": index,
                    "crop": crop,
                }
            )
        return records
