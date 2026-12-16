"""Create YOLO detector and classifier datasets from split records and SpeciesNet boxes.

A ``YoloDatasetCreator`` combines three parts: the split records of an input root
(``load_split_records``), a detector that finds the animals (``SpeciesNetDetector``,
in ``cropping.detectors``), and an output layout (``DetectorLayout`` or
``ClassifierLayout``).
"""

import json
import os
import re
from abc import abstractmethod
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from typing import Protocol, runtime_checkable

import pandas as pd
import yaml
from tqdm import tqdm

from smartrodent.core.config.settings import ClassNames, Count, PathSetting
from smartrodent.cropping.detectors import Detector

# --- records -------------------------------------------------------------------------


def load_split_records(
    path_to_image_data: str | Path, class_names: Sequence[str] | None = None
) -> dict[str, pd.DataFrame]:
    """Read the per-species records of an input root, keeping their splits as given.

    Source row order, additional columns and oversampled (repeated) rows are kept.

    Args:
        path_to_image_data: Input root containing one directory per species, each
            with a ``records.csv`` that has ``image_path`` and ``dataset_split``.
        class_names: Species directories in class-index order; None selects all
            of them in sorted order. Unselected directories are not read.

    Returns:
        Species mapped to their records, in class-index order. ``dataset_split``
        uses ``val`` for validation, and ``image_path`` holds absolute paths;
        relative paths are resolved against the parent of the input root.

    Raises:
        ValueError: The input root, the class selection or a records file is
            invalid, or an image is assigned to more than one split.
        FileNotFoundError: A records file or a referenced image is missing.
    """
    root = Path(path_to_image_data).resolve()
    if not root.is_dir():
        raise ValueError(f"Input directory {root} does not exist")
    records_by_species = {
        species: _load_species_records(root, species)
        for species in _select_classes(root, class_names)
    }
    _reject_split_conflicts(records_by_species)
    return records_by_species


def _select_classes(root: Path, class_names: Sequence[str] | None) -> list[str]:
    """Discover classes or validate an explicit ordered directory selection."""
    available = {path.name for path in root.iterdir() if path.is_dir()}
    selected = sorted(available) if class_names is None else list(class_names)
    if not selected:
        raise ValueError("No class directories found")
    unknown = set(selected) - available
    if unknown:
        raise ValueError(f"Unknown class directories: {sorted(unknown)}")
    return selected


def _load_species_records(root: Path, species: str) -> pd.DataFrame:
    """Read a species frame, keeping row order, multiplicity, and extra columns."""
    records_path = root / species / "records.csv"
    if not records_path.is_file():
        raise FileNotFoundError(f"Missing species records: {records_path}")
    try:
        records = pd.read_csv(records_path)
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"{species}: records.csv has no column header") from error

    missing = {"image_path", "dataset_split"} - set(records.columns)
    if missing:
        raise ValueError(f"{species}: missing required columns {sorted(missing)}")
    records["dataset_split"] = records["dataset_split"].replace({"validation": "val"})
    if not records["dataset_split"].isin(["train", "val", "test"]).all():
        raise ValueError(
            f"{species}: dataset_split must be train, validation/val, or test"
        )
    if (
        not records["image_path"]
        .map(lambda path: isinstance(path, str) and bool(path.strip()))
        .all()
    ):
        raise ValueError(f"{species}: image_path must contain nonempty path strings")
    records["image_path"] = records["image_path"].map(
        lambda path: _resolve_image_path(path, root.parent)
    )
    return records


def _resolve_image_path(image_path: str, dataset_root: Path) -> str:
    """Resolve shared-root source paths explicitly and reject missing images."""
    path = Path(image_path)
    if not path.is_absolute():
        path = dataset_root / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"image_path does not refer to a file: {path}")
    return str(path)


def _reject_split_conflicts(records_by_species: dict[str, pd.DataFrame]) -> None:
    """Reject images assigned across splits while preserving oversampled rows."""
    assignments = pd.concat(
        [
            records[["image_path", "dataset_split"]]
            for records in records_by_species.values()
        ],
        ignore_index=True,
    )
    splits_per_image = assignments.groupby("image_path")["dataset_split"].nunique()
    conflicting = splits_per_image[splits_per_image > 1]
    if not conflicting.empty:
        raise ValueError(
            f"Images assigned to multiple splits: {conflicting.index.tolist()}"
        )


# --- layouts -------------------------------------------------------------------------


@runtime_checkable
class DatasetLayout(Protocol):
    """How a dataset's files are arranged and written."""

    @abstractmethod
    def create_directories(self, root: Path, class_names: Sequence[str]) -> None:
        """Create the split directories, including empty ones."""
        ...

    @abstractmethod
    def write(
        self,
        root: Path,
        species: str,
        class_index: int,
        row: dict,
        stem: str,
        detections: list[dict],
    ) -> list[dict]:
        """Write one source occurrence and return its outputs' relative paths."""
        ...

    @abstractmethod
    def training_paths(self) -> dict[str, str]:
        """Return the train, val and test directories that ``data.yaml`` names."""
        ...


class DetectorLayout(DatasetLayout):
    """Source images symlinked into ``images/<split>`` with YOLO box labels."""

    def create_directories(self, root: Path, class_names: Sequence[str]) -> None:
        """Create parallel images and labels directories for every split."""
        for split in ["train", "val", "test"]:
            for directory in ["images", "labels"]:
                (root / directory / split).mkdir(parents=True)

    def write(
        self,
        root: Path,
        species: str,
        class_index: int,
        row: dict,
        stem: str,
        detections: list[dict],
    ) -> list[dict]:
        """Symlink a full source image and write its normalized YOLO box labels."""
        source = Path(row["image_path"])
        split = row["dataset_split"]
        image_path = Path("images") / split / f"{stem}{source.suffix}"
        label_path = Path("labels") / split / f"{stem}.txt"
        destination = root / image_path
        # Filesystem links are relative to their own directory, unlike CSV paths.
        destination.symlink_to(os.path.relpath(source, destination.parent))
        labels = []
        for detection in detections:
            x, y, width, height = detection["bbox"]
            # SpeciesNet uses normalized top-left xywh; YOLO expects center xywh.
            labels.append([class_index, x + width / 2, y + height / 2, width, height])
        (root / label_path).write_text(
            "".join(" ".join(map(str, label)) + "\n" for label in labels)
        )
        return [{"image_path": str(image_path), "label_path": str(label_path)}]

    def training_paths(self) -> dict[str, str]:
        """Return the detector image directories used by Ultralytics."""
        return {split: f"images/{split}" for split in ["train", "val", "test"]}


class ClassifierLayout(DatasetLayout):
    """One saved crop per accepted detection, in ``<split>/<class>``."""

    def create_directories(self, root: Path, class_names: Sequence[str]) -> None:
        """Create each class directory in each split, including empty ones."""
        for split in ["train", "val", "test"]:
            for species in class_names:
                (root / split / species).mkdir(parents=True)

    def write(
        self,
        root: Path,
        species: str,
        class_index: int,
        row: dict,
        stem: str,
        detections: list[dict],
    ) -> list[dict]:
        """Save independent, lossless crops and retain their detection provenance."""
        outputs = []
        for detection in detections:
            index = detection["detection_index"]
            image_path = (
                Path(row["dataset_split"]) / species / f"{stem}_det{index:03d}.png"
            )
            # PNG avoids introducing another lossy compression pass into crops.
            # PIL carries the source JPEG's ICC profile into the crop, and
            # malformed camera/phone profiles make libpng warn on every decode
            # during training. Dropping the profile instead of converting to sRGB
            # keeps the stored pixel values unchanged, which is also what OpenCV
            # (no colour management) has always fed to the model.
            detection["crop"].save(root / image_path, icc_profile=None)
            outputs.append({"image_path": str(image_path), "detection_index": index})
        return outputs

    def training_paths(self) -> dict[str, str]:
        """Return the classifier split directories used by Ultralytics."""
        return {split: split for split in ["train", "val", "test"]}


# --- creation ------------------------------------------------------------------------


def _path_component(value: str) -> str:
    """Return a readable value that is safe to use as a directory or file name."""
    value = re.sub(r"[^A-Za-z0-9._ -]+", "_", value).strip(" ._")
    return value or "unknown"


class YoloDatasetCreator:
    """Write one YOLO dataset from an input root's split records.

    Records are read and checked when the creator is built; inference and all
    writing wait for ``create``. Existing split assignments and row multiplicity
    are preserved.

    Args:
        path_to_image_data: Input root with per-species ``records.csv`` files.
        dataset_output_path: Destination of the dataset; must not exist yet.
        layout: How the dataset's files are arranged.
        detector: Finds the boxes; may be shared by several creators.
        class_names: Species in class-index order; None selects all in sorted order.
        batch_size: Source rows per inference call, which bounds the crops in memory.

    Raises:
        ValueError: The input root, the class selection or the records are invalid.
        FileNotFoundError: Records or source images are missing.
    """

    def __init__(
        self,
        path_to_image_data: PathSetting,
        dataset_output_path: PathSetting,
        *,
        layout: DatasetLayout,
        detector: Detector,
        class_names: ClassNames | None = None,
        batch_size: Count = 32,
    ):
        self.path_to_image_data = Path(path_to_image_data).resolve()
        self.dataset_output_path = Path(dataset_output_path).resolve()
        self.records_by_species = load_split_records(
            self.path_to_image_data, class_names
        )
        self.class_names = list(self.records_by_species)
        self.layout = layout
        self.detector = detector
        self.batch_size = batch_size

    def create(self) -> Path:
        """Infer the source records and write the dataset.

        Images with no accepted detections are skipped, with the reason in
        ``metadata.json``. The metadata keeps source columns, detection details,
        and output paths relative to the dataset root, never the crops.

        Returns:
            The dataset's root directory.

        Raises:
            FileExistsError: The destination already exists.
            OSError: Source images cannot be read or outputs cannot be written.
            ValueError: The detector returns invalid predictions or the output
                directory overlaps the input.
        """
        root = self.dataset_output_path
        if root.is_relative_to(self.path_to_image_data) or (
            self.path_to_image_data.is_relative_to(root)
        ):
            raise ValueError("Dataset output must not overlap the input directory")
        root.mkdir(parents=True, exist_ok=False)
        self.layout.create_directories(root, self.class_names)
        metadata = [
            record
            for species, records in self.records_by_species.items()
            for record in self._create_species(species, records)
        ]
        data = {
            "path": str(root),
            **self.layout.training_paths(),
            "names": dict(enumerate(self.class_names)),
        }
        (root / "data.yaml").write_text(yaml.safe_dump(data))
        (root / "metadata.json").write_text(
            json.dumps({"records": metadata}, allow_nan=False, indent=2)
        )
        return root

    def _create_species(self, species: str, records: pd.DataFrame) -> list[dict]:
        """Infer bounded row batches and write each occurrence in source-row order."""
        metadata = []
        # Bound the number of live crops, not just SDK calls. Inferring the whole
        # dataset first would retain every crop in memory. Duplicate sources within
        # a batch share inference, but each oversampled row still produces an output.
        for start in tqdm(
            range(0, len(records), self.batch_size),
            desc=f"Create species records for {species}",
        ):
            frame = records.iloc[start : start + self.batch_size]
            detections_by_path = self.detector.detect(
                frame["image_path"].drop_duplicates().tolist()
            )
            # Convert missing values to JSON null without a pandas JSON round-trip,
            # which would round high-precision metadata. Keep the source frame intact.
            rows = frame.astype(object).where(frame.notna(), None).to_dict("records")
            for offset, row in enumerate(rows):
                metadata.append(
                    self._write_source_record(
                        species,
                        start + offset,
                        row,
                        detections_by_path[row["image_path"]],
                    )
                )
        return metadata

    def _write_source_record(
        self, species: str, source_row: int, row: dict, detections: list[dict]
    ) -> dict:
        """Write one input occurrence and record its outputs or explicit skip reason."""
        metadata = {
            **row,
            "species": species,
            "source_row": source_row,
            "detections": [
                {key: value for key, value in detection.items() if key != "crop"}
                for detection in detections
            ],
        }
        if not detections:
            metadata.update(
                status="skipped", skip_reason="no_accepted_detections", outputs=[]
            )
        else:
            outputs = self.layout.write(
                self.dataset_output_path,
                species,
                self.class_names.index(species),
                row,
                self._output_stem(species, row["image_path"], source_row),
                detections,
            )
            metadata.update(status="written", skip_reason=None, outputs=outputs)
        return metadata

    @staticmethod
    def _output_stem(species: str, image_path: str, source_row: int) -> str:
        """Name sources independently of output root, without basename collisions."""
        # Full path plus class distinguishes same-named sources, and row position
        # preserves intentional oversampling. Limit the readable stem so long
        # source filenames still fit normal filesystem component-length limits.
        identity = sha256(json.dumps([species, image_path]).encode()).hexdigest()
        readable_stem = _path_component(Path(image_path).stem)[:80]
        return f"{readable_stem}_{identity}_row{source_row:08d}"
