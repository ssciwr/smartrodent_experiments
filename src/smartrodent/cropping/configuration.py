"""Configured dataset-creation plans: one shared detector, layout and class selection.

Bare detector names resolve against ``cropping.detectors``, never against this module
or the creator module.
"""

from pathlib import Path
from typing import Annotated, Literal, TypedDict

from pydantic import BeforeValidator, ConfigDict, Field, with_config
from pydantic.dataclasses import dataclass

from smartrodent.core.config.components import ComponentSpec
from smartrodent.core.config.loading import load_section
from smartrodent.core.config.settings import (
    ClassNames,
    Count,
    MappingInput,
    PathSetting,
    parse_settings,
)
from smartrodent.cropping import detectors
from smartrodent.cropping.detectors import Detector
from smartrodent.cropping.yolo_dataset_creation import (
    ClassifierLayout,
    DetectorLayout,
    YoloDatasetCreator,
)


@with_config(ConfigDict(extra="forbid"))
class _DatasetPaths(TypedDict):
    """Input records and output root of one dataset."""

    path_to_image_data: PathSetting
    dataset_output_path: PathSetting


def _build_detector(spec) -> "Detector":
    """Build a configured detector when the configuration is parsed.

    Building is cheap (weights load on first use), and a bad name or parameter
    then fails before any records are read.
    """
    spec = parse_settings(MappingInput[ComponentSpec], spec)
    if "model" in spec.parameters:
        raise ValueError("model is a Python-only setting; configure model_name")
    return spec.build(detectors, Detector)


@dataclass(frozen=True, config=ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class DatasetCreationPlan:
    """Datasets created with one shared detector, layout and class selection.

    Args:
        detector: ``{name, parameters}`` of the detector class (in
            ``cropping.detectors``, or ``module:attr``), built when the plan is
            parsed; one instance serves every dataset, so weights load once.
            ``model`` is Python-only.
        datasets: Input and output directories of each dataset, in creation order.
        layout: ``detector`` (symlinked images and box labels) or ``classifier``
            (saved crops per class).
        class_names: Species in class-index order; None selects all in sorted order.
        batch_size: Source rows per inference call.
    """

    detector: Annotated[Detector, BeforeValidator(_build_detector)]
    datasets: Annotated[tuple[MappingInput[_DatasetPaths], ...], Field(min_length=1)]
    layout: Literal["detector", "classifier"]
    class_names: ClassNames | None = None
    batch_size: Count = 32

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DatasetCreationPlan":
        """Read a dataset-creation configuration.

        Args:
            path: YAML file; paths inside are relative to the working directory.

        Returns:
            The validated plan with its detector built; no records are read and
            no weights are loaded yet.

        Raises:
            ValueError: A setting, including the detector, is invalid.
        """
        return parse_settings(cls, load_section(path))

    def creators(self) -> list[YoloDatasetCreator]:
        """Build one creator per dataset; each reads and checks its records, nothing else.

        Returns:
            Creators in ``datasets`` order, sharing one detector with unloaded weights.

        Raises:
            ValueError: Any dataset's records are invalid.
        """
        layouts = {"detector": DetectorLayout, "classifier": ClassifierLayout}
        layout = layouts[self.layout]()
        return [
            YoloDatasetCreator(
                **paths,
                layout=layout,
                detector=self.detector,
                class_names=self.class_names,
                batch_size=self.batch_size,
            )
            for paths in self.datasets
        ]

    def create(self) -> list[Path]:
        """Create every dataset after preparing all creators.

        Every creator reads and checks its records first, so an invalid later
        dataset is reported before the first one is written.

        Returns:
            Root directory of each created dataset.
        """
        return [creator.create() for creator in self.creators()]
