"""Typed settings for the bundle-export scripts, built from an already-loaded mapping.

These reject an unknown key: a mistyped ``alias`` or ``version`` would
otherwise silently export a different model version instead of failing,
which is the exact silent-default risk AGENTS.md warns against.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from smartrodent.core.config.settings import reject_unknown_keys


@dataclass(frozen=True)
class OnnxBundleConfiguration:
    """Settings for exporting a registered classifier version as a bundle.

    Args:
        tracking_uri: MLflow tracking and registry URI.
        registered_model_name: Registry name; becomes ``info.name``.
        output_directory: New or empty directory receiving the bundle.
        taxonomy: Label to ``Taxon`` fields for every class.
        alias: Registry alias to resolve when no version is given.
        version: Explicit registry version, overriding the alias.
    """

    tracking_uri: str
    registered_model_name: str
    output_directory: Path
    taxonomy: Mapping[str, Mapping]
    alias: str = "champion"
    version: str | int | None = None

    @classmethod
    def from_mapping(cls, values: Mapping) -> "OnnxBundleConfiguration":
        """Build the settings from a loaded YAML mapping.

        Args:
            values: The script's loaded configuration document.

        Returns:
            The typed export settings.

        Raises:
            KeyError: ``tracking_uri``, ``registered_model_name``,
                ``output_directory``, or ``taxonomy`` is missing.
            ValueError: An unrecognized key is present.
        """
        reject_unknown_keys(cls, values)
        return cls(
            tracking_uri=values["tracking_uri"],
            registered_model_name=values["registered_model_name"],
            output_directory=Path(values["output_directory"]),
            taxonomy=values["taxonomy"],
            alias=values.get("alias", cls.alias),
            version=values.get("version"),
        )


@dataclass(frozen=True)
class UltralyticsBundleConfiguration:
    """Settings for exporting an Ultralytics checkpoint as a bundle.

    Args:
        checkpoint: Trained ``best.pt``; its folder is only read.
        model_card_template: Model-card template with the narrative filled in.
        output_directory: New or empty directory receiving the bundle.
        info: The model's ``name``, ``version`` and ``description``.
        taxonomy: Label to ``Taxon`` fields for every class; classifiers only.
        confidence: Minimum score a detector's embedded NMS keeps; detectors only.
    """

    checkpoint: Path
    model_card_template: Path
    output_directory: Path
    info: Mapping[str, str]
    taxonomy: Mapping[str, Mapping] | None = None
    confidence: float | None = None

    @classmethod
    def from_mapping(cls, values: Mapping) -> "UltralyticsBundleConfiguration":
        """Build the settings from a loaded YAML mapping.

        Args:
            values: The script's loaded configuration document.

        Returns:
            The typed export settings.

        Raises:
            KeyError: ``checkpoint``, ``model_card_template``,
                ``output_directory``, or ``info`` is missing.
            ValueError: An unrecognized key is present.
        """
        reject_unknown_keys(cls, values)
        return cls(
            checkpoint=Path(values["checkpoint"]),
            model_card_template=Path(values["model_card_template"]),
            output_directory=Path(values["output_directory"]),
            info=values["info"],
            taxonomy=values.get("taxonomy"),
            confidence=values.get("confidence"),
        )
