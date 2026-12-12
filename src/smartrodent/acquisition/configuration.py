"""Acquisition settings: a ``source: {name, parameters}`` block (D11).

The source is not built while the plan is parsed, unlike other configured
components: it needs ``output_path``, a sibling setting, so ``build()``
constructs it explicitly once the whole plan is validated.
"""

from pathlib import Path
from typing import Annotated

from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass

from smartrodent.acquisition import sources
from smartrodent.acquisition.acquisition import ImageAcquisition
from smartrodent.acquisition.downloader import ImageDownloader
from smartrodent.acquisition.http_session import retrying_session
from smartrodent.acquisition.sources import RecordSource
from smartrodent.core.config.components import ComponentSpec
from smartrodent.core.config.loading import load_section
from smartrodent.core.config.settings import (
    MappingInput,
    Nonblank,
    NonnegativeInt,
    NonnegativeNumber,
    PathSetting,
    parse_settings,
)


@dataclass(frozen=True, config=ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class AcquisitionPlan:
    """A dataset acquired for a list of names with one shared record source.

    Args:
        output_path: Root directory; one subdirectory per name.
        names: Classes or species to acquire, in configured order.
        source: ``{name, parameters}`` of the record-source class (in
            ``acquisition.sources``, or ``module:attr``); built by ``build()``.
        max_retries: Retries after the first attempt of each image request.
        backoff_factor: Base of the exponential delay between image retries.
        image_timeout: Per-image request timeout, in seconds.
    """

    output_path: PathSetting
    names: Annotated[list[Nonblank], Field(min_length=1)]
    source: MappingInput[ComponentSpec]
    max_retries: NonnegativeInt = 5
    backoff_factor: NonnegativeNumber = 0.5
    image_timeout: NonnegativeNumber = 60

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AcquisitionPlan":
        """Read an acquisition configuration.

        Args:
            path: YAML file; paths inside are relative to the working directory.

        Returns:
            The validated plan. Its source is not built and no record or
            image request has been made yet.

        Raises:
            ValueError: A setting is invalid.
        """
        return parse_settings(cls, load_section(path))

    def build(self) -> ImageAcquisition:
        """Build the configured source and downloader into an acquisition.

        Returns:
            An acquisition ready for ``retrieve_records``, ``download_images``
            or ``download``.

        Raises:
            ValueError: The source is unknown, not a concrete `RecordSource`,
                or rejects its parameters.
        """
        source = self.source.build(sources, RecordSource, output_path=self.output_path)
        downloader = ImageDownloader(
            retrying_session(self.max_retries, self.backoff_factor),
            timeout=self.image_timeout,
        )
        return ImageAcquisition(self.output_path, self.names, source, downloader)
