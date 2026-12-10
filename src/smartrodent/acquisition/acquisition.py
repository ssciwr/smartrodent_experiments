"""Own a shared record tree: retrieve one name's records, then its images."""

import logging
import os
from pathlib import Path

import pandas as pd

from smartrodent.acquisition.downloader import ImageDownloader
from smartrodent.acquisition.sources import RecordSource


def _usable(value: object) -> bool:
    """A non-missing, nonempty string value."""
    return isinstance(value, str) and bool(value.strip())


class ImageAcquisition:
    """Build one dataset tree from a record source and a shared image downloader.

    Args:
        output_path: Root directory; one subdirectory per name.
        names: Classes or species to acquire, in configured order.
        source: Retrieves one name's eligible records, not its images.
        downloader: Downloads the images named by those records.

    Attributes:
        output_path (Path): Absolute dataset root directory.
        names (list[str]): Names acquired, in configured order.
        logger (logging.Logger): The module's logger; the entry point decides
            where its messages go.
    """

    def __init__(
        self,
        output_path: str | Path,
        names: list[str],
        source: RecordSource,
        downloader: ImageDownloader,
    ) -> None:
        self.output_path = Path(output_path).resolve()
        self.names = list(names)
        self.source = source
        self.downloader = downloader
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)

    def download(self) -> None:
        """Retrieve records for every name before downloading any image."""
        try:
            self.retrieve_records()
            self.download_images()
        finally:
            self.source.close()
            self.downloader.close()

    def retrieve_records(self) -> None:
        """Save each name's records, reusing any that already exist on disk.

        Delete a name's ``records.csv`` to retrieve it again.

        Raises:
            Whatever the source raises while retrieving one name's records.
        """
        for name in self.names:
            class_path = self.output_path / name
            class_path.mkdir(parents=True, exist_ok=True)
            records_path = class_path / "records.csv"
            if records_path.is_file():
                self.logger.info(
                    "Found existing records.csv for %s, skipping retrieval", name
                )
                continue
            self.logger.info("Retrieving records for %s", name)
            records = self.source.retrieve(name)
            records.to_csv(records_path, index=False)

    def download_images(self) -> None:
        """Download every name's eligible images, dropping permanently missing ones.

        No records are retrieved during this phase. Saved image paths are
        relative to the shared dataset root (the parent of ``output_path``).

        Raises:
            FileNotFoundError: If a name has no saved records; run
                ``retrieve_records()`` first.
            KeyError: If a nonempty frame is missing ``image_url``/``image_file``.
            requests.HTTPError: If an image request returns an error status.
        """
        for name in self.names:
            class_path = self.output_path / name
            records_path = class_path / "records.csv"
            try:
                records = pd.read_csv(records_path)
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    f"Missing records for {name}: {records_path}. "
                    "Run retrieve_records() before download_images()."
                ) from error
            if not records.empty:
                missing = {"image_url", "image_file"} - set(records.columns)
                if missing:
                    raise KeyError(f"Missing required columns: {sorted(missing)}")

            images_path = class_path / "imgs"
            images_path.mkdir(exist_ok=True)
            self.logger.info("Downloading images for %s", name)
            kept = self._download_name_images(records, images_path)
            kept.to_csv(records_path, index=False)
            self.logger.info("%s images available for %s", len(kept), name)

    def _download_name_images(
        self, records: pd.DataFrame, images_path: Path
    ) -> pd.DataFrame:
        """Download eligible rows' images and return only the available rows."""
        if records.empty:
            kept = records.copy()
            kept["image_path"] = pd.Series(dtype=object)
            return kept

        available = [
            self.downloader.download(url, images_path / file)
            if _usable(url) and _usable(file)
            else False
            for url, file in zip(records["image_url"], records["image_file"])
        ]
        kept = records.loc[available].copy()
        kept["image_path"] = [
            os.path.relpath((images_path / file).resolve(), self.output_path.parent)
            for file in kept["image_file"]
        ]
        return kept
