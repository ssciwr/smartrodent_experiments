"""Shared image download, used by every record source's acquisition."""

import logging
from pathlib import Path

import requests


class ImageDownloader:
    """Downloads one image at a time into the shared record tree.

    An existing file is reused without a request. A permanently missing image
    (404 or 410 — a server withholding or having removed it) is skipped and
    logged rather than failing the whole acquisition (A1, B5, D9). A run killed
    mid-write cannot leave a truncated file that a later run accepts: the
    response is written to a temporary path and renamed into place only once
    complete (A1, B7).

    Args:
        session: Retrying HTTP session used for every image request.
        timeout: Per-request timeout, in seconds.
    """

    def __init__(self, session: requests.Session, *, timeout: float = 60) -> None:
        self.session = session
        self.timeout = timeout
        self.logger = logging.getLogger(__name__)

    def download(self, url: str, path: Path) -> bool:
        """Ensure ``path`` holds the image at ``url``.

        Args:
            url: Image URL.
            path: Destination file; its parent directory must already exist.

        Returns:
            True if the image is now available (already existed, or was just
            downloaded); False if the server reports it is permanently gone.

        Raises:
            requests.HTTPError: If the request fails with another status after
                retries.
            requests.ConnectionError: If the server stays unreachable.
        """
        if path.is_file():
            return True
        response = self.session.get(url, timeout=self.timeout)
        if response.status_code in (404, 410):
            self.logger.info(
                "Image permanently unavailable (%s): %s", response.status_code, url
            )
            return False
        response.raise_for_status()
        temporary = path.with_name(f"{path.name}.part")
        temporary.write_bytes(response.content)
        temporary.replace(path)
        return True

    def close(self) -> None:
        """Close the underlying session."""
        self.session.close()
