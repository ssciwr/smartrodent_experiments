"""Record sources: retrieve one name's eligible photo records, not its images.

Bare source names in an acquisition configuration resolve against this module.
"""

from __future__ import annotations

import json
import logging
import random
import urllib.parse
import zipfile
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Protocol, runtime_checkable

import pandas as pd
from pydantic import Field, validate_call
from pyinaturalist.session import ClientSession
from pyinaturalist.v2 import get_observations as get_observations_v2
from tqdm.auto import tqdm

from smartrodent.acquisition.http_session import retrying_session
from smartrodent.core.config.settings import (
    Nonblank,
    NonnegativeInt,
    NonnegativeNumber,
    PathSetting,
    Seed,
)

type Year = Annotated[int, Field(strict=True)]


@runtime_checkable
class RecordSource(Protocol):
    """Retrieves one name's eligible records, without downloading images."""

    @abstractmethod
    def retrieve(self, name: str) -> pd.DataFrame:
        """Return the eligible photo rows for ``name``.

        Args:
            name: Species or class to retrieve.

        Returns:
            One row per eligible photo, with at least ``image_url`` and
            ``image_file`` columns (``image_file`` names the saved image, not
            a path); other columns are source-specific provenance. A readable,
            header-only frame with these columns if nothing is eligible.
        """
        ...

    @abstractmethod
    def close(self) -> None:
        """Release the source's own session and any per-run caches."""
        ...


class InaturalistSource(RecordSource):
    """Retrieve licensed iNaturalist observations for a configured species.

    Args:
        output_path: The acquisition's dataset root; only used to anchor the
            default cache paths next to it.
        years: Explicit observation years. Mutually exclusive with
            `first_year` and `last_year`.
        first_year: First year in an inclusive year range.
        last_year: Last year in an inclusive year range.
        quality_grade: iNaturalist observation quality grade to request.
        max_img_num: Maximum number of licensed images retrieved per name.
        max_observations: Maximum number of raw API observations requested per
            name. Duplicate observations count toward this budget.
        allowed_licenses: iNaturalist photo license codes accepted.
        cache_file: SQLite response-cache path. Defaults next to `output_path`.
        ratelimit_path: Persistent SQLite rate-limit path. Defaults next to
            `output_path` and is retained between runs.
        backoff_factor: Exponential backoff factor for API retries.
        max_retries: Retries after the first attempt of each API request.

    Attributes:
        years (list[int]): Resolved years sent together in each API request.
        session (ClientSession): Persistent API session owned by this source;
            it rate-limits, caches and retries the API requests.
        logger (logging.Logger): The module's logger; the entry point decides
            where its messages go.

    Raises:
        ValueError: If a setting is invalid, or the year selection is missing,
            inconsistent, or empty.
    """

    @validate_call
    def __init__(
        self,
        output_path: PathSetting,
        years: list[Year] | None = None,
        first_year: Year | None = None,
        last_year: Year | None = None,
        quality_grade: Nonblank = "research",
        max_img_num: NonnegativeInt = 2000,
        max_observations: NonnegativeInt = 4000,
        allowed_licenses: tuple[Nonblank, ...] = ("cc-by-nc",),
        cache_file: PathSetting | None = None,
        ratelimit_path: PathSetting | None = None,
        backoff_factor: NonnegativeNumber = 0.5,
        max_retries: NonnegativeInt = 5,
    ) -> None:
        # Resolved the same way as ImageAcquisition's own output_path, so the
        # default cache paths below land next to the same directory it writes to.
        output_path = Path(output_path).resolve()
        self.years = self._resolve_years(years, first_year, last_year)
        self.quality_grade = quality_grade
        self.max_img_num = max_img_num
        self.max_observations = max_observations
        configured_licenses = list(dict.fromkeys(allowed_licenses))
        self.allowed_licenses = set(configured_licenses)

        default_prefix = output_path.parent / f".{output_path.name}"
        self.cache_file = (
            Path(cache_file).expanduser().resolve()
            if cache_file is not None
            else Path(f"{default_prefix}_api_requests.db")
        )
        self.ratelimit_path = (
            Path(ratelimit_path).expanduser().resolve()
            if ratelimit_path is not None
            else Path(f"{default_prefix}_api_ratelimit.db")
        )
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.ratelimit_path.parent.mkdir(parents=True, exist_ok=True)
        self.session = ClientSession(
            cache_file=self.cache_file,
            ratelimit_path=str(self.ratelimit_path),
            backoff_factor=backoff_factor,
            max_retries=max_retries,
        )
        # pyinaturalist 0.21.1 validates uppercase licenses while API v2 accepts
        # lowercase values. Session parameters bypass that incompatible validator.
        self.session.params["photo_license"] = ",".join(configured_licenses)
        self.logger = logging.getLogger(__name__)

    @staticmethod
    def _resolve_years(
        years: Sequence[int] | None, first_year: int | None, last_year: int | None
    ) -> list[int]:
        """Validate explicit years or turn an inclusive range into a list.

        Exactly one of the two ways to select years must be given: a non-empty
        `years` sequence, or both `first_year` and `last_year`.

        Args:
            years: Explicit observation years, or None. An empty sequence counts
                as no selection, which lets a config file keep an unused
                `years: []` entry next to a year range.
            first_year: First year of an inclusive range, or None.
            last_year: Last year of an inclusive range, or None.

        Returns:
            The explicit years unchanged, or the expanded inclusive range.

        Raises:
            ValueError: If both selections are given, if neither is given, or if
                `first_year` is greater than `last_year`.
        """
        explicit_years = list(years or [])
        range_parts = (first_year is not None) + (last_year is not None)

        if range_parts and explicit_years:
            raise ValueError("years and first_year/last_year are mutually exclusive")
        if range_parts != 2 and not explicit_years:
            raise ValueError("must have either years or first_year and last_year")
        if range_parts == 2:
            if first_year > last_year:
                raise ValueError("first_year must be less than or equal to last_year")
            return list(range(first_year, last_year + 1))

        return explicit_years

    def retrieve(self, name: str) -> pd.DataFrame:
        """Fetch one species' eligible photos and add the common download columns.

        Args:
            name: Scientific name to request from iNaturalist.

        Returns:
            One row per eligible photo, with the dotted iNaturalist columns
            plus `image_url` (the photo's large variant) and `image_file`
            (its destination filename), or a readable header-only frame when
            no photo is eligible.
        """
        records_df = self._get_species_records(name)
        records_df["image_url"] = records_df["photo.url"].map(
            lambda url: url.replace("square", "large") if isinstance(url, str) else url
        )
        records_df["image_file"] = [
            f"{int(photo_id)}_{int(photo_index)}.jpg"
            for photo_id, photo_index in zip(
                records_df["id"], records_df["photo_index"]
            )
        ]
        return records_df

    def _get_species_records(self, species: str) -> pd.DataFrame:
        """Fetch a bounded random v2 sample and flatten it to photo rows.

        Args:
            species: Scientific name to request from iNaturalist.

        Returns:
            One row per eligible photo, preserving the established dotted-column
            schema, or a readable header-only frame when no photo is eligible.
        """
        records: list[dict[str, Any]] = []
        remaining = self.max_observations
        page = 1
        with tqdm(
            total=self.max_observations, desc=f"Fetching {species} records"
        ) as progress:
            while remaining > 0:
                page_size = min(200, remaining)
                self.logger.info(
                    "Fetching up to %s %s observations on page %s",
                    page_size,
                    species,
                    page,
                )
                # The API session retries transient failures itself; anything it
                # gives up on propagates, so saved records stay as they are.
                response = get_observations_v2(
                    taxon_name=species,
                    quality_grade=self.quality_grade,
                    year=self.years,
                    photos=True,
                    order_by="random",
                    page=page,
                    per_page=page_size,
                    fields="all",
                    session=self.session,
                )
                page_records = response.get("results", [])[:remaining]
                records.extend(page_records)
                retrieved = len(page_records)
                remaining -= retrieved
                progress.update(retrieved)

                total_results = response.get("total_results")
                population_exhausted = (
                    isinstance(total_results, int) and len(records) >= total_results
                )
                if retrieved < page_size or population_exhausted:
                    break
                page += 1

        # Keep one row per photo, retaining its original position for filenames.
        photo_records = []
        for record in records:
            observation = {
                key: value for key, value in record.items() if key != "photos"
            }
            for photo_index, photo in enumerate(record.get("photos", [])):
                photo_records.append(
                    {**observation, "photo_index": photo_index, "photo": photo}
                )
        records_df = pd.json_normalize(photo_records)
        required_columns = [
            "id",
            "photo_index",
            "photo.url",
            "photo.license_code",
        ]
        if records_df.empty or "photo.license_code" not in records_df.columns:
            return pd.DataFrame(columns=required_columns)

        records_df = records_df[
            records_df["photo.license_code"].isin(self.allowed_licenses)
        ]
        records_df = records_df.drop_duplicates(subset=["id", "photo_index"]).head(
            self.max_img_num
        )
        return records_df.reset_index(drop=True)

    def close(self) -> None:
        """Close the API session and remove its response cache.

        The persistent rate-limit database is retained between runs.
        """
        cache_path = Path(self.session.cache.db_path)
        self.session.close()
        for path in (cache_path, Path(f"{cache_path}-wal"), Path(f"{cache_path}-shm")):
            path.unlink(missing_ok=True)


class LilaSource(RecordSource):
    """Select LILA camera-trap images for a configured taxon or raw label.

    Args:
        output_path: The acquisition's dataset root; only used to anchor the
            metadata cache next to it.
        classes: Every output class configured for this acquisition (Latin
            taxa of any rank, or raw LILA labels such as `empty`); needed even
            when retrieving one of them, because a label's most specific
            configured match can depend on which other classes are configured.
        datasets: LILA dataset names, as in the LILA index, mapped to the
            license each dataset is published under.
        allowed_licenses: Dataset licenses that may be used; datasets with
            other licenses are skipped.
        index_url: URL of the LILA camera-trap dataset index CSV.
        taxonomy_url: URL of the LILA taxonomy-mapping CSV.
        max_img_num: Maximum images per class and dataset.
        seed: Seed for sampling sequences when capping.
        max_retries: Retries after the first attempt of each request.
        backoff_factor: Base of the exponential delay between retries, in
            seconds.

    Attributes:
        cache (Path): Directory holding downloaded LILA index, taxonomy, and
            metadata zips.
        session: Session that retries transient failures of every request.
        logger (logging.Logger): The module's logger; the entry point decides
            where its messages go.

    Raises:
        ValueError: If a setting is invalid.
    """

    # Most to least specific: a label goes to the first rank that is a configured class.
    RANKS = (
        "species",
        "subgenus",
        "genus",
        "tribe",
        "subfamily",
        "family",
        "superfamily",
        "suborder",
        "order",
        "class",
    )

    @validate_call
    def __init__(
        self,
        output_path: PathSetting,
        classes: Annotated[list[Nonblank], Field(min_length=1)],
        datasets: Annotated[dict[Nonblank, Nonblank], Field(min_length=1)],
        allowed_licenses: list[Nonblank],
        index_url: Nonblank,
        taxonomy_url: Nonblank,
        max_img_num: NonnegativeInt = 2500,
        seed: Seed = 42,
        max_retries: NonnegativeInt = 5,
        backoff_factor: NonnegativeNumber = 0.5,
    ) -> None:
        output_path = Path(output_path).resolve()
        self.cache = output_path / "metadata"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.classes = list(classes)
        self.datasets = dict(datasets)
        self.allowed_licenses = set(allowed_licenses)
        self.index_url = index_url
        self.taxonomy_url = taxonomy_url
        self.max_img_num = max_img_num
        self.seed = seed
        self.session = retrying_session(max_retries, backoff_factor)
        self.logger = logging.getLogger(__name__)
        # Every configured class is resolved per dataset on the first call that
        # touches it, then reused: retrieve(name) is called once per class, and
        # re-parsing each dataset's metadata zip per class would cost a factor of
        # len(classes) instead of once per dataset.
        self._records_by_dataset: dict[str, dict[str, pd.DataFrame]] = {}

    def retrieve(self, name: str) -> pd.DataFrame:
        """Return one class's capped image rows across every allowed dataset.

        Args:
            name: Configured class to retrieve; must be one of `classes`.

        Returns:
            One row per eligible, capped image, with `image_url` and
            `image_file` columns, or a readable header-only frame when
            nothing is eligible.

        Raises:
            ValueError: `name` is not a configured class, or a metadata zip
                does not hold exactly one JSON file.
            KeyError: If a configured dataset is not in the LILA index.
            requests.HTTPError: If an index, taxonomy, or metadata request fails.
        """
        if name not in self.classes:
            raise ValueError(f"{name!r} is not a configured class: {self.classes}")
        frames = [
            records[name]
            for dataset_name in self.datasets
            if name in (records := self._dataset_records_cached(dataset_name))
        ]
        if frames:
            return pd.concat(frames, ignore_index=True)
        return pd.DataFrame(columns=["id", "photo.id", "image_url", "image_file"])

    def _dataset_records_cached(self, dataset_name: str) -> dict[str, pd.DataFrame]:
        """Return `dataset_name`'s per-class rows, computing them only once."""
        if dataset_name not in self._records_by_dataset:
            license = self.datasets[dataset_name]
            if license not in self.allowed_licenses:
                self.logger.info(
                    "Skipping %s: license %s is not allowed", dataset_name, license
                )
                self._records_by_dataset[dataset_name] = {}
            else:
                index = pd.read_csv(
                    self._fetch(self.index_url), dtype=str, keep_default_na=False
                ).set_index("name")
                taxonomy = pd.read_csv(
                    self._fetch(self.taxonomy_url), dtype=str, keep_default_na=False
                )
                rows = taxonomy[
                    taxonomy["dataset_name"] == dataset_name
                ].drop_duplicates("query")
                labels = rows.set_index("query").to_dict("index")
                self._records_by_dataset[dataset_name] = self._dataset_records(
                    dataset_name, license, index.loc[dataset_name], labels
                )
        return self._records_by_dataset[dataset_name]

    def close(self) -> None:
        """Close the retrying session used for every request."""
        self.session.close()

    def _dataset_records(
        self,
        name: str,
        license: str,
        info: pd.Series,
        labels: dict[str, dict[str, str]],
    ) -> dict[str, pd.DataFrame]:
        """Return capped image rows per class for one dataset.

        An image with several classes gets one row in each class, holding only
        that class's labels and boxes.

        Args:
            name: LILA dataset name.
            license: License of the dataset, stored on every row.
            info: The dataset's row from the LILA index.
            labels: Taxonomy rows of this dataset, keyed by raw LILA label.

        Returns:
            Class names mapped to their capped image rows.
        """
        data = self._load_json(info["metadata_url_gcp"])
        category = {c["id"]: c["name"] for c in data["categories"]}
        annotations = pd.DataFrame(data["annotations"]).reindex(
            columns=["image_id", "category_id", "bbox"]
        )
        annotations["category"] = annotations["category_id"].map(category)
        annotations["class_name"] = annotations["category"].map(
            lambda label: self._match(label, labels.get(label, {}))
        )
        annotations = annotations.dropna(subset=["class_name"])
        if annotations.empty:
            return {}

        images = pd.DataFrame(data["images"]).rename(columns={"id": "image_id"})
        # Frames of a sequence are near-duplicates and must stay in one split;
        # datasets without sequences fall back to the camera location.
        group = images["seq_id"] if "seq_id" in images else images["location"]
        images["id"] = name + "/" + group.astype(str)
        images["photo.id"] = name + "/" + images["image_id"].astype(str)
        images["image_url"] = (
            info["image_base_url_gcp"].rstrip("/")
            + "/"
            + images["file_name"].map(urllib.parse.quote)
        )
        images["image_file"] = (
            info["short_name"] + "_" + images["file_name"].str.replace("/", "__")
        )

        rows = (
            annotations.groupby(["image_id", "class_name"])
            .agg(
                category=("category", lambda s: "|".join(sorted(set(s)))),
                bbox=(
                    "bbox",
                    lambda s: json.dumps([b for b in s if isinstance(b, list)]),
                ),
            )
            .reset_index()
            .merge(images, on="image_id")
        )
        rows["dataset"] = name
        rows["license"] = license
        return {c: self._cap(frame, name, c) for c, frame in rows.groupby("class_name")}

    def _match(self, label: str, taxon: Mapping[str, str]) -> str | None:
        """Return the most specific configured class for a LILA label, or None.

        The raw label counts as most specific, so classes such as `empty` match
        directly; then the taxonomy ranks are tried from finest to coarsest.

        Args:
            label: Raw LILA category name.
            taxon: The label's taxonomy row, empty if the label has none.

        Returns:
            The configured class name as written in the config, or None.
        """
        lookup = {c.lower(): c for c in self.classes}
        for candidate in [label, *(taxon.get(rank, "") for rank in self.RANKS)]:
            if candidate.lower() in lookup:
                return lookup[candidate.lower()]
        return None

    def _cap(
        self, frame: pd.DataFrame, dataset_name: str, class_name: str
    ) -> pd.DataFrame:
        """Take whole sequences in seeded random order until `max_img_num` rows.

        Only the last sequence taken may be cut. Seeding with dataset and class
        keeps every selection independent of the others.

        Args:
            frame: Image rows of one class in one dataset.
            dataset_name: LILA dataset name, part of the seed.
            class_name: Class name, part of the seed.

        Returns:
            At most `max_img_num` rows, without the `class_name` column.
        """
        groups = sorted(frame["id"].unique())
        random.Random(f"{self.seed}|{dataset_name}|{class_name}").shuffle(groups)
        order = frame["id"].map({group: i for i, group in enumerate(groups)})
        capped = frame.assign(_order=order).sort_values(["_order", "photo.id"])
        return capped.head(self.max_img_num).drop(columns=["_order", "class_name"])

    def _fetch(self, url: str) -> Path:
        """Download `url` into the metadata cache once and return its path.

        Args:
            url: File to download; its basename names the cached file.

        Returns:
            Path of the cached file.

        Raises:
            requests.HTTPError: If the request still fails after retries.
        """
        path = self.cache / Path(urllib.parse.urlparse(url).path).name
        if not path.is_file():
            response = self.session.get(url, timeout=120)
            response.raise_for_status()
            path.write_bytes(response.content)
        return path

    def _load_json(self, url: str) -> dict[str, Any]:
        """Load the single JSON file inside a cached metadata zip.

        Args:
            url: URL of the dataset's metadata zip.

        Returns:
            The parsed COCO Camera Traps metadata.

        Raises:
            ValueError: If the zip does not hold exactly one JSON file.
        """
        with zipfile.ZipFile(self._fetch(url)) as archive:
            (member,) = [n for n in archive.namelist() if n.endswith(".json")]
            return json.loads(archive.read(member))
