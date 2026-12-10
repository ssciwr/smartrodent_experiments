"""iNaturalist record retrieval against a fake observations API.

Only the real boundary is replaced: `get_observations_v2` (the iNaturalist API).
Downloading images is `ImageAcquisition`'s responsibility, covered in
`test_acquisition.py`; this file only covers `InaturalistSource.retrieve`.
"""

import pytest

from smartrodent.acquisition.sources import InaturalistSource

PHOTO_COLUMNS = ["id", "photo_index", "photo.url", "photo.license_code"]


class FakeObservationsApi:
    """Answer `get_observations_v2` from a fixed population per species.

    `errors` maps a species to an exception raised for its requests. Every
    request's parameters are recorded in `requests`. Pages are offset by 200, the
    source's full page size; the real API offsets by the requested `per_page`,
    which only matters for a short last page of a random, deduplicated sample.
    """

    def __init__(self):
        self.observations: dict[str, list[dict]] = {}
        self.errors: dict[str, Exception] = {}
        self.requests: list[dict] = []

    def __call__(self, **params):
        self.requests.append(params)
        species = params["taxon_name"]
        if species in self.errors:
            raise self.errors[species]
        population = self.observations.get(species, [])
        start = (params["page"] - 1) * 200
        return {
            "results": population[start : start + params["per_page"]],
            "total_results": len(population),
        }


@pytest.fixture
def api(monkeypatch):
    """The fake iNaturalist API, in place of the real one."""
    fake = FakeObservationsApi()
    monkeypatch.setattr("smartrodent.acquisition.sources.get_observations_v2", fake)
    return fake


def observation(observation_id, licenses):
    """An API observation with one photo per license; a thumbnail-shaped URL."""
    return {
        "id": observation_id,
        "observed_on": "2022-05-10",
        "species_guess": "Mus musculus",
        "photos": [
            {
                "id": observation_id * 10 + index,
                "url": f"https://example.test/{observation_id}/{index}/square.jpg",
                "license_code": license_code,
            }
            for index, license_code in enumerate(licenses)
        ],
    }


def make_source(tmp_path, **settings):
    """A source writing cache files only below `tmp_path`, retrying without delay."""
    options = {
        "output_path": tmp_path / "dataset",
        "years": [2022],
        "cache_file": tmp_path / "api_requests.db",
        "ratelimit_path": tmp_path / "api_ratelimit.db",
        "backoff_factor": 0,
    }
    options.update(settings)
    return InaturalistSource(**options)


def test_constructor_year_range(tmp_path):
    source = InaturalistSource(
        output_path=tmp_path / "test", first_year=2020, last_year=2023
    )

    assert source.years == [2020, 2021, 2022, 2023]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "either years or first_year and last_year"),
        ({"first_year": 2020}, "either years or first_year and last_year"),
        (
            {"years": [2022], "first_year": 2020, "last_year": 2023},
            "mutually exclusive",
        ),
        # half a range next to explicit years must not be silently ignored
        ({"years": [2022], "first_year": 2020}, "mutually exclusive"),
        ({"first_year": 2023, "last_year": 2020}, "less than or equal"),
    ],
)
def test_constructor_rejects_invalid_years(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        InaturalistSource(output_path=tmp_path / "test", **kwargs)


def test_default_cache_paths_are_anchored_next_to_output_path(tmp_path):
    source = InaturalistSource(output_path=tmp_path / "dataset", years=[2022])

    assert source.cache_file == tmp_path / ".dataset_api_requests.db"
    assert source.ratelimit_path == tmp_path / ".dataset_api_ratelimit.db"


def test_license_filter_reaches_the_session(tmp_path):
    source = make_source(tmp_path, allowed_licenses=["cc-by-nc", "cc0"])

    assert source.session.params["photo_license"] == "cc-by-nc,cc0"


def test_close_removes_the_response_cache_but_retains_rate_accounting(tmp_path):
    source = make_source(tmp_path)
    cache_file, ratelimit_path = source.cache_file, source.ratelimit_path
    cache_file.touch(exist_ok=True)
    ratelimit_path.touch(exist_ok=True)

    source.close()

    assert not cache_file.exists()
    assert ratelimit_path.exists()


# --- retrieval --------------------------------------------------------------------


def test_retrieval_combines_filters_in_bounded_random_pages(tmp_path, api):
    api.observations = {
        "Mus musculus": [observation(index, ["cc-by"]) for index in range(1, 202)]
    }
    source = make_source(
        tmp_path,
        years=[2020, 2022],
        max_observations=201,
        max_img_num=3,
        allowed_licenses=["cc-by", "cc0"],
    )

    records = source.retrieve("Mus musculus")

    assert [request["per_page"] for request in api.requests] == [200, 1]
    for page, request in enumerate(api.requests, start=1):
        assert request["session"] is source.session
        assert request["year"] == [2020, 2022]
        assert request["photos"] is True
        assert request["order_by"] == "random"
        assert request["page"] == page
        assert request["fields"] == "all"
    assert len(records) == 3


def test_retrieval_filters_licenses_before_capping_photo_rows(tmp_path, api):
    api.observations = {
        "Mus musculus": [observation(101, [None, "cc-by-nc", "cc-by", "cc0"])]
    }
    source = make_source(
        tmp_path, max_observations=1, max_img_num=2, allowed_licenses=["cc-by", "cc0"]
    )

    records = source.retrieve("Mus musculus")

    assert set(records["photo.license_code"]) == {"cc-by", "cc0"}
    assert set(records["photo_index"]) == {2, 3}


def test_duplicate_observations_consume_the_explicit_budget(tmp_path, api):
    duplicate = observation(101, ["cc-by"])
    api.observations = {
        "Mus musculus": [duplicate, duplicate, observation(102, ["cc-by"])]
    }
    source = make_source(tmp_path, max_observations=3, allowed_licenses=["cc-by"])

    records = source.retrieve("Mus musculus")

    assert len(api.requests) == 1
    assert not records.duplicated(["id", "photo_index"]).any()


def test_retrieval_writes_one_row_per_photo(tmp_path, api):
    api.observations = {
        "Mus musculus": [
            {
                "id": 123,
                "photos": [
                    {"id": 11, "url": "first", "license_code": "cc-by-nc"},
                    {"id": 12, "url": "second", "license_code": "cc-by"},
                ],
            }
        ]
    }
    source = make_source(
        tmp_path, max_observations=1, allowed_licenses=["cc-by-nc", "cc-by"]
    )

    records = source.retrieve("Mus musculus").sort_values("photo_index")

    assert records["id"].tolist() == [123, 123]
    assert records["photo_index"].tolist() == [0, 1]
    assert records["photo.id"].tolist() == [11, 12]
    assert records["photo.url"].tolist() == ["first", "second"]
    assert "photos" not in records.columns


def test_no_observations_give_a_readable_empty_frame(tmp_path, api):
    source = make_source(tmp_path, max_observations=8)

    records = source.retrieve("Mus musculus")

    assert len(api.requests) == 1
    assert records.empty
    assert list(records.columns) == PHOTO_COLUMNS + ["image_url", "image_file"]


@pytest.mark.parametrize(
    "error",
    [RuntimeError("permanent failure"), FileNotFoundError("disk failure")],
    ids=["api", "filesystem"],
)
def test_retrieval_failure_propagates(tmp_path, api, error):
    """Failures propagate after one request: the API session already retried."""
    api.errors = {"Mus musculus": error}
    source = make_source(tmp_path)

    with pytest.raises(type(error), match="failure"):
        source.retrieve("Mus musculus")


# --- image_url / image_file schema --------------------------------------------------


def test_image_url_rewrites_the_thumbnail_to_the_large_variant(tmp_path, api):
    api.observations = {"Mus musculus": [observation(1, ["cc-by-nc"])]}
    source = make_source(tmp_path)

    records = source.retrieve("Mus musculus")

    assert records["image_url"].tolist() == ["https://example.test/1/0/large.jpg"]


def test_image_file_names_each_photo_by_observation_and_index(tmp_path, api):
    api.observations = {"Mus musculus": [observation(123, ["cc-by-nc"] * 2)]}
    source = make_source(tmp_path)

    records = source.retrieve("Mus musculus").sort_values("photo_index")

    assert records["image_file"].tolist() == ["123_0.jpg", "123_1.jpg"]
