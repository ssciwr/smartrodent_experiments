"""LILA record selection against a fake LILA server.

Downloading images is `ImageAcquisition`'s responsibility, covered in
`test_acquisition.py`; this file only covers `LilaSource.retrieve`.
"""

import io
import json
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from smartrodent.acquisition.sources import LilaSource

TAXONOMY = {
    "ship rat": {
        "scientific_name": "rattus rattus",
        "species": "rattus rattus",
        "genus": "rattus",
    },
    "rat": {"scientific_name": "rattus", "genus": "rattus"},
    "cat": {
        "scientific_name": "felis catus",
        "species": "felis catus",
        "genus": "felis",
    },
    "empty": {"scientific_name": ""},
}


class FakeLila:
    """Fake LILA index, taxonomy and metadata zips; unknown paths 404.

    It answers a real local HTTP server, so downloads go through the retrying
    session. `errors` maps a path to a status, or to a list of statuses used one
    per request before the file is served.
    """

    def __init__(self, base_url):
        self.base_url = base_url
        self.index_url = f"{base_url}/lila/index.csv"
        self.taxonomy_url = f"{base_url}/lila/taxonomy.csv"
        self.files, self.errors, self.requested = {}, {}, []
        self.index, self.taxonomy = [], []

    def add(self, name, short, metadata, json_names=None):
        metadata_path = f"/lila/{short}.json.zip"
        self.index.append(
            {
                "name": name,
                "short_name": short,
                "image_base_url_gcp": f"{self.base_url}/bucket/{short}",
                "metadata_url_gcp": self.base_url + metadata_path,
            }
        )
        self.taxonomy += [
            {"dataset_name": name, "query": q, **r} for q, r in TAXONOMY.items()
        ]
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as zipped:
            for json_name in json_names or [f"{short}.json"]:
                zipped.writestr(json_name, json.dumps(metadata))
        self.files[metadata_path] = archive.getvalue()
        self.files["/lila/index.csv"] = (
            pd.DataFrame(self.index).to_csv(index=False).encode()
        )
        self.files["/lila/taxonomy.csv"] = (
            pd.DataFrame(self.taxonomy).to_csv(index=False).encode()
        )

    def respond(self, path):
        """Answer one request for `path` with its scripted error or its file."""
        self.requested.append(path)
        error = self.errors.get(path)
        if isinstance(error, list) and error:
            return error.pop(0), b""
        elif isinstance(error, int):
            return error, b""
        elif path in self.files:
            return 200, self.files[path]
        else:
            return 404, b""


def alpha_metadata():
    """a1-a2 ship rat (one sequence), a3 rat, a4 cat + ship rat, a5 empty."""

    def image(i, seq, cam):
        return {"id": i, "file_name": f"{cam}/{i}.jpg", "seq_id": seq}

    return {
        "categories": [
            {"id": 1, "name": "ship rat"},
            {"id": 2, "name": "rat"},
            {"id": 3, "name": "cat"},
            {"id": 4, "name": "empty"},
            {"id": 5, "name": "#ref!"},
        ],
        "images": [
            image("a1", "s1", "cam1"),
            image("a2", "s1", "cam1"),
            image("a3", "s2", "cam1"),
            image("a4", "s3", "cam2"),
            image("a5", "s4", "cam2"),
        ],
        "annotations": [
            {"image_id": "a1", "category_id": 1},
            {"image_id": "a2", "category_id": 1},
            {"image_id": "a3", "category_id": 2},
            {"image_id": "a4", "category_id": 3, "bbox": [1, 2, 3, 4]},
            {"image_id": "a4", "category_id": 1, "bbox": [5, 6, 7, 8]},
            {"image_id": "a5", "category_id": 4},
            {"image_id": "a5", "category_id": 5},
        ],
    }


def make(lila, root, datasets, classes, max_img_num=2500):
    return LilaSource(
        output_path=root / "lila",
        classes=classes,
        datasets=datasets,
        allowed_licenses=["cdla"],
        index_url=lila.index_url,
        taxonomy_url=lila.taxonomy_url,
        max_img_num=max_img_num,
        max_retries=2,
        backoff_factor=0,
    )


@pytest.fixture
def lila(http_server):
    server = FakeLila(http_server.base_url)
    http_server.respond = server.respond
    return server


@pytest.fixture
def alpha(tmp_path, lila):
    lila.add("Alpha Traps", "alpha", alpha_metadata())
    return make(
        lila,
        tmp_path,
        {"Alpha Traps": "cdla"},
        ["Rattus rattus", "Rattus", "Felis catus", "empty"],
    )


def test_most_specific_class_wins_and_multi_class_images_go_to_each(alpha):
    def ids(class_name):
        return {p.split("/")[1] for p in alpha.retrieve(class_name)["photo.id"]}

    assert ids("Rattus rattus") == {"a1", "a2", "a4"}
    assert ids("Rattus") == {"a3"}
    assert ids("Felis catus") == {"a4"}
    assert ids("empty") == {"a5"}
    cat = alpha.retrieve("Felis catus").iloc[0]
    rat = alpha.retrieve("Rattus rattus").set_index("photo.id").loc["Alpha Traps/a4"]
    assert json.loads(cat["bbox"]) == [[1, 2, 3, 4]]
    assert json.loads(rat["bbox"]) == [[5, 6, 7, 8]]
    assert cat["id"] == rat["id"] == "Alpha Traps/s3"


def test_genus_class_collects_species_labels_when_species_is_not_configured(
    tmp_path, lila
):
    lila.add("Alpha Traps", "alpha", alpha_metadata())
    source = make(lila, tmp_path, {"Alpha Traps": "cdla"}, ["Rattus", "Mus musculus"])

    assert len(source.retrieve("Rattus")) == 4
    assert source.retrieve("Mus musculus").empty


def test_disallowed_license_and_empty_datasets(tmp_path, lila):
    lila.add("Alpha Traps", "alpha", alpha_metadata())
    lila.add("Beta Traps", "beta", alpha_metadata())
    lila.add(
        "Gamma Traps", "gamma", {"categories": [], "images": [], "annotations": []}
    )
    source = make(
        lila,
        tmp_path,
        {"Alpha Traps": "cdla", "Beta Traps": "secret", "Gamma Traps": "cdla"},
        ["Rattus rattus"],
    )

    records = source.retrieve("Rattus rattus")

    assert set(records["dataset"]) == {"Alpha Traps"}
    assert "/lila/beta.json.zip" not in lila.requested


def test_metadata_is_fetched_once_per_dataset_regardless_of_classes_retrieved(
    alpha, lila
):
    """Retrieving every class must not re-parse the same metadata zip per class."""
    for class_name in alpha.classes:
        alpha.retrieve(class_name)

    assert lila.requested.count("/lila/alpha.json.zip") == 1


def test_close_closes_the_session(alpha):
    alpha.close()

    with pytest.raises(Exception):  # noqa: B017 - requests raises after close
        alpha.session.get("http://127.0.0.1:1")


def test_retrieve_rejects_a_name_outside_the_configured_classes(alpha):
    with pytest.raises(ValueError, match="Unconfigured Class"):
        alpha.retrieve("Unconfigured Class")


def test_image_url_and_image_file_columns_are_present(alpha):
    records = alpha.retrieve("Rattus rattus")

    assert records["image_url"].str.contains("/bucket/alpha/").all()
    assert records["image_file"].str.startswith("alpha_").all()


def test_unknown_configured_dataset_raises(tmp_path, alpha, lila):
    """The index has Alpha Traps, but not a dataset named only in the config."""
    with pytest.raises(KeyError):
        make(lila, tmp_path, {"Unknown Traps": "cdla"}, ["Rattus"]).retrieve("Rattus")


def test_metadata_zip_must_hold_one_json(tmp_path, lila):
    lila.add("Alpha Traps", "alpha", alpha_metadata(), json_names=["a.json", "b.json"])

    with pytest.raises(ValueError):
        make(lila, tmp_path, {"Alpha Traps": "cdla"}, ["Rattus"]).retrieve("Rattus")


def test_transient_server_errors_are_retried(alpha, lila):
    """A busy index does not abort a retrieval that would succeed on retry."""
    lila.errors["/lila/index.csv"] = [503]

    records = alpha.retrieve("Rattus")

    assert lila.requested.count("/lila/index.csv") == 2
    assert len(records) == 1


def sequences(sizes):
    """One ship-rat image per frame, in sequences of the given sizes."""
    images = [
        {"id": f"{s}_{f}", "file_name": f"{s}_{f}.jpg", "seq_id": f"s{s}"}
        for s, size in enumerate(sizes)
        for f in range(size)
    ]
    return {
        "categories": [{"id": 1, "name": "ship rat"}],
        "images": images,
        "annotations": [{"image_id": i["id"], "category_id": 1} for i in images],
    }


@settings(max_examples=40, deadline=None)
@given(
    st.lists(st.integers(1, 6), min_size=1, max_size=8),
    st.lists(st.integers(1, 6), min_size=1, max_size=8),
    st.integers(1, 20),
)
def test_cap_applies_per_class_and_dataset_with_whole_sequences(
    module_http_server, alpha_sizes, beta_sizes, cap
):
    server = FakeLila(module_http_server.base_url)
    module_http_server.respond = server.respond
    server.add("Alpha Traps", "alpha", sequences(alpha_sizes))
    server.add("Beta Traps", "beta", sequences(beta_sizes))
    with TemporaryDirectory() as directory:
        source = make(
            server,
            Path(directory),
            {"Alpha Traps": "cdla", "Beta Traps": "cdla"},
            ["Rattus rattus"],
            max_img_num=cap,
        )
        rows = source.retrieve("Rattus rattus")

    for name, sizes in (("Alpha Traps", alpha_sizes), ("Beta Traps", beta_sizes)):
        taken = rows[rows["dataset"] == name].groupby("id").size()
        assert taken.sum() == min(cap, sum(sizes))
        # Whole sequences are taken; only the last one may be cut.
        assert (
            sum(
                taken[f"{name}/s{s}"] < size
                for s, size in enumerate(sizes)
                if f"{name}/s{s}" in taken
            )
            <= 1
        )
