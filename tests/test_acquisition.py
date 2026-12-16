"""`ImageDownloader` and `ImageAcquisition` behavior, independent of any record source."""

import logging
import shutil
from pathlib import Path

import pandas as pd
import pytest
import requests
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from smartrodent.acquisition import configuration
from smartrodent.acquisition.acquisition import ImageAcquisition
from smartrodent.acquisition.configuration import AcquisitionPlan
from smartrodent.acquisition.downloader import ImageDownloader
from smartrodent.acquisition.http_session import retrying_session
from smartrodent.acquisition.sources import InaturalistSource, LilaSource


class FakeSource:
    """A `RecordSource` double returning preset records for configured names."""

    def __init__(self, records_by_name):
        self.records_by_name = dict(records_by_name)
        self.retrieved = []

    def retrieve(self, name):
        self.retrieved.append(name)
        return self.records_by_name[name]

    def close(self):
        pass


def records(output_path, name):
    return pd.read_csv(output_path / name / "records.csv")


def save_records(output_path, name, frame):
    path = output_path / name / "records.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


# --- ImageDownloader -----------------------------------------------------------------


def make_downloader(**kwargs):
    options = {"timeout": 5}
    options.update(kwargs)
    return ImageDownloader(retrying_session(max_retries=2, backoff_factor=0), **options)


def test_existing_file_is_reused_without_a_request(tmp_path, http_server):
    path = tmp_path / "image.jpg"
    path.write_bytes(b"existing")
    downloader = make_downloader()

    assert downloader.download(http_server.url("/image.jpg"), path) is True

    assert path.read_bytes() == b"existing"
    assert http_server.requested == []


def test_missing_file_is_downloaded_and_leaves_no_temporary_file(tmp_path, http_server):
    http_server.serve("/image.jpg", (200, b"new bytes"))
    path = tmp_path / "image.jpg"
    downloader = make_downloader()

    assert downloader.download(http_server.url("/image.jpg"), path) is True

    assert path.read_bytes() == b"new bytes"
    assert not path.with_name(f"{path.name}.part").exists()


def test_a_truncated_write_leaves_no_file_at_the_destination(
    tmp_path, http_server, monkeypatch
):
    """B7: a run killed mid-write must not leave a partial file a later run accepts."""
    http_server.serve("/image.jpg", (200, b"complete bytes"))
    path = tmp_path / "image.jpg"
    downloader = make_downloader()
    real_write_bytes = Path.write_bytes

    def truncated_write(self, data):
        # Simulate a process killed partway through: some bytes land on disk,
        # then the write (or the process) fails before it finishes.
        real_write_bytes(self, data[: len(data) // 2])
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_bytes", truncated_write)

    with pytest.raises(OSError, match="disk full"):
        downloader.download(http_server.url("/image.jpg"), path)

    assert not path.exists()


@pytest.mark.parametrize("status", [404, 410])
def test_permanently_missing_images_are_skipped_not_raised(
    tmp_path, http_server, status, caplog
):
    http_server.serve("/gone.jpg", (status, b""))
    path = tmp_path / "gone.jpg"
    downloader = make_downloader()

    with caplog.at_level(logging.INFO):
        assert downloader.download(http_server.url("/gone.jpg"), path) is False

    assert not path.exists()
    assert "gone.jpg" in caplog.text


def test_other_error_statuses_raise(tmp_path, http_server):
    http_server.serve("/image.jpg", (503, b""), (503, b""), (503, b""))
    downloader = make_downloader()

    with pytest.raises(requests.HTTPError):
        downloader.download(http_server.url("/image.jpg"), tmp_path / "image.jpg")


def test_transient_failures_are_retried_within_the_budget(tmp_path, http_server):
    http_server.serve("/image.jpg", (503, b""), (200, b"recovered"))
    path = tmp_path / "image.jpg"
    downloader = make_downloader()

    assert downloader.download(http_server.url("/image.jpg"), path) is True

    assert path.read_bytes() == b"recovered"
    assert len(http_server.requested) == 2


def test_close_closes_the_underlying_session():
    session = retrying_session(max_retries=1, backoff_factor=0)
    downloader = ImageDownloader(session)

    downloader.close()

    with pytest.raises(Exception):  # noqa: B017 - requests raises after close
        session.get("http://127.0.0.1:1")


# --- ImageAcquisition: records before images ------------------------------------------


def test_retrieve_records_calls_the_source_only_for_missing_names(tmp_path):
    source = FakeSource(
        {
            "mouse": pd.DataFrame({"image_url": [], "image_file": []}),
            "shrew": pd.DataFrame({"image_url": [], "image_file": []}),
        }
    )
    save_records(tmp_path, "shrew", pd.DataFrame({"image_url": [], "image_file": []}))
    acquisition = ImageAcquisition(
        tmp_path, ["mouse", "shrew"], source, make_downloader()
    )

    acquisition.retrieve_records()

    assert source.retrieved == ["mouse"]
    assert (tmp_path / "mouse" / "records.csv").is_file()


def test_download_saves_all_records_before_any_image(tmp_path, http_server):
    http_server.serve("/a.jpg", (200, b"a"))
    http_server.serve("/b.jpg", (200, b"b"))
    output_path = tmp_path / "dataset"
    source = FakeSource(
        {
            "mouse": pd.DataFrame(
                {"image_url": [http_server.url("/a.jpg")], "image_file": ["a.jpg"]}
            ),
            "shrew": pd.DataFrame(
                {"image_url": [http_server.url("/b.jpg")], "image_file": ["b.jpg"]}
            ),
        }
    )
    acquisition = ImageAcquisition(
        output_path, ["mouse", "shrew"], source, make_downloader()
    )

    def respond(path):
        for name in acquisition.names:
            assert (output_path / name / "records.csv").is_file()
        return 200, path.encode()

    http_server.respond = respond

    acquisition.download()

    assert records(output_path, "mouse")["image_path"].tolist() == [
        "dataset/mouse/imgs/a.jpg"
    ]
    assert records(output_path, "shrew")["image_path"].tolist() == [
        "dataset/shrew/imgs/b.jpg"
    ]


def test_download_closes_the_downloader_even_on_failure(tmp_path):
    class FailingSource:
        def retrieve(self, name):
            raise requests.HTTPError("permanent failure")

        def close(self):
            pass

    closed = []

    class TrackingDownloader(ImageDownloader):
        def close(self):
            closed.append(True)
            super().close()

    downloader = TrackingDownloader(retrying_session(1, 0))
    acquisition = ImageAcquisition(tmp_path, ["mouse"], FailingSource(), downloader)

    with pytest.raises(requests.HTTPError, match="failure"):
        acquisition.download()

    assert closed == [True]


def test_download_closes_the_source_even_on_failure(tmp_path):
    closed = []

    class TrackingSource:
        def retrieve(self, name):
            raise requests.HTTPError("permanent failure")

        def close(self):
            closed.append(True)

    acquisition = ImageAcquisition(
        tmp_path, ["mouse"], TrackingSource(), make_downloader()
    )

    with pytest.raises(requests.HTTPError, match="failure"):
        acquisition.download()

    assert closed == [True]


def test_download_closes_the_source_on_success(tmp_path, http_server):
    http_server.serve("/a.jpg", (200, b"a"))
    closed = []

    class TrackingSource(FakeSource):
        def close(self):
            closed.append(True)

    source = TrackingSource(
        {
            "mouse": pd.DataFrame(
                {"image_url": [http_server.url("/a.jpg")], "image_file": ["a.jpg"]}
            )
        }
    )
    acquisition = ImageAcquisition(tmp_path, ["mouse"], source, make_downloader())

    acquisition.download()

    assert closed == [True]


# --- ImageAcquisition: image downloads ------------------------------------------------


def test_missing_records_file_fails_clearly(tmp_path):
    acquisition = ImageAcquisition(
        tmp_path, ["mouse"], FakeSource({}), make_downloader()
    )

    with pytest.raises(
        FileNotFoundError, match="Missing records for mouse.*retrieve_records"
    ):
        acquisition.download_images()


def test_records_without_required_columns_fail_explicitly(tmp_path):
    save_records(tmp_path, "mouse", pd.DataFrame({"id": [1]}))
    acquisition = ImageAcquisition(
        tmp_path, ["mouse"], FakeSource({}), make_downloader()
    )

    with pytest.raises(KeyError, match="image_url"):
        acquisition.download_images()


def test_empty_records_are_accepted_and_gain_an_image_path_column(tmp_path):
    save_records(tmp_path, "mouse", pd.DataFrame(columns=["image_url", "image_file"]))
    acquisition = ImageAcquisition(
        tmp_path, ["mouse"], FakeSource({}), make_downloader()
    )

    acquisition.download_images()

    assert list(records(tmp_path, "mouse").columns) == [
        "image_url",
        "image_file",
        "image_path",
    ]
    assert records(tmp_path, "mouse").empty


def test_permanently_missing_images_drop_their_rows(tmp_path, http_server):
    http_server.serve("/kept.jpg", (200, b"kept"))
    http_server.serve("/gone.jpg", (404, b""))
    output_path = tmp_path / "dataset"
    save_records(
        output_path,
        "mouse",
        pd.DataFrame(
            {
                "image_url": [
                    http_server.url("/kept.jpg"),
                    http_server.url("/gone.jpg"),
                ],
                "image_file": ["kept.jpg", "gone.jpg"],
            }
        ),
    )
    acquisition = ImageAcquisition(
        output_path, ["mouse"], FakeSource({}), make_downloader()
    )

    acquisition.download_images()

    saved = records(output_path, "mouse")
    assert saved["image_file"].tolist() == ["kept.jpg"]
    assert saved["image_path"].tolist() == ["dataset/mouse/imgs/kept.jpg"]


def test_rows_without_a_usable_url_or_file_are_dropped(tmp_path):
    save_records(
        tmp_path,
        "mouse",
        pd.DataFrame(
            {
                "image_url": [None, "https://example.test/x.jpg", ""],
                "image_file": ["a.jpg", None, "c.jpg"],
            }
        ),
    )
    acquisition = ImageAcquisition(
        tmp_path, ["mouse"], FakeSource({}), make_downloader()
    )

    acquisition.download_images()

    assert records(tmp_path, "mouse").empty


def test_existing_images_are_kept_and_not_requested_again(tmp_path, http_server):
    output_path = tmp_path / "dataset"
    images_path = output_path / "mouse" / "imgs"
    images_path.mkdir(parents=True)
    (images_path / "a.jpg").write_bytes(b"already there")
    save_records(
        output_path,
        "mouse",
        pd.DataFrame(
            {"image_url": [http_server.url("/a.jpg")], "image_file": ["a.jpg"]}
        ),
    )
    acquisition = ImageAcquisition(
        output_path, ["mouse"], FakeSource({}), make_downloader()
    )

    acquisition.download_images()

    assert http_server.requested == []
    assert records(output_path, "mouse")["image_path"].tolist() == [
        "dataset/mouse/imgs/a.jpg"
    ]


def test_image_paths_stay_relative_to_the_shared_root_and_resume_after_move(
    tmp_path, http_server
):
    """A moved tree resumes without re-downloading (image_path is portable)."""
    http_server.serve("/a.jpg", (200, b"a"))
    output_path = tmp_path / "dataset"
    save_records(
        output_path,
        "mouse",
        pd.DataFrame(
            {"image_url": [http_server.url("/a.jpg")], "image_file": ["a.jpg"]}
        ),
    )
    acquisition = ImageAcquisition(
        output_path, ["mouse"], FakeSource({}), make_downloader()
    )
    acquisition.download_images()
    assert records(output_path, "mouse")["image_path"].tolist() == [
        "dataset/mouse/imgs/a.jpg"
    ]

    moved = tmp_path.parent / f"moved_{tmp_path.name}"
    shutil.move(tmp_path, moved)
    moved_output = moved / "dataset"
    http_server.requested.clear()
    ImageAcquisition(
        moved_output, ["mouse"], FakeSource({}), make_downloader()
    ).download_images()

    assert http_server.requested == []
    assert all(
        (moved_output.parent / p).is_file()
        for p in records(moved_output, "mouse")["image_path"]
    )


# --- logging ---------------------------------------------------------------------------


def test_acquisition_logs_through_the_package_logger_without_own_handlers(
    tmp_path, caplog
):
    acquisitions = [
        ImageAcquisition(
            tmp_path / f"root_{i}", ["mouse"], FakeSource({}), make_downloader()
        )
        for i in range(2)
    ]

    with caplog.at_level(logging.INFO):
        acquisitions[1].logger.info("probe message")

    assert caplog.messages.count("probe message") == 1
    assert all(acquisition.logger.handlers == [] for acquisition in acquisitions)


# --- property: records.csv matches what is actually on disk ---------------------------


class OutcomeDownloader:
    """A fake downloader whose availability per file is fixed in advance."""

    def __init__(self, permanently_missing):
        self.permanently_missing = set(permanently_missing)

    def download(self, url, path):
        if path.is_file():
            return True
        if path.name in self.permanently_missing:
            return False
        path.write_bytes(b"data")
        return True

    def close(self):
        pass


@settings(max_examples=50, deadline=None)
@given(st.lists(st.sampled_from(["present", "missing", "withheld"]), max_size=8))
def test_records_csv_lists_exactly_the_files_on_disk(tmp_path_factory, outcomes):
    tmp_path = tmp_path_factory.mktemp("acquisition")
    files = [f"img_{index}.jpg" for index in range(len(outcomes))]
    class_path = tmp_path / "mouse"
    images_path = class_path / "imgs"
    images_path.mkdir(parents=True)
    permanently_missing = set()
    for file, outcome in zip(files, outcomes):
        if outcome == "present":
            (images_path / file).write_bytes(b"existing")
        elif outcome == "withheld":
            permanently_missing.add(file)
    frame = pd.DataFrame(
        {
            "image_url": [f"https://example.test/{file}" for file in files],
            "image_file": files,
        }
    )
    frame.to_csv(class_path / "records.csv", index=False)
    acquisition = ImageAcquisition(
        tmp_path, ["mouse"], FakeSource({}), OutcomeDownloader(permanently_missing)
    )

    acquisition.download_images()

    saved = records(tmp_path, "mouse")
    saved_files = {Path(path).name for path in saved["image_path"]}
    disk_files = {path.name for path in images_path.iterdir()}
    assert saved_files == disk_files
    assert len(saved) == len(disk_files)


# --- configuration: the source block (D11) ---------------------------------------------


def write_plan(tmp_path, source, **overrides):
    config_path = tmp_path / "acquisition.yaml"
    document = {
        "output_path": str(tmp_path / "dataset"),
        "names": ["Mus musculus"],
        "source": source,
    }
    document.update(overrides)
    config_path.write_text(yaml.safe_dump(document))
    return config_path


def test_configured_source_builds_from_a_bare_name(tmp_path):
    config_path = write_plan(
        tmp_path, {"name": "InaturalistSource", "parameters": {"years": [2022]}}
    )

    acquisition = AcquisitionPlan.from_yaml(config_path).build()

    assert isinstance(acquisition.source, InaturalistSource)
    assert acquisition.source.years == [2022]


def test_configured_source_builds_from_a_module_attr_path(tmp_path):
    config_path = write_plan(
        tmp_path,
        {
            "name": "smartrodent.acquisition.sources:LilaSource",
            "parameters": {
                "classes": ["Mus musculus"],
                "datasets": {"Alpha Traps": "cdla"},
                "allowed_licenses": ["cdla"],
                "index_url": "https://lila.test/index.csv",
                "taxonomy_url": "https://lila.test/taxonomy.csv",
            },
        },
    )

    acquisition = AcquisitionPlan.from_yaml(config_path).build()

    assert isinstance(acquisition.source, LilaSource)


def test_configured_source_rejects_a_name_defined_only_in_the_configuration_module(
    tmp_path, monkeypatch
):
    """Bare names resolve in `sources`, not in the `configuration` module (D11)."""

    class LocalSource:
        def retrieve(self, name):
            return pd.DataFrame({"image_url": [], "image_file": []})

    monkeypatch.setattr(configuration, "LocalSource", LocalSource, raising=False)
    config_path = write_plan(tmp_path, {"name": "LocalSource"})

    with pytest.raises(ValueError, match="LocalSource"):
        AcquisitionPlan.from_yaml(config_path).build()


def test_source_receives_output_path_automatically(tmp_path):
    """`output_path` is supplied by the plan, not written into `source.parameters`."""
    config_path = write_plan(
        tmp_path, {"name": "InaturalistSource", "parameters": {"years": [2022]}}
    )

    acquisition = AcquisitionPlan.from_yaml(config_path).build()

    assert acquisition.source.cache_file.parent == (tmp_path / "dataset").parent
