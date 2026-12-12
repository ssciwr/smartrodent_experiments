"""Entry-point behavior of the `filter` CLI command."""

import pandas as pd
import pytest
import yaml
from bundle_test_support import write_stage_config, write_stage_records
from cli_test_support import invoke
from vlm_test_support import ANSWER_SCHEMA, ScriptedBackend, answer

from smartrodent.curation import filtering
from smartrodent.curation.vlm_filter import VLMFilter


def test_filter_rejects_a_missing_input_root(tmp_path):
    config = tmp_path / "filter.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "input_root": str(tmp_path / "missing"),
                    "output_root": str(tmp_path / "output"),
                },
                "filter": {},
            }
        )
    )

    with pytest.raises(FileNotFoundError, match="Input root does not exist"):
        invoke("filter", config)


@pytest.mark.parametrize("absolute_input", [False, True])
def test_filter_reads_from_shared_root_and_preserves_paths_for_all_species(
    bundle, tmp_path, monkeypatch, absolute_input
):
    """Inference can read originals without persisting machine-specific paths."""
    dataset_root, records_by_species = bundle
    input_root = dataset_root / "inaturalist"
    output_root = dataset_root / "stage1_filtered"
    input_records = {
        species: records.copy() for species, records in records_by_species.items()
    }
    if absolute_input:
        for records in input_records.values():
            records["image_path"] = records["image_path"].map(
                lambda path: str(dataset_root / path)
            )
    write_stage_records(input_root, input_records)
    snapshots = {
        species: (input_root / species / "records.csv").read_bytes()
        for species in records_by_species
    }
    backend = ScriptedBackend(lambda path: answer("kept", review=True))
    vlm_filter = VLMFilter(
        prompt="animal? {answer_schema}",
        system_prompt="",
        answer_schema=ANSWER_SCHEMA,
        taskname="animal",
        backend=backend,
    )
    monkeypatch.setattr(VLMFilter, "from_yaml", lambda _path: vlm_filter)
    config = write_stage_config(
        tmp_path / "filter.yaml",
        {
            "paths": {"input_root": str(input_root), "output_root": str(output_root)},
            "species": ["Mus musculus"],
            "filter": {},
        },
    )

    result = invoke("filter", config)

    assert result.exit_code == 0
    assert backend.image_paths == [
        dataset_root / path for path in records_by_species["Mus musculus"]["image_path"]
    ]
    for species, original in records_by_species.items():
        actual = pd.read_csv(output_root / species / "records.csv")
        assert actual["image_path"].tolist() == original["image_path"].tolist()
        assert (input_root / species / "records.csv").read_bytes() == snapshots[species]
    filtered = pd.read_csv(output_root / "Mus musculus" / "records.csv")
    assert filtered["kept_animal"].all()
    assert filtered["vlm_animal_needs_human_review"].all()
    # Bypassed species are not filtered: no label applies and no answer exists.
    bypassed = pd.read_csv(output_root / "Sorex araneus" / "records.csv")
    assert not bypassed[["kept_animal", "rejected_animal"]].any(axis=None)
    assert (
        bypassed[["vlm_animal_needs_human_review", "vlm_animal_evidence"]]
        .isna()
        .all(axis=None)
    )


def test_a_species_already_filtered_is_skipped_on_rerun(bundle, tmp_path, monkeypatch):
    """B4 resume: a species whose output already exists is not sent to the backend."""
    dataset_root, records_by_species = bundle
    input_root = dataset_root / "inaturalist"
    output_root = dataset_root / "stage1_filtered"
    write_stage_records(input_root, records_by_species)
    write_stage_records(
        output_root, {"Mus musculus": records_by_species["Mus musculus"]}
    )
    previous_output = (output_root / "Mus musculus" / "records.csv").read_bytes()

    backend = ScriptedBackend(lambda path: answer("kept"))
    vlm_filter = VLMFilter(
        prompt="animal? {answer_schema}",
        system_prompt="",
        answer_schema=ANSWER_SCHEMA,
        taskname="animal",
        backend=backend,
    )
    monkeypatch.setattr(VLMFilter, "from_yaml", lambda _path: vlm_filter)
    config = write_stage_config(
        tmp_path / "filter.yaml",
        {
            "paths": {"input_root": str(input_root), "output_root": str(output_root)},
            "filter": {},
        },
    )

    result = invoke("filter", config)

    assert result.exit_code == 0
    assert backend.image_paths == [
        dataset_root / path
        for path in records_by_species["Sorex araneus"]["image_path"]
    ]
    assert (
        output_root / "Mus musculus" / "records.csv"
    ).read_bytes() == previous_output


def test_an_earlier_species_is_written_before_a_later_species_fails(
    bundle, tmp_path, monkeypatch
):
    """B4: a later species' backend failure must not lose an earlier species' output."""
    dataset_root, records_by_species = bundle
    input_root = dataset_root / "inaturalist"
    output_root = dataset_root / "stage1_filtered"
    write_stage_records(input_root, records_by_species)

    def fail_for_shrews(path):
        if "Sorex araneus" in path.parts:
            raise RuntimeError("inference failed")
        return answer("kept")

    backend = ScriptedBackend(fail_for_shrews)
    vlm_filter = VLMFilter(
        prompt="animal? {answer_schema}",
        system_prompt="",
        answer_schema=ANSWER_SCHEMA,
        taskname="animal",
        backend=backend,
    )
    monkeypatch.setattr(VLMFilter, "from_yaml", lambda _path: vlm_filter)
    config = write_stage_config(
        tmp_path / "filter.yaml",
        {
            "paths": {"input_root": str(input_root), "output_root": str(output_root)},
            "filter": {},
        },
    )

    with pytest.raises(RuntimeError, match="inference failed"):
        invoke("filter", config)

    filtered = pd.read_csv(output_root / "Mus musculus" / "records.csv")
    assert filtered["kept_animal"].all()
    assert not (output_root / "Sorex araneus" / "records.csv").exists()


def test_write_failure_does_not_leave_a_partial_output_file(
    bundle, tmp_path, monkeypatch
):
    """B4: a species write failure removes any partial file instead of leaving it."""
    dataset_root, records_by_species = bundle
    input_root = dataset_root / "inaturalist"
    output_root = dataset_root / "stage1_filtered"
    write_stage_records(input_root, records_by_species)

    backend = ScriptedBackend(lambda path: answer("kept"))
    vlm_filter = VLMFilter(
        prompt="animal? {answer_schema}",
        system_prompt="",
        answer_schema=ANSWER_SCHEMA,
        taskname="animal",
        backend=backend,
    )
    monkeypatch.setattr(VLMFilter, "from_yaml", lambda _path: vlm_filter)

    original_write = filtering.records.write

    def failing_write(frame, path):
        original_write(frame, path)  # Create the file, simulating a partial write.
        raise OSError("disk full")

    monkeypatch.setattr(filtering.records, "write", failing_write)
    config = write_stage_config(
        tmp_path / "filter.yaml",
        {
            "paths": {"input_root": str(input_root), "output_root": str(output_root)},
            "filter": {},
        },
    )

    with pytest.raises(OSError, match="disk full"):
        invoke("filter", config)

    assert not (output_root / "Mus musculus" / "records.csv").exists()
