"""Annotate per-species metadata records using a configured VLM filter."""

import shutil
from pathlib import Path

import pandas as pd
import yaml

from smartrodent.core import records


def filter_records(config_path: Path) -> None:
    """Filter records using shared-root image paths and write portable CSVs.

    Image paths are relative to the parent of input_root. Absolute paths are
    used only while the backend reads originals, never in the output records.
    Each species is written as soon as it finishes; a species whose output
    already exists (e.g. from an interrupted earlier run) is skipped, so a
    rerun resumes instead of repeating already-filtered species (B4).

    Args:
        config_path: YAML file with ``paths`` (input/output roots), an optional
            ``species`` selection, and the ``filter`` section read by ``VLMFilter``.

    Raises:
        FileNotFoundError: The input root does not exist.
    """
    # Imported here, not at module level, so a test's monkeypatch of
    # vlm_filter.VLMFilter is picked up on every call.
    from smartrodent.curation.vlm_filter import VLMFilter

    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    input_root = Path(document["paths"]["input_root"]).resolve()
    output_root = Path(document["paths"]["output_root"]).resolve()
    dataset_root = input_root.parent
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input root does not exist: {input_root}")

    output_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, output_root / config_path.name)
    selected_species = document.get("species")
    # Species outside the selection bypass the filter but are still written out.
    records_by_species, other_records = {}, {}
    for records_path in records.discover(input_root):
        species = records_path.parent.name
        if (output_root / species / "records.csv").is_file():
            continue  # Already filtered in an earlier, interrupted run (B4).
        if selected_species is None or species in selected_species:
            records_by_species[species] = records.read(records_path)
        else:
            other_records[species] = records.read(records_path)

    # Resolve only at the inference boundary; the CSV anchor stays the same for
    # every stage, including species that bypass this filtering task. strict=False
    # and na_action="ignore" keep missing paths intact so VLMFilter can report
    # invalid records, rather than path conversion raising a type error first.
    for species, frame in records_by_species.items():
        records_by_species[species] = records.anchor(
            frame, dataset_root, strict=False, na_action="ignore"
        )

    def _write_filtered(species: str, frame: pd.DataFrame) -> None:
        # na_action="ignore" preserves missing values; conversion itself neither
        # validates them nor emits warnings. Removes a partial file if writing
        # fails, so resume never mistakes it for an already-done species (B4).
        output_path = output_root / species / "records.csv"
        frame = records.relativize(frame, dataset_root, na_action="ignore")
        try:
            records.write(frame, output_path)
        except Exception:
            output_path.unlink(missing_ok=True)
            raise

    vlm_filter = VLMFilter.from_yaml(config_path)
    vlm_filter.filter_data(records_by_species, on_species=_write_filtered)

    # Bypassed species are not filtered: no label applies and no answer exists.
    for species, frame in other_records.items():
        for column in vlm_filter.label_columns.values():
            frame[column] = False
        for column in vlm_filter.answer_columns.values():
            frame[column] = pd.NA
        # Bypassed species are not validated by VLMFilter; strict=False and
        # na_action="ignore" deliberately preserve missing paths without
        # warnings or dropping rows.
        _write_filtered(
            species,
            records.anchor(frame, dataset_root, strict=False, na_action="ignore"),
        )
