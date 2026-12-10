"""Oversample training rows in already split per-species metadata."""

import os
import shutil
from pathlib import Path

import pandas as pd
import yaml

from smartrodent.curation import oversampling


def sample_records(config_path: Path) -> None:
    """Oversample training records and save metadata, config, and rule snapshots.

    Copy this config and the configured oversampling rule's source into the
    output root before sampling. Reruns replace both snapshots.

    Args:
        config_path: YAML file containing sampler paths and settings.
    """
    # Imported here, not at module level, so a test's monkeypatch of
    # dataset_splitting.TrainingDatasetSampler is picked up on every call.
    from smartrodent.curation.dataset_splitting import TrainingDatasetSampler

    document = yaml.safe_load(config_path.read_text())
    input_root = Path(document["paths"]["training_dataset_sampler_input"])
    dataset_root = input_root.resolve().parent
    output_root = Path(document["paths"]["training_dataset_sampler_output"])
    output_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, output_root / config_path.name)
    rule_source = Path(oversampling.__file__).resolve()
    shutil.copy2(rule_source, output_root / rule_source.name)
    records_by_species = {
        records_path.parent.name: pd.read_csv(records_path)
        for records_path in input_root.glob("*/records.csv")
    }
    sampled_records = TrainingDatasetSampler.from_yaml(config_path).sample(
        records_by_species
    )

    for species, frame in sampled_records.items():
        output_path = output_root / species / "records.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if "image_path" in frame.columns:
            # na_action="ignore" preserves missing paths without warnings;
            # metadata sampling does not validate image availability.
            frame["image_path"] = frame["image_path"].map(
                lambda path: os.path.relpath(
                    (dataset_root / path).resolve(), dataset_root
                ),
                na_action="ignore",
            )
        frame.to_csv(output_path, index=False)
