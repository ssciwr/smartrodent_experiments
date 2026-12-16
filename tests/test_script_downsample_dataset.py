"""The `downsample` command: its report and the copy of its configuration."""

import pytest
import yaml
from cli_test_support import invoke
from curation_test_support import write_species_records


def test_downsample_reports_the_kept_counts_and_copies_the_config(tmp_path):
    write_species_records(tmp_path, "Rattus rattus", 50)
    write_species_records(tmp_path, "Mus musculus", 5)
    config_path = tmp_path / "downsample.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "input_dir": str(tmp_path / "input"),
                "output_directory": str(tmp_path / "output"),
                "max_images_per_class": 10,
            }
        )
    )

    result = invoke("downsample", config_path)

    assert result.exit_code == 0
    assert "Rattus rattus: kept 10 of 50" in result.output
    assert "Mus musculus: kept 5 of 5" in result.output
    assert (
        tmp_path / "output" / config_path.name
    ).read_bytes() == config_path.read_bytes()


def test_a_failed_downsample_leaves_no_output_behind(tmp_path):
    write_species_records(tmp_path, "Rattus rattus", 50)
    (tmp_path / "input" / "Mus musculus").mkdir()
    config_path = tmp_path / "downsample.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "input_dir": str(tmp_path / "input"),
                "output_directory": str(tmp_path / "output"),
                "max_images_per_class": 10,
            }
        )
    )

    with pytest.raises(FileNotFoundError, match="Mus musculus"):
        invoke("downsample", config_path)

    assert not (tmp_path / "output").exists()
