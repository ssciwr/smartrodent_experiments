"""`snapshot_config` copies a YAML configuration into its output directory (A2)."""

from smartrodent.core.config.output_checks import snapshot_config


def test_snapshot_config_copies_the_file_by_name(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("key: value\n")
    output_path = tmp_path / "output"
    output_path.mkdir()

    snapshot_config(config_path, output_path)

    assert (output_path / "config.yaml").read_text() == "key: value\n"


def test_snapshot_config_does_not_fail_when_the_file_already_lives_there(tmp_path):
    output_path = tmp_path / "output"
    output_path.mkdir()
    config_path = output_path / "config.yaml"
    config_path.write_text("key: value\n")

    snapshot_config(config_path, output_path)

    assert config_path.read_text() == "key: value\n"
