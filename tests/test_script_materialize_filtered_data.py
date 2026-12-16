import pytest
from cli_test_support import invoke
from curation_test_support import prepare_materialization, write_materialize_config


def main(config_path):
    """Run the `materialize` command, letting exceptions propagate like a direct call."""
    return invoke("materialize", config_path)


def test_invalid_input_directory_is_rejected_by_the_command(tmp_path):
    with pytest.raises(NotADirectoryError):
        main(write_materialize_config(tmp_path / "missing"))


def test_config_relative_input_dir_uses_working_directory(tmp_path, monkeypatch):
    csv_path, _, _ = prepare_materialization(tmp_path)
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "materialize.yaml"
    config_path.write_text(
        "input_dir: filtered\noutput_directory: materialized\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    main(config_path)
    assert (tmp_path / "materialized" / "kept" / "mouse" / csv_path.name).is_file()
    assert (
        tmp_path / "materialized" / config_path.name
    ).read_bytes() == config_path.read_bytes()


def test_missing_config_fails_before_running(tmp_path):
    """A nonexistent config path is rejected by the CLI itself, before main() runs."""
    config_path = tmp_path / "materialize.yaml"
    result = main(config_path)
    assert result.exit_code != 0
    assert "does not exist" in result.output


def test_explicit_output_directory_and_exact_config_copy(tmp_path):
    csv_path, _, _ = prepare_materialization(tmp_path)
    output = tmp_path / "results" / "materialized"
    config_path = write_materialize_config(csv_path.parent.parent, output)
    # Comments and formatting must survive the snapshot, not just YAML values.
    with config_path.open("a", encoding="utf-8") as config_file:
        config_file.write("# configuration used for this run\n")
    original_config = config_path.read_bytes()
    main(config_path)
    assert (output / config_path.name).read_bytes() == original_config
    assert not (output / config_path.name).is_symlink()
    main(config_path)
    assert (output / config_path.name).read_bytes() == original_config


@pytest.mark.parametrize("conflict", ["different_config", "directory", "symlink"])
def test_config_snapshot_conflicts_are_not_overwritten(tmp_path, conflict):
    csv_path, _, _ = prepare_materialization(tmp_path)
    output = tmp_path / "results"
    output.mkdir()
    config_path = write_materialize_config(csv_path.parent.parent, output)
    snapshot = output / config_path.name
    if conflict == "different_config":
        snapshot.write_bytes(b"previous config")
    elif conflict == "directory":
        snapshot.mkdir()
    else:
        snapshot.symlink_to(tmp_path / "missing_config.yaml")
    with pytest.raises(FileExistsError, match="Conflicting output config"):
        main(config_path)
    assert not (output / "kept").exists()
    if conflict == "different_config":
        assert snapshot.read_bytes() == b"previous config"
    elif conflict == "directory":
        assert snapshot.is_dir()
    else:
        assert snapshot.is_symlink()
        assert not snapshot.exists()
