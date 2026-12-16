from cli_test_support import invoke


def main(config_path):
    """Run the `reconcile` command, letting exceptions propagate like a direct call."""
    return invoke("reconcile", config_path)


def test_reconcile_copies_the_supplied_config_into_the_output_directory(
    tmp_path, reconciliation
):
    """The command keeps the configuration of a run next to its results."""
    config, _ = reconciliation

    main(config)

    assert (tmp_path / "corrected" / config.name).read_bytes() == config.read_bytes()


def test_reconcile_does_not_copy_a_config_already_in_the_output_directory(
    tmp_path, reconciliation
):
    """Rerunning from the snapshotted config in place must not fail or no-op oddly."""
    config, _ = reconciliation
    output_root = tmp_path / "corrected"
    in_place_config = output_root / config.name
    in_place_config.write_bytes(config.read_bytes())

    main(in_place_config)

    assert in_place_config.read_bytes() == config.read_bytes()
