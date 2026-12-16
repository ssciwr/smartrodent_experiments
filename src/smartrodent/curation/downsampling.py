"""Cap the number of image records per species by random downsampling."""

from smartrodent.core import records
from smartrodent.curation.configuration import DownsamplingConfiguration


def downsample(configuration: DownsamplingConfiguration) -> dict[str, tuple[int, int]]:
    """Keep at most ``max_images_per_class`` random rows of each species' records.csv.

    Species with fewer rows keep all of them. Images are not copied.

    Args:
        configuration: Validated downsampling settings.

    Returns:
        Mapping of species name to ``(kept, original)`` row counts.

    Raises:
        FileNotFoundError: The input directory does not exist, or a species
            directory has no records.csv. Nothing is written in that case.
        ValueError: The input directory holds no species directory.
    """
    species_dirs = sorted(
        path for path in configuration.input_dir.iterdir() if path.is_dir()
    )
    if not species_dirs:
        raise ValueError(f"{configuration.input_dir}: no species directories found")
    # Checked up front, not while sampling, so a bad input leaves no partial output.
    missing = [
        path.name for path in species_dirs if not (path / "records.csv").is_file()
    ]
    if missing:
        raise FileNotFoundError(f"no records.csv in species directories: {missing}")

    counts = {}
    for species_dir in species_dirs:
        species = species_dir.name
        records_path = species_dir / "records.csv"
        frame = records.read(records_path)
        sampled = frame.sample(
            n=min(configuration.max_images_per_class, len(frame)),
            random_state=configuration.rng_seed,
        ).sort_index()
        records.write(sampled, configuration.output_directory / species / "records.csv")
        counts[species] = (len(sampled), len(frame))
    return counts
