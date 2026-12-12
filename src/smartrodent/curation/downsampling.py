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
    """
    counts = {}
    for records_path in records.discover(configuration.input_dir, sort=False):
        species = records_path.parent.name
        frame = records.read(records_path)
        sampled = frame.sample(
            n=min(configuration.max_images_per_class, len(frame)),
            random_state=configuration.rng_seed,
        ).sort_index()
        records.write(sampled, configuration.output_directory / species / "records.csv")
        counts[species] = (len(sampled), len(frame))
    return counts
