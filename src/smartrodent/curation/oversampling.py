"""The default oversampling rule for `TrainingDatasetSampler` (U6).

Configs name this module (`smartrodent.curation.oversampling:compute_oversampling`)
instead of the deleted `sample_training_dataset.py` script's `__main__` module.
"""

import pandas as pd


def compute_oversampling(
    species_name: str, frame: pd.DataFrame, all_frames: dict[str, pd.DataFrame]
) -> float:
    """Scale nonempty species toward ten percent of the largest population.

    Counts use full split frames, while the sampler applies the multiplier only
    to training rows. Empty species receive one: sampling cannot invent source
    rows, and this also makes an entirely empty population safe.

    Args:
        species_name: Species identifier supplied by the sampler's rule interface.
        frame: Full split metadata for this species.
        all_frames: Complete species population, including this species' frame.

    Returns:
        A multiplier of at least one; one leaves existing rows unchanged.
    """
    current_size = len(frame)
    if current_size == 0:
        print("sampling to 1.0")
        return 1.0

    # Population normalization cancels in the target/current ratio. Using counts
    # directly avoids division by the total population, including an empty one.
    target_size = 0.1 * max(len(records) for records in all_frames.values())
    if current_size >= target_size:
        print("sampling to 1.0")
        return 1.0
    else:
        multiplier = target_size / current_size
        print("sampling to: ", multiplier)
        return multiplier
