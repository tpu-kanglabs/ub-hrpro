"""Snippet feature extractors.

All of them emit one row per non-overlapping window of ``SNIPPET_FRAMES`` frames,
so their outputs can be concatenated.
"""

import numpy as np

from ..config import SNIPPET_FRAMES


def snippet_indices(num_frames: int, extra: int = 0) -> list[np.ndarray]:
    """Frame indices of each window, ``extra`` frames longer than a snippet.

    A video shorter than one window yields one padded window. Indices past the
    end repeat the last frame.
    """
    return [
        np.minimum(np.arange(start, start + SNIPPET_FRAMES + extra), num_frames - 1)
        for start in range(0, max(num_frames - SNIPPET_FRAMES, 0) + 1, SNIPPET_FRAMES)
    ]
