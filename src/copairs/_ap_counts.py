"""Count pairs shared by the AP normalization backends."""

import numpy as np


def unique_ap_counts(
    M: np.ndarray, N: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return distinct positive and negative counts and their index for each row."""
    if len(M) < 2:
        return M, N, np.arange(len(M))

    # Pack ordinary integer counts into one sortable key without narrowing
    # the NumPy backend's wider inputs.
    if (
        M.dtype.kind in "iu"
        and N.dtype.kind in "iu"
        and M.min() >= 0
        and N.min() >= 0
        and int(M.max()) < 2**32
        and int(N.max()) < 2**32
    ):
        packed = (M.astype(np.uint64) << 32) | N.astype(np.uint64)
        keys, inverse = np.unique(packed, return_inverse=True)
        positives = (keys >> 32).astype(np.int64)
        negatives = (keys & (2**32 - 1)).astype(np.int64)
        return positives, negatives, inverse.ravel()

    # Use Python integers for wider inputs and the default path's int coercion.
    pairs = {}
    inverse = np.empty(len(M), dtype=np.intp)
    for i, (m, n) in enumerate(zip(M, N)):
        inverse[i] = pairs.setdefault((int(m), int(n)), len(pairs))
    counts = np.array(list(pairs), dtype=object)
    return counts[:, 0], counts[:, 1], inverse
