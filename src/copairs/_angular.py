"""Stable row normalization for angular similarities."""

import numpy as np


def center_rows(samples: np.ndarray) -> np.ndarray:
    """Subtract an anchor before the mean so a large offset cannot round it."""
    if samples.dtype.kind in "iu" and samples.dtype.itemsize == 8:
        # Compute the exact difference magnitude modulo 2**64 before casting.
        # Subtracting as signed integers can overflow the available range.
        anchor = samples[:, :1]
        negative = samples < anchor
        magnitude = np.subtract(samples, anchor, dtype=np.uint64, casting="unsafe")
        np.negative(magnitude, out=magnitude, where=negative)
        shifted = magnitude.astype(np.float64)
        np.negative(shifted, out=shifted, where=negative)
    else:
        if samples.dtype.kind not in "fc":
            samples = samples.astype(np.float64)
        shifted = samples - samples[:, :1]
    shifted -= shifted.mean(axis=1, keepdims=True)
    return shifted


def rescaled_unit_rows(samples: np.ndarray, *, center: bool = False) -> np.ndarray:
    """Normalize rows after removing a power-of-two scale from each row."""
    samples = samples.astype(np.result_type(samples, np.float64), copy=False)
    if samples.shape[1] == 0:
        return samples
    exponent = np.frexp(np.abs(samples).max(axis=1, keepdims=True))[1]
    rows = np.ldexp(samples, -exponent)
    if center:
        rows = center_rows(rows)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)
