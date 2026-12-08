"""Stable row normalization for angular similarities."""

import numpy as np


def rescaled_unit_rows(samples: np.ndarray, *, center: bool = False) -> np.ndarray:
    """Normalize rows after removing a power-of-two scale from each row."""
    samples = samples.astype(np.result_type(samples, np.float64), copy=False)
    exponent = np.frexp(np.abs(samples).max(axis=1, keepdims=True))[1]
    rows = np.ldexp(samples, -exponent)
    if center:
        # Remove a common offset before taking the mean so closely spaced
        # values are centered without rounding the mean to an endpoint.
        rows -= rows[:, :1].copy()
        rows -= rows.mean(axis=1, keepdims=True)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)
