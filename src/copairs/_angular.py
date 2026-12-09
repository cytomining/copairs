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


def unit_rows(
    rows: np.ndarray,
    source: np.ndarray | None = None,
    *,
    center: bool = False,
    strict: bool = False,
) -> np.ndarray:
    """Scale each row to unit norm, in the dtype of its norm.

    Rows whose norm is not finite or falls below the square root of the
    dtype's smallest normal number are recomputed from ``source`` (default
    ``rows``) with :func:`rescaled_unit_rows`, centered when ``center`` is set.
    ``strict`` raises ValueError for such rows that hold non-finite values or
    have zero norm, instead of returning NaN rows. Call under ``np.errstate``
    that ignores the overflow, underflow and invalid divisions of the fast path.
    """
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    unit = rows / norms
    unsafe = (~np.isfinite(norms) | (norms < np.sqrt(np.finfo(norms.dtype).tiny)))[:, 0]
    if unsafe.any():
        raw = (rows if source is None else source)[unsafe]
        if strict and not np.isfinite(raw).all():
            raise ValueError("non-finite features; clean them first")
        stable = rescaled_unit_rows(raw, center=center)
        if strict and (not stable.shape[1] or not np.isfinite(stable).all()):
            raise ValueError("zero-norm feature vector; cosine similarity is undefined")
        unit[unsafe] = stable
    return unit
