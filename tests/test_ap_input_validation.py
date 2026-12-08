"""Feature validation through the public AP entry points."""

import numpy as np
import pandas as pd
import pytest

from copairs.map import average_precision
from copairs.compute import pairwise_corr
from copairs.map.multilabel import average_precision as multilabel_average_precision


def run_ap(feats, multilabel, distance, backend):
    """Score two replicated groups with the selected AP entry point."""
    common = dict(distance=distance, progress_bar=False, backend=backend, max_workers=1)
    if multilabel:
        meta = pd.DataFrame({"label": [["a"], ["a"], ["b"], ["b"]]})
        return multilabel_average_precision(
            meta, feats, ["label"], [], [], ["label"], "label", **common
        )
    meta = pd.DataFrame({"label": ["a", "a", "b", "b"]})
    return average_precision(meta, feats, ["label"], [], [], ["label"], **common)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("multilabel", [False, True])
@pytest.mark.parametrize(
    "distance, row, match",
    [
        ("cosine", [0, 0], "zero-norm"),
        ("abs_cosine", [0, 0], "zero-norm"),
        ("correlation", [2, 2], "constant"),
        ("euclidean", [np.inf, 0], "infinite"),
        ("cosine", [0, -np.inf], "infinite"),
    ],
)
def test_ap_rejects_undefined_feature_rows(backend, multilabel, distance, row, match):
    """Undefined similarities must never feed into AP ranks."""
    if backend == "numba":
        pytest.importorskip("numba")
    feats = np.array([row, [1, 0], [0, 1], [0, 1]], dtype=float)
    with pytest.raises(ValueError, match=match):
        run_ap(feats, multilabel, distance, backend)


@pytest.mark.parametrize("multilabel", [False, True])
def test_euclidean_ap_accepts_zero_rows(multilabel):
    """A zero vector has a well-defined Euclidean distance."""
    feats = pd.DataFrame([[0, 0], [0, 0], [0, 1], [0, 1]])
    result = run_ap(feats, multilabel, "euclidean", "numpy")
    assert result["average_precision"].tolist() == [1.0] * 4


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("multilabel", [False, True])
@pytest.mark.parametrize("metric", ["cosine", "correlation"])
@pytest.mark.parametrize("dtype, exponent", [(np.float32, 30), (np.float64, 200)])
def test_angular_ap_handles_extreme_finite_scales(
    backend, multilabel, metric, dtype, exponent
):
    """Valid angular similarities retain their ranks when row scales change."""
    if backend == "numba":
        pytest.importorskip("numba")
    feats = np.array([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=dtype)
    expected = run_ap(feats, multilabel, metric, backend)["average_precision"]
    assert expected.tolist() == [0.5] * 4
    for scale in (10.0**-exponent, 10.0**exponent):
        result = run_ap(feats * dtype(scale), multilabel, metric, backend)
        np.testing.assert_array_equal(result["average_precision"], expected)


def test_correlation_with_subnormal_row_variance():
    """Check a subnormal row variance masked by a normal variance product."""
    low = np.array([[0, 3e-23, 1e-22]], dtype=np.float32)
    high = np.array([[0, 3e17, 1e18]], dtype=np.float32)
    np.testing.assert_allclose(pairwise_corr(low, high), [1], atol=1e-7)


def test_correlation_of_adjacent_extreme_feature_values():
    """Centering adjacent values at the top of float64 preserves their order."""
    high = np.finfo(np.float64).max
    low = np.nextafter(high, 0)
    np.testing.assert_allclose(
        pairwise_corr(np.array([[high, low]]), np.array([[low, high]])),
        [-1],
        atol=1e-15,
    )
