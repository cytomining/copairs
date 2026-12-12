"""Validation and result contracts of the public AP entry points."""

import numpy as np
import pandas as pd
import pytest

from copairs.map import average_precision, mean_average_precision
from copairs.compute import pairwise_corr, pairwise_cosine
from copairs._backend import backend_module
from copairs.map.multilabel import average_precision as multilabel_average_precision


def run_ap(feats, multilabel, distance, backend, **kwargs):
    """Score two replicated groups with the selected AP entry point."""
    common = dict(
        distance=distance, progress_bar=False, backend=backend, max_workers=1, **kwargs
    )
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


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("multilabel", [False, True])
@pytest.mark.parametrize(
    "distance, row, match",
    [
        ("cosine", [0, 0], "zero-norm"),
        ("abs_cosine", [0, 0], "zero-norm"),
        ("correlation", [2, 2], "constant"),
    ],
)
def test_angular_ap_requires_defined_similarity_only_for_pairs(
    backend, multilabel, distance, row, match, caplog
):
    """An angular metric needs a valid feature row at each pair endpoint."""
    if backend == "numba":
        pytest.importorskip("numba")
    groups = ["a", "a", "b", "b", "c"]
    meta = pd.DataFrame(
        {
            "label": [[label] for label in groups] if multilabel else groups,
            "plate": [1, 1, 1, 1, 2],
        }
    )
    feats = np.array([[1, 0], [1, 0], [0, 1], [0, 1], row], dtype=float)
    ap = multilabel_average_precision if multilabel else average_precision
    label_col = ["label"] if multilabel else []
    options = dict(
        distance=distance, backend=backend, max_workers=1, progress_bar=False
    )

    result = ap(meta, feats, ["label"], [], ["plate"], ["label"], *label_col, **options)
    np.testing.assert_array_equal(result["average_precision"].iloc[:4], [1] * 4)
    if multilabel:
        assert len(result) == 4
    else:
        assert np.isnan(result.loc[4, "average_precision"])
        assert result.loc[4, "n_total_pairs"] == 0
    assert "AP is undefined for 1 profiles with no positive pairs." in caplog.messages

    # With a shared plate, the singleton enters the negative pairs only.
    meta.loc[4, "plate"] = 1
    with pytest.raises(ValueError, match=match):
        ap(meta, feats, ["label"], [], ["plate"], ["label"], *label_col, **options)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_multilabel_ap_preserves_profile_order_and_pair_ids(backend):
    """The AP frame follows input order and indexes the same permutation rows."""
    if backend == "numba":
        pytest.importorskip("numba")
    meta = pd.DataFrame(
        {"label": [["z"], ["b", "z"], ["z"], ["b"]], "id": [10, 20, 30, 40]},
        index=pd.Index([41, 31, 21, 11], name="row"),
    )
    feats = np.array([[1.0, 0], [1, 1], [1, 0], [0, 1]])
    report, pairs = multilabel_average_precision(
        meta, feats, ["label"], [], [], ["label"], "label",
        backend=backend, max_workers=1, progress_bar=False, return_pairs=True,
    )  # fmt: skip

    assert list(report[["id", "label"]].itertuples(name=None)) == [
        (2, 10, "z"), (0, 20, "b"), (3, 20, "z"), (4, 30, "z"), (1, 40, "b")
    ]  # fmt: skip
    np.testing.assert_array_equal(pairs["profile"], [1, 3, 0, 1, 2])
    np.testing.assert_array_equal(pairs["row_key"], [0, 0, 1, 1, 1])
    np.testing.assert_array_equal(pairs["pos"], [[0, 1], [2, 3], [2, 4], [3, 4]])

    options = dict(
        null="permutation", null_size=16, seed=3, max_workers=1,
        threshold=0.05, progress_bar=False,
    )  # fmt: skip
    got = mean_average_precision(report, ["label"], **options).sort_values("label")
    expected = mean_average_precision(
        report.sort_index(), ["label"], **options
    ).sort_values("label")
    assert got["p_value"].between(0, 1, inclusive="right").all()
    # The mAP frame records positions in the AP frame passed to each call.
    pd.testing.assert_frame_equal(
        got.drop(columns="indices").reset_index(drop=True),
        expected.drop(columns="indices").reset_index(drop=True),
    )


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


def angular_similarity(feats, metric, backend):
    """Score one pair of reversed rows and one self-pair."""
    pairs = np.array([[0, 1], [0, 0]])
    if backend == "numba":
        pytest.importorskip("numba")
        return backend_module(backend).pair_similarity(feats, metric)(pairs)
    fn = pairwise_corr if metric == "correlation" else pairwise_cosine
    return fn(feats[pairs[:, 0]], feats[pairs[:, 1]])


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize(
    "low, high, dtype",
    [
        (2**52, 2**52 + 1, np.float64),
        (2**23, 2**23 + 1, np.float32),
        (-(2**63), 2**63 - 1, np.int64),
        (2**64 - 2, 2**64 - 1, np.uint64),
        (-np.finfo(float).max, np.finfo(float).max, np.float64),
    ],
)
def test_correlation_centers_rows_before_rounding_the_mean(backend, low, high, dtype):
    """Large offsets and ranges preserve correlation and its sign."""
    feats = np.array([[low, high], [high, low]], dtype=dtype)
    np.testing.assert_allclose(
        angular_similarity(feats, "correlation", backend), [-1, 1], atol=1e-7
    )


@pytest.mark.parametrize(
    "backend, metric, expected",
    [
        ("numpy", "cosine", 0),
        ("numpy", "correlation", np.nan),
        ("numba", "cosine", 0),
        ("numba", "correlation", 0),
    ],
)
def test_direct_angular_similarity_accepts_empty_feature_axis(
    backend, metric, expected
):
    """Low-level callers retain their empty-vector behavior."""
    result = angular_similarity(np.empty((2, 0)), metric, backend)
    np.testing.assert_array_equal(result, [expected, expected])


@pytest.mark.parametrize("multilabel", [False, True])
def test_undefined_metric_scores(multilabel):
    """A constant feature makes standardized Euclidean distances undefined."""
    feats = np.array([[0.0, 1], [1, 1], [0, 1], [1, 1]])
    valid = run_ap(feats[:, :1], multilabel, "seuclidean", "numpy")
    assert valid.average_precision.notna().all()
    with pytest.raises(ValueError, match="non-finite similarities"):
        run_ap(feats, multilabel, "seuclidean", "numpy")


@pytest.mark.parametrize("multilabel", [False, True])
def test_nonfinite_negative_scores(multilabel):
    """A custom metric can fail on negative pairs only."""
    feats = np.array([[0.0], [0], [1], [1]])

    def similarity(x, y):
        return np.where(x[:, 0] == y[:, 0], 1.0, np.inf)

    with pytest.raises(ValueError, match=r"non-finite similarities for profile pair"):
        run_ap(feats, multilabel, similarity, "numpy")


def test_degenerate_similarity_batch_reports_scale():
    """Even a globally variable feature can be constant within a batch."""
    meta = pd.DataFrame({"g": list("aabbcc")})
    feats = np.array([[0, 1], [1, 1], [2, 3], [3, 5], [4, 7], [5, 7]])
    with pytest.raises(ValueError, match="seuclidean.*variance.*batch"):
        average_precision(
            meta,
            feats,
            ["g"],
            [],
            [],
            ["g"],
            batch_size=1,
            distance="seuclidean",
            progress_bar=False,
        )


@pytest.mark.parametrize("multilabel", [False, True])
def test_kernel_ignores_unused_batch_size(multilabel):
    """Only a NumPy fallback needs the batch size."""
    pytest.importorskip("numba")
    feats = np.eye(4)
    ap = run_ap(feats, multilabel, "cosine", "numba", batch_size=None)
    assert ap.average_precision.notna().all()
    with pytest.raises(ValueError, match="batch_size"):
        run_ap(feats, multilabel, "jaccard", "numba", batch_size=None)
