"""Test pairwise distance calculation functions."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist

from copairs import compute
from copairs.nulls import backend
from copairs.map.average_precision import p_values

SEED = 0
rng = np.random.default_rng(SEED)


def corrcoef_naive(feats, pairs):
    """Compute correlation coefficient between pairs of features."""
    corr = np.empty((len(pairs),))
    for pos, (i, j) in enumerate(pairs):
        corr[pos] = np.corrcoef(feats[i], feats[j])[0, 1]
    return corr


def cosine_naive(feats, pairs):
    """Compute cosine similarity between pairs of features."""
    cosine = np.empty((len(pairs),))
    for pos, (i, j) in enumerate(pairs):
        a, b = feats[i], feats[j]
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        cosine[pos] = a.dot(b) / (norm_a * norm_b)
    return cosine


def euclidean_naive(feats, pairs):
    """Compute euclidean similarity between pairs of features."""
    euclidean_sim = np.empty((len(pairs),))
    for pos, (i, j) in enumerate(pairs):
        dist = np.linalg.norm(feats[i] - feats[j])
        euclidean_sim[pos] = 1 / (1 + dist)
    return euclidean_sim


def abs_cosine_naive(feats, pairs):
    """Compute absolute cosine similarity between pairs of features."""
    return np.abs(cosine_naive(feats, pairs))


def manhattan_naive(feats, pairs):
    """Compute inverse Manhattan similarity between pairs of features."""
    manhattan_sim = np.empty((len(pairs),))
    for pos, (i, j) in enumerate(pairs):
        dist = np.sum(np.abs(feats[i] - feats[j]))
        manhattan_sim[pos] = 1 / (1 + dist)
    return manhattan_sim


def chebyshev_naive(feats, pairs):
    """Compute inverse Chebyshev similarity between pairs of features."""
    chebyshev_sim = np.empty((len(pairs),))
    for pos, (i, j) in enumerate(pairs):
        dist = np.max(np.abs(feats[i] - feats[j]))
        chebyshev_sim[pos] = 1 / (1 + dist)
    return chebyshev_sim


def jaccard_naive(feats, pairs):
    """Compute Jaccard similarity between pairs of binary features."""
    jaccard_sim = np.empty((len(pairs),))
    for pos, (i, j) in enumerate(pairs):
        intersection = np.sum(np.minimum(feats[i], feats[j]))
        union = np.sum(np.maximum(feats[i], feats[j]))
        jaccard_sim[pos] = 1 - (1 - intersection / union) if union > 0 else 1.0
    return jaccard_sim


def hamming_naive(feats, pairs):
    """Compute Hamming similarity between pairs of binary features."""
    hamming_sim = np.empty((len(pairs),))
    for pos, (i, j) in enumerate(pairs):
        dist = np.sum(feats[i] != feats[j]) / len(feats[i])
        hamming_sim[pos] = 1 - dist
    return hamming_sim


def test_corrcoef():
    """Test correlation coefficient computation."""
    n_samples = 10
    n_pairs = 20
    n_feats = 5
    batch_size = 4
    feats = rng.uniform(0, 1, [n_samples, n_feats])
    pairs = rng.integers(0, n_samples - 1, [n_pairs, 2])

    corr_gt = corrcoef_naive(feats, pairs)
    corr_fn = compute.get_similarity_fn("correlation")
    corr = corr_fn(feats, pairs, batch_size)
    assert np.allclose(corr_gt, corr)


def test_cosine():
    """Test cosine similarity computation."""
    n_samples = 10
    n_pairs = 20
    n_feats = 5
    batch_size = 4
    feats = rng.uniform(0, 1, [n_samples, n_feats])
    pairs = rng.integers(0, n_samples - 1, [n_pairs, 2])

    cosine_gt = cosine_naive(feats, pairs)
    cosine_fn = compute.get_similarity_fn("cosine")
    cosine = cosine_fn(feats, pairs, batch_size)
    assert np.allclose(cosine_gt, cosine)


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev"])
@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.int64, np.uint64])
def test_integer_distances(metric, dtype):
    """Preserve both the full integer span and adjacent values at either end."""
    lo, hi = np.iinfo(dtype).min, np.iinfo(dtype).max
    left = np.array([[lo, hi], [hi, lo]], dtype=dtype)
    right = np.array([[hi, lo], [hi - 1, lo + 1]], dtype=dtype)
    scale = {"euclidean": np.sqrt(2), "manhattan": 2, "chebyshev": 1}[metric]
    expected = [1 / (1 + scale * (hi - lo)), 1 / (1 + scale)]
    similarity = compute.pairwise_similarity_fn(metric)
    np.testing.assert_allclose(similarity(left, right), expected)
    np.testing.assert_allclose(similarity(right, left), expected)


@pytest.mark.parametrize("high", [2**53, 2**53 + 1])
def test_int64_distance_at_float_boundary(high):
    """Match exact integer subtraction on both sides of the float64 cutoff."""
    left = np.array([[high], [-high]], dtype=np.int64)
    right = np.array([[high - 1], [high - 1]], dtype=np.int64)
    actual = compute.pairwise_manhattan(left, right)
    np.testing.assert_array_equal(actual, [0.5, 1 / (1 + float(2 * high - 1))])


def test_integer_distance_mixed_signs():
    """Mixed signed and unsigned values may span more than a uint64."""
    left = np.array([[-(2**63)], [2**63 - 1]], dtype=np.int64)
    right = np.array([[2**64 - 1], [2**63]], dtype=np.uint64)
    expected = [1 / (2**64 + 2**63), 0.5]
    np.testing.assert_allclose(compute.pairwise_manhattan(left, right), expected)
    np.testing.assert_allclose(compute.pairwise_manhattan(right, left), expected)


def test_euclidean():
    """Test euclidean similarity computation."""
    n_samples = 10
    n_pairs = 20
    n_feats = 5
    batch_size = 4
    feats = rng.uniform(0, 1, [n_samples, n_feats])
    pairs = rng.integers(0, n_samples - 1, [n_pairs, 2])

    euclidean_gt = euclidean_naive(feats, pairs)
    euclidean_fn = compute.get_similarity_fn("euclidean")
    euclidean = euclidean_fn(feats, pairs, batch_size)
    assert np.allclose(euclidean_gt, euclidean)


def test_abs_cosine():
    """Test absolute cosine similarity computation."""
    n_samples = 10
    n_pairs = 20
    n_feats = 5
    batch_size = 4
    feats = rng.uniform(0, 1, [n_samples, n_feats])
    pairs = rng.integers(0, n_samples - 1, [n_pairs, 2])

    abs_cosine_gt = abs_cosine_naive(feats, pairs)
    abs_cosine_fn = compute.get_similarity_fn("abs_cosine")
    abs_cosine = abs_cosine_fn(feats, pairs, batch_size)
    assert np.allclose(abs_cosine_gt, abs_cosine)


def test_manhattan():
    """Test Manhattan similarity computation."""
    n_samples = 10
    n_pairs = 20
    n_feats = 5
    batch_size = 4
    feats = rng.uniform(0, 1, [n_samples, n_feats])
    pairs = rng.integers(0, n_samples - 1, [n_pairs, 2])

    manhattan_gt = manhattan_naive(feats, pairs)
    manhattan_fn = compute.get_similarity_fn("manhattan")
    manhattan = manhattan_fn(feats, pairs, batch_size)
    assert np.allclose(manhattan_gt, manhattan)


def test_chebyshev():
    """Test Chebyshev similarity computation."""
    n_samples = 10
    n_pairs = 20
    n_feats = 5
    batch_size = 4
    feats = rng.uniform(0, 1, [n_samples, n_feats])
    pairs = rng.integers(0, n_samples - 1, [n_pairs, 2])

    chebyshev_gt = chebyshev_naive(feats, pairs)
    chebyshev_fn = compute.get_similarity_fn("chebyshev")
    chebyshev = chebyshev_fn(feats, pairs, batch_size)
    assert np.allclose(chebyshev_gt, chebyshev)


def test_jaccard():
    """Test Jaccard similarity computation."""
    n_samples = 10
    n_pairs = 20
    n_feats = 5
    batch_size = 4
    feats = rng.integers(0, 2, [n_samples, n_feats])  # Binary data for Jaccard
    pairs = rng.integers(0, n_samples - 1, [n_pairs, 2])

    jaccard_gt = jaccard_naive(feats, pairs)
    jaccard_fn = compute.get_similarity_fn("jaccard")
    jaccard = jaccard_fn(feats, pairs, batch_size)
    assert np.allclose(jaccard_gt, jaccard)


def test_hamming():
    """Test Hamming similarity computation."""
    n_samples = 10
    n_pairs = 20
    n_feats = 5
    batch_size = 4
    feats = rng.integers(0, 2, [n_samples, n_feats])  # Binary data for Hamming
    pairs = rng.integers(0, n_samples - 1, [n_pairs, 2])

    hamming_gt = hamming_naive(feats, pairs)
    hamming_fn = compute.get_similarity_fn("hamming")
    hamming = hamming_fn(feats, pairs, batch_size)
    assert np.allclose(hamming_gt, hamming)


def test_get_null_dists_empty():
    """No configurations give an empty array of null distributions."""
    confs = np.empty((0, 2), dtype=int)
    null_dists = compute.get_null_dists(confs, 100, seed=0, progress_bar=False)
    assert null_dists.shape == (0, 100)


def test_p_values_empty():
    """No AP scores give no p-values."""
    pvals = compute.p_values(
        np.array([]), np.empty((0, 2), dtype=int), 100, 0, progress_bar=False
    )
    assert len(pvals) == 0


def test_get_null_dists_unseeded(tmp_path, monkeypatch):
    """Unseeded nulls are fresh draws and create no cache directory."""
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: home)
    confs = np.array([[3, 20], [5, 30]])
    kwargs = dict(null_size=200, seed=None, progress_bar=False)
    first = compute.get_null_dists(confs, **kwargs)
    second = compute.get_null_dists(confs, **kwargs)
    assert not np.array_equal(first, second)
    assert not home.exists()


@pytest.mark.parametrize("confs", [[], [[1, 4]], [[0, 4], [0, 0]]])
def test_get_null_dists_validates_explicit_backend(confs, monkeypatch):
    """An unavailable Numba backend raises even without ranked configurations."""

    def unavailable():
        raise ImportError("Install copairs[numba]")

    monkeypatch.setattr(backend, "_import_numba_backend", unavailable)
    with pytest.raises(ImportError, match=r"copairs\[numba\]"):
        compute.get_null_dists(confs, 8, 7, backend="numba")


def test_get_null_dists_without_positives():
    """Zero-positive configurations give float32 NaN nulls."""
    got = compute.get_null_dists([[0, 4], [0, 0]], 8, 7, backend="numpy")
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, np.full((2, 8), np.nan, dtype=np.float32))


@pytest.mark.parametrize("column", [False, True])
def test_p_values_preserve_nan_for_every_configuration(column):
    """Finite zero-positive scores return 1 and missing scores stay missing."""
    confs = [[0, 4], [0, 4], [1, 4], [1, 4]]
    scores = np.array([0.5, np.nan, np.nan, 1.0], dtype=np.float32)
    if column:
        scores = scores[:, None]
    got = compute.p_values(scores, confs, 8, 7, False, backend="numpy")
    np.testing.assert_array_equal(got, np.array([1, np.nan, np.nan, 1 / 9], np.float32))


def test_frame_p_values_use_philox_without_cache(tmp_path, monkeypatch):
    """The dataframe wrapper forwards p-values from the cache-free sampler."""
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: home)
    frame = pd.DataFrame(
        {
            "average_precision": [0.5, np.nan, 0.5],
            "n_pos_pairs": [1, 1, 0],
            "n_total_pairs": [4, 4, 4],
        }
    )
    got = p_values(frame, 8, 7, False, backend="numpy")
    np.testing.assert_array_equal(got, np.array([6 / 9, np.nan, np.nan], np.float32))
    assert not home.exists()


@pytest.mark.parametrize("metric", ["cityblock", "canberra", "jaccard", "seuclidean"])
def test_scipy_metrics_take_cdist_in_bounded_blocks(monkeypatch, metric):
    """SciPy metrics give each pair its full-batch cdist value from small cdist calls.

    Batch-dependent metrics estimate their scale from the whole batch, so they
    keep one call.
    """
    x, y = np.random.default_rng(3).standard_normal((2, 150, 8))
    if metric == "jaccard":
        x, y = x > 0, y > 0
    distance = np.diag(cdist(x, y, metric))
    rows = []

    def recorded_cdist(a, b, metric):
        rows.append(len(a))
        return cdist(a, b, metric)

    monkeypatch.setattr(compute, "cdist", recorded_cdist)
    similarity = compute.pairwise_similarity_fn(metric)(x, y)
    expected = 1 - distance if metric == "jaccard" else 1 / (1 + distance)
    np.testing.assert_array_equal(similarity, expected)
    assert max(rows) == (150 if metric == "seuclidean" else compute.CDIST_BLOCK)
