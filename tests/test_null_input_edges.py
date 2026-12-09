"""Regression tests for public null input contracts."""

import numpy as np
import pandas as pd
import pytest

from copairs import nulls, compute
from copairs.nulls import common
from copairs.nulls.permutation import permutation_pvalues, label_permutation_pvalues
from copairs.map.average_precision import p_values as frame_p_values


def test_zero_draws_return_missing_pvalues():
    """No-draw calls return missing values through the lower-level AP APIs."""
    ap = np.array([0.8])
    confs = np.array([[1, 3]])
    dframe = pd.DataFrame(
        {"average_precision": [0.8], "n_pos_pairs": [1], "n_total_pairs": [3]}
    )
    np.testing.assert_array_equal(
        nulls.ap_pvalues(ap, [0], confs, 0, 0, backend="numpy"), [np.nan]
    )
    np.testing.assert_array_equal(
        nulls.map_pvalues(ap, [0, 1], [0], [1], confs, 0, 0, backend="numpy"), [np.nan]
    )
    np.testing.assert_array_equal(
        frame_p_values(dframe, 0, 0, progress_bar=False, backend="numpy"), [np.nan]
    )
    mixed = np.array([[1, 3], [0, 2]])
    ap = np.array([0.8, 0.0])
    kwargs = dict(progress_bar=False, backend="numpy")
    assert np.isnan(compute.p_values(ap, mixed, 0, 0, **kwargs)).all()
    assert compute.p_values(ap, mixed, 1, 0, **kwargs)[1] == 1
    with pytest.raises(ValueError, match="configuration"):
        nulls.ap_pvalues([0.8], [0], [[1, 0]], 0, 0, backend="numpy")


@pytest.mark.parametrize("total", [0.5, np.inf])
@pytest.mark.parametrize("null_size", [0, 4])
def test_zero_positive_config_still_validates_total(total, null_size):
    """The shortcut for undefined AP rejects invalid total pair counts."""
    confs = np.array([[0, total]])
    with pytest.raises(ValueError, match="configuration.*total"):
        compute.p_values([0.8], confs, null_size, 0, False, backend="numpy")
    with pytest.raises(ValueError, match="configuration.*total"):
        compute.get_null_dists(confs, null_size, 0, progress_bar=False, backend="numpy")


@pytest.mark.parametrize("confs", [[1, 3], [[1], [3]], np.empty((1, 0))])
def test_compute_nulls_reject_invalid_configuration_shapes(confs):
    """AP null wrappers report malformed configurations before looking up counts."""
    with pytest.raises(ValueError, match=r"shape \(n, 2\)"):
        compute.p_values(np.ones(len(confs)), confs, 0, 0, backend="numpy")
    with pytest.raises(ValueError, match=r"shape \(n, 2\)"):
        compute.get_null_dists(confs, 0, 0, backend="numpy")


def test_compute_nulls_accept_empty_configuration_lists():
    """A plain empty list represents zero AP configurations."""
    assert compute.p_values([], [], 4, 0, backend="numpy").shape == (0,)
    assert compute.get_null_dists([], 4, 0, backend="numpy").shape == (0, 4)


@pytest.mark.parametrize("confs", [[[False, True]], [[True, True]]])
def test_compute_nulls_reject_boolean_configurations(confs):
    """Boolean counts are invalid with or without positive pairs."""
    with pytest.raises(ValueError, match="configuration.*integer"):
        compute.p_values([0.8], confs, 0, 0, backend="numpy")
    with pytest.raises(ValueError, match="configuration.*integer"):
        compute.get_null_dists(confs, 0, 0, backend="numpy")


@pytest.mark.parametrize("null_size", [0, 4])
def test_nulls_accept_column_vectors(null_size):
    """AP and joint p-value calls accept the same score shapes as copied mAP."""
    ap = np.array([0.8])
    confs = np.array([[1, 3]])
    signatures = [(((1, 2),), ())]
    for fn, args in [
        (nulls.ap_pvalues, ([0], confs)),
        (nulls.joint_pvalues, ([0], signatures)),
    ]:
        got = fn(ap[:, None], *args, null_size, 0, backend="numpy")
        expected = fn(ap, *args, null_size, 0, backend="numpy")
        np.testing.assert_array_equal(got, expected)
        with pytest.raises(ValueError, match="scores"):
            fn([[0.8, 0.9]], *args, null_size, 0, backend="numpy")


@pytest.mark.parametrize("null_size", [0, 4])
def test_nulls_reject_untestable_groups(null_size):
    """Validate group membership and positive counts even in zero-draw calls."""
    with pytest.raises(ValueError, match="member"):
        nulls.joint_pvalues([0.8], [0], [((), ())], null_size, 0, backend="numpy")
    with pytest.raises(ValueError, match="positive"):
        permutation_pvalues(
            [np.array([0])],
            [0],
            [0],
            [2],
            np.empty((0, 2), dtype=np.int64),
            np.array([[0, 1], [0, 2]]),
            lambda pairs: np.ones(len(pairs)),
            null_size,
            0,
            backend="numpy",
        )


@pytest.mark.parametrize("null_size", [0, 4])
def test_label_permutation_rejects_group_without_positive_pairs(null_size):
    """Singleton label groups with undefined AP cannot undergo permutation."""
    empty_pairs = np.empty((0, 2), dtype=np.int64)
    pairs = {
        "profile": [0, 1],
        "row_key": [0, 1],
        "keys": ["A", "B"],
        "label_col": "label",
        "pos": empty_pairs,
        "neg": np.array([[0, 1]]),
        "_lone": lambda: (empty_pairs, np.empty(0, dtype=np.int64)),
        "similarity": lambda pairs: np.ones(len(pairs)),
    }
    with pytest.raises(ValueError, match="positive"):
        label_permutation_pvalues(
            [[0]], [0, 1], [0, 0], [1, 1], pairs, null_size, 0, backend="numpy"
        )


def test_empty_ap_ranking():
    """An empty ranking yields a correctly shaped empty AP result."""
    empty = np.empty(0, dtype=np.int64)
    assert compute.to_cutoffs(empty).shape == (0,)
    ap, confs = compute.ap_contiguous(empty, empty)
    assert ap.shape == (0,)
    assert confs.shape == (0, 2)


def test_empty_numba_histogram():
    """Counting over an empty histogram leaves counts empty."""
    kernels = pytest.importorskip("copairs.nulls._numba", exc_type=ImportError)

    counts = np.empty(0, dtype=np.int64)
    kernels.count_ge(np.empty((0, 2)), np.empty(0), np.array([0]), counts)
    assert counts.shape == (0,)


@pytest.mark.parametrize("value", [True, np.bool_(False)])
def test_draw_and_seed_booleans(value):
    """A boolean is neither a draw count nor a seed."""
    with pytest.raises(ValueError, match="null_size"):
        common.check_null_size(value)
    with pytest.raises(ValueError, match="seed"):
        common.check_seed(value)


@pytest.mark.parametrize("value", [None, np.inf, -np.inf, np.nan, "five"])
def test_invalid_null_sizes_raise_value_error(value):
    """Invalid draw counts raise the same error regardless of conversion failure."""
    with pytest.raises(ValueError, match="null_size must be a non-negative integer"):
        common.check_null_size(value)


@pytest.mark.parametrize("value", [1.0, np.float64(2.0)])
def test_seed_rejects_integral_floats(value):
    """The seed validator and sampler agree that a seed must be an integer."""
    with pytest.raises(ValueError, match="seed must be an integer"):
        common.resolve_seed(value)
    with pytest.raises(ValueError, match="seed must be an integer"):
        nulls.ap_nulls([[1, 3]], 2, value, backend="numpy")


def test_seed_numpy_integer_matches_python_integer():
    """A NumPy integer at the seed limit gives the same AP null as Python int."""
    seed = 2**64 - 1
    args = ([[1, 3]], 2)
    actual = nulls.ap_nulls(*args, np.uint64(seed), backend="numpy")
    expected = nulls.ap_nulls(*args, seed, backend="numpy")
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("workers", [True, 1.0])
def test_ap_null_worker_validation(workers):
    """The AP p-value helper enforces the shared worker-count contract."""
    with pytest.raises(ValueError, match="max_workers"):
        nulls.ap_pvalues([0.8], [0], [[1, 3]], 0, 0, max_workers=workers)
