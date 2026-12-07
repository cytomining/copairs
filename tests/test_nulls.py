"""Tests for the counter-based random stream, the AP null sampler and p-values."""

import os
import sys
import itertools
import subprocess
import tracemalloc
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chisquare

from copairs import nulls
from copairs.nulls import common, philox, backend, pvalues, sampler
from tests.helpers import (
    run_on_copy,
    copy_copairs,
    exact_ap_null,
    without_modules,
    brute_ap_pvalues,
    brute_group_nulls,
    brute_map_pvalues,
)
from tests.markers import HAS_NUMBA
from copairs.map.normalization import expected_ap

BACKENDS = nulls.available_backends()
CONFS = np.array(
    [[1, 1], [1, 7], [2, 2], [3, 10], [5, 20], [9, 49], [40, 45], [99, 1099], [3, 1000]]
)
# Configurations where the scalar sampler (and Numba) take the guided gap search.
GUIDED = [(2, 5000), (3, 3000), (8, 20000), (4, 70000)]


@pytest.mark.parametrize(
    "ctr,key,expected",
    [
        ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
        (
            (0xFFFFFFFF,) * 4,
            (0xFFFFFFFF,) * 2,
            (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD),
        ),
        (
            (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
            (0xA4093822, 0x299F31D0),
            (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
        ),
    ],
)
def test_philox_known_answers(ctr, key, expected):
    """Philox4x32-10 matches the Random123 known-answer vectors."""
    words = philox.philox4x32(*map(np.uint64, ctr), *map(np.uint64, key))
    assert [int(w) for w in words] == list(expected)


def test_uniform53_range_and_resolution():
    """Uniforms lie in [0, 1) and carry 53 bits: all-ones words map just below 1."""
    u = np.uint64
    assert philox.uniform53(u(0), u(0)) == 0.0
    top = philox.uniform53(u(0xFFFFFFFF), u(0xFFFFFFFF))
    assert top < 1.0 and top == 1.0 - 2.0**-53


def scalar_config_key(seed, num_pos, total):
    """Philox key of one configuration, one block at a time."""
    u = np.uint64
    w = philox.philox4x32(
        u(num_pos),
        u(total),
        u(seed & 0xFFFFFFFF),
        u(seed >> 32),
        philox.SALT0,
        philox.SALT1,
    )
    return int(w[0]), int(w[1])


@pytest.mark.parametrize("seed", [0, 3, 2**33 + 7, 2**64 - 1])
def test_config_key_arrays_match_scalar(seed):
    """Vectorized configuration keys equal the scalar derivation."""
    rng = np.random.default_rng(seed % 1000)
    num_pos = rng.integers(1, 2**32 - 1, 500)
    total = rng.integers(1, 2**32 - 1, 500)
    k0, k1 = philox.config_key_arrays(seed, num_pos, total)
    expected = [scalar_config_key(seed, int(p), int(t)) for p, t in zip(num_pos, total)]
    np.testing.assert_array_equal(
        np.stack([k0, k1], axis=1), np.array(expected, dtype=np.uint64)
    )


@pytest.mark.parametrize("seed", [-1, 2**64])
def test_seed_out_of_range(seed):
    """Seeds outside [0, 2**64) raise in config_key_arrays and resolve_seed."""
    with pytest.raises(ValueError, match="seed must be"):
        philox.config_key_arrays(seed, np.array([1]), np.array([2]))
    with pytest.raises(ValueError, match="seed must be"):
        common.resolve_seed(seed)


def test_config_keys_reject_wide_configurations():
    """Configurations that do not fit a 32-bit counter word raise."""
    with pytest.raises(ValueError, match="< 2\\*\\*32"):
        philox.config_key_arrays(0, np.array([1]), np.array([2**32]))


def test_resolve_seed():
    """An int seed passes through; None draws fresh entropy in [0, 2**64)."""
    assert common.resolve_seed(7) == 7
    seeds = {common.resolve_seed(None) for _ in range(4)}
    assert len(seeds) == 4 and all(0 <= s < 2**64 for s in seeds)


@pytest.mark.parametrize("null_size", [-1, -100, 2.5])
def test_check_null_size_rejects_invalid(null_size):
    """Negative or fractional null sizes raise instead of giving invalid p-values."""
    with pytest.raises(ValueError, match="null_size"):
        common.check_null_size(null_size)


def test_check_null_size_accepts_integral_floats():
    """An integral float null size is accepted and returned as an int."""
    assert common.check_null_size(1000.0) == 1000
    assert isinstance(common.check_null_size(1000.0), int)


def test_chunks_cover_null_lazily():
    """Chunks tile [0, null_size) and are generated lazily."""
    assert list(common.chunks(10, 4)) == [(0, 4), (4, 4), (8, 2)]
    assert list(common.chunks(0, 4)) == []
    assert next(common.chunks(10**12, 1)) == (0, 1)  # a generator: no 1e12 list
    assert common.chunk_size(100, 10, 8 * 10 * 7) == 7
    assert common.chunk_size(100, 10, 1) == 1
    assert common.chunk_size(5, 1, 2**30) == 5


def test_tie_thresholds():
    """float64 scores lose TIE_TOL; float32 scores lose their own rounding too."""
    s64 = np.array([0.0, 0.5, 1.0])
    np.testing.assert_array_equal(common.tie_thresholds(s64), s64 - common.TIE_TOL)
    s32 = np.array([0.5, 1.0], dtype=np.float32)
    tol32 = common.TIE_ULPS * float(np.finfo(np.float32).eps) * s32.astype(np.float64)
    np.testing.assert_array_equal(
        common.tie_thresholds(s32), s32.astype(np.float64) - tol32
    )
    ints = common.tie_thresholds(np.array([1, 2]))
    assert ints.dtype == np.float64
    np.testing.assert_array_equal(ints, np.array([1.0, 2.0]) - common.TIE_TOL)


def scalar_nulls(confs, null_size, seed):
    """AP nulls from the plain-Python scalar sampler, the reference of every backend."""
    _, _, k0, k1 = sampler.null_plan(np.asarray(confs), seed)
    return np.array(
        [
            [
                sampler._ap_sample(int(p), int(t), j, k0[c], k1[c])
                for j in range(null_size)
            ]
            for c, (p, t) in enumerate(confs)
        ]
    )


def test_available_backends():
    """NumPy is always available and last, Numba exactly when it is installed.

    CUDA comes first when a GPU is usable (tests/test_cuda.py).
    """
    assert backend.available_backends is nulls.available_backends
    cpu = [b for b in BACKENDS if b != "cuda"]
    assert cpu == (["numba", "numpy"] if HAS_NUMBA else ["numpy"])
    assert BACKENDS in (cpu, ["cuda", *cpu])
    assert nulls.resolve_backend("auto") == cpu[0]  # never "cuda"


def test_auto_looks_for_numba_once(monkeypatch):
    """Backend "auto" finds the backends once per process, not per call.

    Looking for an uninstalled Numba (``find_spec``) costs about 80 us, and
    the nulls resolve their backend per group or chunk.
    """
    looked = []
    find_spec = importlib.util.find_spec

    def recorded(name, *args):
        looked.append(name)
        return find_spec(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", recorded)
    auto = [b for b in BACKENDS if b != "cuda"][0]  # "auto" never picks the GPU
    for _ in range(3):
        assert nulls.resolve_backend("auto") == auto
        assert nulls.available_backends() == BACKENDS
    assert looked == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_backends_bitwise_identical(backend):
    """Every backend returns the scalar reference's float64 values bit for bit.

    The scalar sampler takes the guided gap search on the GUIDED
    configurations, and the NumPy backend its own bisection or the plain loop.
    float32 output is the float64 sample rounded once.
    """
    confs = np.concatenate([CONFS, GUIDED])
    ref = scalar_nulls(confs, 64, 3)
    out = nulls.ap_nulls(confs, 64, seed=3, backend=backend, dtype=np.float64)
    np.testing.assert_array_equal(out.view(np.uint64), ref.view(np.uint64))
    out32 = nulls.ap_nulls(confs, 64, seed=3, backend=backend)
    np.testing.assert_array_equal(out32, ref.astype(np.float32))


@pytest.mark.parametrize("num_pos,total", GUIDED)
def test_guided_gap_search_matches_loop(num_pos, total):
    """The scalar guided gap search returns Algorithm A's gaps."""
    assert total - num_pos > sampler.GUIDED_RATIO * num_pos * (num_pos + 1)
    rng = np.random.default_rng(num_pos)
    for u in np.concatenate([rng.random(200), [1e-300, 0.5, 1 - 2**-53]]):
        k = int(rng.integers(2, num_pos + 1))
        assert sampler._gap_guided(total, k, u) == sampler.gap_loop(total, k, u)


@pytest.mark.parametrize(
    "remaining,k", [(30, 2), (1000, 3), (5000, 2), (3000, 7), (70_000, 4), (500, 20)]
)
def test_numpy_bisection_matches_loop(remaining, k):
    """The NumPy bisection returns Algorithm A's gap, also for u on its products.

    A u equal to the product at some gap, or one ulp either side, is where the
    closed form cannot decide and the probe replays the exact product.
    """
    rng = np.random.default_rng(remaining + k)
    products, quot, top = [], (remaining - k) / remaining, remaining - k
    for gap in range(1, remaining - k + 1):
        products.append(quot)
        top -= 1
        quot = quot * (top / (remaining - gap))
    products = np.array(products)
    picks = products[rng.integers(len(products), size=300)]
    picks = picks[picks > 0]
    u = np.concatenate(
        [
            rng.random(300),
            picks,
            np.nextafter(picks, 0),
            np.nextafter(picks, 1),
            [2.0**-53, 1e-300, 0.5, 1 - 2**-53],
        ]
    )
    rem = np.full(len(u), remaining)
    expected = [sampler.gap_loop(remaining, k, x) for x in u]
    np.testing.assert_array_equal(sampler._gap_bisect_numpy(rem, k, u), expected)
    np.testing.assert_array_equal(sampler._gap_loop_numpy(rem, k, u), expected)


def test_numba_matches_numpy_at_scale():
    """Numba and NumPy agree bitwise over many samples of large configurations."""
    pytest.importorskip("numba")
    confs = np.array([[2, 5000], [5, 300], [3, 100_000], [30, 3000], [1, 10**6]])
    kwargs = dict(seed=2**63 + 5, start=2**40, dtype=np.float64)
    a = nulls.ap_nulls(confs, 20_000, backend="numpy", **kwargs)
    b = nulls.ap_nulls(confs, 20_000, backend="numba", **kwargs)
    np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64))


@pytest.mark.parametrize("backend", BACKENDS)
def test_chunks_and_prefixes(backend):
    """Sample j depends only on (seed, num_pos, total, j)."""
    whole = nulls.ap_nulls(CONFS, 3000, seed=11, backend=backend)
    parts = [
        nulls.ap_nulls(CONFS, size, seed=11, start=start, backend=backend)
        for start, size in [(0, 1000), (1000, 1500), (2500, 500)]
    ]
    np.testing.assert_array_equal(np.concatenate(parts, axis=1), whole)
    alone = nulls.ap_nulls(CONFS[[4]], 100, seed=11, backend=backend)
    np.testing.assert_array_equal(alone[0], whole[4, :100])
    other_seed = nulls.ap_nulls(CONFS, 100, seed=12, backend=backend)
    assert not np.array_equal(other_seed, whole[:, :100])


def test_dtype_must_be_float32_or_float64():
    """Other output dtypes raise."""
    with pytest.raises(ValueError, match="dtype"):
        nulls.ap_nulls(CONFS, 5, seed=5, dtype=np.float16)


@pytest.mark.parametrize("num_pos,total", [(1, 9), (3, 10), (5, 20), (2, 60)])
def test_matches_exact_distribution(num_pos, total):
    """Sample frequencies of each AP value match exact enumeration."""
    exact = exact_ap_null(num_pos, total)
    atoms, weights = np.unique(np.round(exact, 9), return_counts=True)
    null = nulls.ap_nulls([[num_pos, total]], 200_000, seed=1, dtype=np.float64)[0]
    observed = np.bincount(
        np.searchsorted(atoms, np.round(null, 9)), minlength=len(atoms)
    )
    assert observed.sum() == len(null)
    expected = weights / weights.sum() * len(null)
    big = expected >= 5
    obs = np.append(observed[big], observed[~big].sum())
    exp = np.append(expected[big], expected[~big].sum())
    if exp[-1] == 0:
        obs, exp = obs[:-1], exp[:-1]
    assert chisquare(obs, exp).pvalue > 1e-3
    # The upper tail, which decides small p-values, in particular.
    q = np.quantile(exact, 0.99)
    tail = np.mean(exact >= q)
    se = np.sqrt(tail * (1 - tail) / len(null))
    assert abs(np.mean(null >= q - common.TIE_TOL) - tail) < 5 * se


@pytest.mark.parametrize("num_pos,total", [(10, 100), (99, 1099), (3, 5000)])
def test_mean_matches_expected_ap(num_pos, total):
    """The null mean matches the closed-form E[AP] within Monte Carlo error."""
    null = nulls.ap_nulls([[num_pos, total]], 100_000, seed=2, dtype=np.float64)[0]
    se = null.std() / np.sqrt(len(null))
    assert abs(null.mean() - expected_ap(num_pos, total - num_pos)) < 5 * se


def test_degenerate_configurations():
    """All-positive lists have AP 1; a single positive has AP 1/rank, rank uniform."""
    null = nulls.ap_nulls([[4, 4], [1, 1]], 100, seed=0)
    assert (null == 1).all()
    ap = nulls.ap_nulls([[1, 5]], 50_000, seed=0, dtype=np.float64)[0]
    ranks = np.rint(1 / ap).astype(int)
    np.testing.assert_allclose(1 / ranks, ap)
    freq = np.bincount(ranks, minlength=6)[1:] / len(ap)
    np.testing.assert_allclose(freq, 0.2, atol=0.01)


def test_invalid_configurations():
    """Configurations without positives, or with more positives than ranks, raise."""
    for confs in ([[0, 5]], [[6, 5]], [1, 5]):
        with pytest.raises(ValueError):
            nulls.ap_nulls(confs, 10, seed=0)


@pytest.mark.parametrize("confs", [[[1.9, 5.9]], [[2, 5.5]], [[np.nan, 5]]])
def test_ap_nulls_rejects_fractional_configurations(confs):
    """Counts are not truncated: (1.9, 5.9) is not a (1, 5) configuration."""
    with pytest.raises(ValueError, match="integer"):
        nulls.ap_nulls(confs, 10, seed=1)


def test_ap_nulls_accepts_integral_floats():
    """Integral floats, e.g. counts that went through a float column, are fine."""
    np.testing.assert_array_equal(
        nulls.ap_nulls([[2.0, 5.0]], 10, seed=1), nulls.ap_nulls([[2, 5]], 10, seed=1)
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "budget,null_size", [(pvalues.DEFAULT_BUDGET, 2000), (8 * 700, 2000), (8, 300)]
)
def test_ap_pvalues_match_brute_force(backend, budget, null_size):
    """Streamed AP p-values equal counting over the materialized null, ties included.

    A budget of 8 bytes streams one sample per chunk.
    """
    rng = np.random.default_rng(0)
    conf_ix = rng.integers(len(CONFS), size=300)
    scores = rng.random(300)
    # Include exact ties with null values.
    null = nulls.ap_nulls(CONFS, 50, seed=4, dtype=np.float64)
    scores[:50] = null[conf_ix[:50], np.arange(50)]
    got = nulls.ap_pvalues(
        scores, conf_ix, CONFS, null_size, seed=4, backend=backend, budget_bytes=budget
    )
    np.testing.assert_array_equal(
        got, brute_ap_pvalues(scores, conf_ix, CONFS, null_size, 4)
    )
    # Ties count: dropping the tolerance changes the tied scores' p-values.
    strict = (null[conf_ix[:50]] > scores[:50, None]).sum(axis=1)
    assert (got[:50] > (strict + 1) / (null_size + 1)).all()


def random_groups(rng, n_groups):
    """CSR (group -> configuration counts) with mixed and repeated configurations."""
    ptr, conf_ix, conf_cnt = [0], [], []
    for _ in range(n_groups):
        confs = rng.choice(len(CONFS), size=rng.integers(1, 4), replace=False)
        conf_ix.extend(sorted(confs))
        conf_cnt.extend(rng.integers(1, 5, size=len(confs)))
        ptr.append(len(conf_ix))
    return np.array(ptr), np.array(conf_ix), np.array(conf_cnt)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("budget", [pvalues.DEFAULT_BUDGET, 8 * len(CONFS) * 300])
def test_map_pvalues_match_brute_force(backend, budget):
    """Streamed mAP p-values equal counting over materialized group nulls."""
    rng = np.random.default_rng(1)
    ptr, conf_ix, conf_cnt = random_groups(rng, 40)
    group_null = brute_group_nulls(ptr, conf_ix, conf_cnt, CONFS, 1500, 9)
    map_scores = rng.random(40) * 0.6
    map_scores[:10] = group_null[:10, 7]  # exact ties
    got = nulls.map_pvalues(
        map_scores,
        ptr,
        conf_ix,
        conf_cnt,
        CONFS,
        1500,
        seed=9,
        backend=backend,
        budget_bytes=budget,
    )
    np.testing.assert_array_equal(
        got, brute_map_pvalues(map_scores, ptr, conf_ix, conf_cnt, CONFS, 1500, 9)
    )


def test_backend_validation():
    """Unknown backends raise ValueError; known names pass, installed or not."""
    with pytest.raises(ValueError, match="unknown backend"):
        nulls.resolve_backend("tpu")
    with pytest.raises(ValueError, match="unknown backend"):
        nulls.ap_nulls(CONFS, 4, seed=0, backend="gpu")
    for name in backend.BACKENDS:  # valid names, whether installed or not
        backend.check_backend(name)
    assert "cuda" in backend.BACKENDS


@pytest.mark.parametrize("statistic", ["ap", "copied_map", "copied_map_column"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_pvalues_preserve_missing_observations(statistic, backend):
    """A missing observation stays missing and does not affect finite p-values."""
    confs = np.array([[1, 3]])

    def run(scores, engine):
        n = len(scores)
        conf_ix = np.zeros(n, dtype=np.int64)
        if statistic == "ap":
            return nulls.ap_pvalues(scores, conf_ix, confs, 999, 1, backend=engine)
        if statistic == "copied_map_column":
            scores = scores[:, None]
        return nulls.map_pvalues(
            scores, np.arange(n + 1), conf_ix, np.ones(n, dtype=np.int64),
            confs, 999, 1, backend=engine,
        )  # fmt: skip

    scores = np.array([np.nan, 0.5])
    got = run(scores, backend)
    reference = run(scores, "numpy")
    np.testing.assert_array_equal(np.isnan(got), [True, False])
    np.testing.assert_array_equal(np.isnan(got), np.isnan(reference))
    np.testing.assert_array_equal(got[1:], reference[1:])
    np.testing.assert_array_equal(got[1:], run(scores[1:], backend))


def test_ap_pvalues_validates_conf_ix():
    """Scores pointing outside confs raise instead of being dropped."""
    with pytest.raises(ValueError):
        nulls.ap_pvalues([0.0], [5], CONFS[:2], 10, seed=1)
    with pytest.raises(ValueError):
        nulls.ap_pvalues([0.0, 0.5], [0], CONFS[:2], 10, seed=1)


@pytest.mark.parametrize("ptr", [[0, 1, 1], [0, 0, 1], [1, 2], [0, 1]])
def test_map_pvalues_validates_groups(ptr):
    """Empty groups and inconsistent CSR pointers raise ValueError."""
    with pytest.raises(ValueError):
        nulls.map_pvalues(
            [0.1] * (len(ptr) - 1), ptr, [0, 1], [1, 1], CONFS[:2], 10, seed=1
        )


@pytest.mark.parametrize(
    "conf_ix,conf_cnt", [([0, 2], [1, 1]), ([-1, 0], [1, 1]), ([0, 1], [1])]
)
def test_map_pvalues_validates_members(conf_ix, conf_cnt):
    """Configuration indices outside confs, or counts per member, raise."""
    with pytest.raises(ValueError, match="conf_"):
        nulls.map_pvalues([0.1, 0.2], [0, 1, 2], conf_ix, conf_cnt, CONFS[:2], 10, 1)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "ptr,conf_cnt",
    [([0, 1, 2], [0, 1]), ([0, 2], [0, 0]), ([0, 2], [2, -1]), ([0, 1, 2], [-1, 1])],
)
def test_map_pvalues_validates_member_counts(backend, ptr, conf_cnt):
    """Negative member counts and groups without members raise ValueError.

    A group of no members would divide 0 by 0 and get the smallest p-value.
    """
    scores = [0.1] * (len(ptr) - 1)
    with pytest.raises(ValueError, match="conf_cnt"):
        nulls.map_pvalues(scores, ptr, [0, 1], conf_cnt, CONFS[:2], 10, 1, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_map_pvalues_zero_count_member(backend):
    """A member counted zero times does not enter its group's null."""
    args = ([0.3], [0, 2], [0, 1], [0, 3], CONFS[:2], 500, 1)
    got = nulls.map_pvalues(*args, backend=backend)
    np.testing.assert_array_equal(got, brute_map_pvalues(*args))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("n_scores", [1, 3])
def test_map_pvalues_validates_score_count(backend, n_scores):
    """One mAP score per group; the kernels would read past a shorter array."""
    with pytest.raises(ValueError, match="groups"):
        nulls.map_pvalues(
            [0.1] * n_scores, [0, 1, 2], [0, 1], [1, 1], CONFS[:2], 10, 1, backend
        )


@pytest.mark.parametrize("seed", [-1, 2**64])
def test_sampler_seed_out_of_range(seed):
    """Seeds outside [0, 2**64) raise, whether or not the caller resolves them."""
    with pytest.raises(ValueError, match="seed must be"):
        nulls.ap_nulls(CONFS, 4, seed)
    with pytest.raises(ValueError, match="seed must be"):
        nulls.ap_pvalues([0.5], [0], CONFS, 4, seed)


@pytest.mark.parametrize("null_size", [-1, -100, 2.5])
def test_pvalues_reject_invalid_null_size(null_size):
    """Negative or fractional null sizes raise instead of giving invalid p-values."""
    with pytest.raises(ValueError, match="null_size"):
        nulls.ap_pvalues([0.1], [0], CONFS[:1], null_size, seed=0)
    with pytest.raises(ValueError, match="null_size"):
        nulls.map_pvalues([0.1], [0, 1], [0], [1], CONFS[:1], null_size, seed=0)


MEMORY_CONFS = np.array([[5, 505], [3, 50003], [1, 10**6], [8, 20000]])


@pytest.mark.parametrize("n_conf", [1, 4])
@pytest.mark.parametrize("budget", [2**18, 2**24])
@pytest.mark.parametrize("which", ["ap", "map"])
def test_numpy_pvalues_memory_within_budget(which, budget, n_conf, monkeypatch):
    """Peak memory of the NumPy p-values stays within 2.5x budget_bytes.

    The chunk of null samples, the sampler's temporaries (summed over its
    threads: 4 of the 16 offered fit the larger budget) and the counts' each
    fit the budget, and a chunk is freed before the next is sampled. Sampling a whole chunk at
    once peaked at 31x (AP) and 9.7x (mAP). With one configuration, the mAP
    counts' per-group rows are as large as the null chunk itself (3.1x before
    they shared its budget).
    """
    monkeypatch.setattr(sampler, "_numpy_workers", lambda: 16)
    confs = MEMORY_CONFS[2:3] if n_conf == 1 else MEMORY_CONFS
    ix = np.arange(len(confs))
    kwargs = dict(null_size=2**16, seed=0, backend="numpy", budget_bytes=budget)
    tracemalloc.start()
    try:
        if which == "ap":
            nulls.ap_pvalues(np.full(len(confs), 0.5), ix, confs, **kwargs)
        else:
            nulls.map_pvalues(
                [0.5], [0, len(confs)], ix, [1] * len(confs), confs, **kwargs
            )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak <= 2.5 * budget, peak / budget


def test_unseeded_pvalues_are_fresh():
    """seed=None draws a fresh null per call."""
    a = nulls.ap_nulls(CONFS, 50, common.resolve_seed(None))
    b = nulls.ap_nulls(CONFS, 50, common.resolve_seed(None))
    assert not np.array_equal(a, b)


# Makes numba (and CuPy, so that "auto" has only NumPy left) unimportable in a
# child interpreter, as if they were not installed.
_WITHOUT_NUMBA = without_modules("numba", "llvmlite", "cupy")


def run_python(
    code: str, *argv: str, cwd: Path | None = None, env: dict[str, str] | None = None
) -> str:
    """Run ``code`` in a fresh interpreter and return its stdout.

    ``argv`` are its arguments, ``cwd`` and ``env`` as in :func:`subprocess.run`.
    """
    done = subprocess.run(
        [sys.executable, "-c", code, *argv],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


# Public mAP cases with real pair metadata, scored in fresh interpreters.
_MAP_CASES = """
meta = pd.DataFrame({"g": ["q"] * 3 + [f"c{i}" for i in range(8)]})
feats = np.random.default_rng(0).standard_normal((len(meta), 4))
ap = copairs.map.average_precision(meta, feats, ["g"], [], [], ["g"],
                                   progress_bar=False)
ap = ap[ap["g"] == "q"]
targets = pd.DataFrame({"target": [["A"], ["A", "B"], ["B"], ["A"], ["B"], []]})
targets["target"] = [t + [f"own{i}"] for i, t in enumerate(targets["target"])]
labelled = copairs.map.multilabel.average_precision(
    targets, feats[:6], ["target"], [], [], ["target"], multilabel_col="target",
    progress_bar=False,
)
labelled = labelled[labelled["target"].isin(["A", "B"])]
map_cases = (("permutation", ap, "g"), ("joint", ap, "g"),
             ("permutation", labelled, "target"))
"""


def test_default_path_runs_without_numba():
    """AP and all mAP nulls can run without Numba."""
    out = run_python(
        _WITHOUT_NUMBA
        + """
import numpy as np
import pandas as pd
import copairs
from copairs import nulls, compute
from copairs.map import mean_average_precision

assert "numba" not in sys.modules
assert nulls.available_backends() == ["numpy"], nulls.available_backends()
assert nulls.resolve_backend("auto") == "numpy"
try:
    nulls.ap_nulls([[2, 5]], 4, 0, backend="numba")
except ImportError as exc:
    assert "copairs[numba]" in str(exc), exc
else:
    raise AssertionError("backend='numba' ran without numba")
frame = pd.DataFrame({"g": ["a", "a"], "average_precision": [0.5, 0.6],
                      "normalized_average_precision": 0.0, "n_pos_pairs": 1,
                      "n_total_pairs": 10})
for options in ({}, {"backend": "numpy"}):
    p = compute.p_values([0.5, 1.0], [[2, 10], [1, 4]], 100, None,
                         progress_bar=False, **options)
    m = mean_average_precision(frame, ["g"], 100, 0.05, None, progress_bar=False,
                               null="copied", **options)
    assert p.shape == (2,) and np.isfinite(p).all()
    assert m["p_value"].notna().all()
"""
        + _MAP_CASES
        + """
for null, scores, by in map_cases:
    got = mean_average_precision(scores, [by], 100, 0.05, 0, progress_bar=False,
                                 null=null)
    assert got["p_value"].notna().all()
    try:
        mean_average_precision(scores, [by], 100, 0.05, 0, progress_bar=False,
                               null=null, backend="numba")
    except ImportError as exc:
        assert "copairs[numba]" in str(exc), exc
    else:
        raise AssertionError(f"backend='numba' ran the {null} null without numba")
print("numba" in sys.modules)
"""
    )
    assert out.strip() == "False"


def test_auto_falls_back_when_numba_fails_to_import(tmp_path):
    """Explicit auto selection falls back to NumPy and warns once."""
    fake = tmp_path / "numba"
    fake.mkdir()
    (fake / "__init__.py").write_text('raise ImportError("simulated broken numba")\n')
    python_path = os.pathsep.join(
        filter(None, (str(tmp_path), os.environ.get("PYTHONPATH")))
    )
    out = run_python(
        without_modules("cupy")
        + """
import warnings
import numpy as np
import pandas as pd
import copairs
from copairs import nulls, compute
from copairs.map import mean_average_precision
"""
        + _MAP_CASES
        + """
frame = pd.DataFrame({"g": ["a", "a"], "average_precision": [0.5, 0.6],
                      "normalized_average_precision": 0.0, "n_pos_pairs": 1,
                      "n_total_pairs": 10})
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    p = compute.p_values(np.array([0.5, 1.0]), [[2, 10], [1, 4]], 100, 0,
                         progress_bar=False)
    m = mean_average_precision(frame, ["g"], 100, 0.05, 0, progress_bar=False,
                               null="copied")
    for null, scores, by in map_cases:
        args = (scores, [by], 100, 0.05, 0)
        kwargs = dict(progress_bar=False, null=null)
        got = mean_average_precision(*args, **kwargs, backend="auto")
        reference = mean_average_precision(*args, **kwargs, backend="numpy")
        pd.testing.assert_frame_equal(got, reference)
    assert nulls.available_backends() == ["numpy"], nulls.available_backends()
    assert nulls.resolve_backend("auto") == "numpy"
shown = [str(w.message) for w in caught if w.category is RuntimeWarning]
assert len(shown) == 1 and "simulated broken numba" in shown[0], shown
expected = compute.p_values(np.array([0.5, 1.0]), [[2, 10], [1, 4]], 100, 0,
                            progress_bar=False, backend="numpy")
assert np.array_equal(p, expected)
expected_map = mean_average_precision(frame, ["g"], 100, 0.05, 0, progress_bar=False,
                                      null="copied", backend="numpy")
pd.testing.assert_frame_equal(m, expected_map)
try:
    nulls.ap_nulls([[2, 5]], 4, 0, backend="numba")
except ImportError as exc:
    assert "simulated broken numba" in str(exc), exc
else:
    raise AssertionError("backend='numba' ran with a broken numba")
print(list(p), list(m["p_value"]))
""",
        env={**os.environ, "PYTHONPATH": python_path},
    )
    assert out.strip()


@pytest.mark.parametrize(
    "call",
    [
        "nulls.available_backends()",
        "nulls.ap_nulls([[2, 5]], 4, 0)",
        "compute.p_values(np.array([0.5]), [[2, 10]], 100, 0, progress_bar=False)",
    ],
)
def test_broken_numba_warning_points_at_the_call(tmp_path, call):
    """The broken-Numba warning points at the call into copairs that looked it up.

    However deep in copairs the first lookup of "auto" runs.
    """
    fake = tmp_path / "numba"
    fake.mkdir()
    (fake / "__init__.py").write_text('raise ImportError("simulated broken numba")\n')
    out = run_python(
        without_modules("cupy")
        + f"""
import sys, warnings
sys.path.insert(0, {str(tmp_path)!r})
import numpy as np
from copairs import nulls, compute

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    {call}
shown = [w for w in caught if w.category is RuntimeWarning]
assert len(shown) == 1, [str(w.message) for w in shown]
print(shown[0].filename)
"""
    )
    assert out.strip() == "<string>"


def test_import_does_not_load_numba():
    """Imports and NumPy paths leave installed Numba unloaded."""
    pytest.importorskip("numba")
    out = run_python(
        """
import sys
import numpy as np
import pandas as pd
import copairs, copairs.map, copairs.compute, copairs.nulls
import copairs.map.multilabel, copairs.nulls.sampler, copairs.nulls.pvalues
import copairs.nulls.joint, copairs.nulls.permutation

assert "numba" not in sys.modules
copairs.compute.p_values([0.5], [[2, 10]], 4, None, progress_bar=False, backend="numpy")
frame = pd.DataFrame({"g": ["a", "a"], "average_precision": [0.5, 0.6],
                      "normalized_average_precision": 0.0, "n_pos_pairs": 1,
                      "n_total_pairs": 10})
copairs.map.get_map_pvalue(frame, ["g"], 4, seed=None, progress_bar=False,
                          null="copied", backend="numpy")
"""
        + _MAP_CASES
        + """
for null, scores, by in map_cases:
    got = copairs.map.get_map_pvalue(scores, [by], 100, 0, progress_bar=False, null=null)
    assert got["p_value"].notna().all()
print("numba" in sys.modules)
"""
    )
    assert out.strip() == "False"


def test_parallel_ap_null_kernels_hold_shared_lock(monkeypatch):
    """AP, copied mAP, and joint launches share the cache module lock."""
    pytest.importorskip("numba")
    from copairs import _numba_cache
    from copairs.nulls import _numba

    launched = set()

    def check(name, kernel):
        def guarded(*args):
            assert _numba_cache._LAUNCH.locked()
            launched.add(name)
            return kernel(*args)

        return guarded

    assert _numba._launch is _numba_cache.launch
    kernels = ("_ap_nulls", "_count_ge_kernel", "_group_ge", "_joint_nulls")
    for name in kernels:
        monkeypatch.setattr(_numba, name, check(name, getattr(_numba, name)))

    nulls.ap_pvalues([0.5], [0], [[1, 7]], 4, 7, backend="numba")
    nulls.map_pvalues([0.5], [0, 1], [0], [1], [[1, 7]], 4, 7, backend="numba")
    nulls.joint_pvalues([0.5], [0], [(((1, 6),), ())], 4, 7, backend="numba")
    assert launched == set(kernels)


def test_streamed_ap_pvalues_run_concurrently_on_workqueue(monkeypatch):
    """Two threads can stream Numba AP p-values in the same process."""
    pytest.importorskip("numba")
    monkeypatch.setenv("NUMBA_THREADING_LAYER", "workqueue")
    monkeypatch.setenv("NUMBA_NUM_THREADS", "2")
    run_python("""
from threading import Barrier
from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np

from copairs import nulls

args = ([0.5], [0], [[1, 7]], 1 << 20, 7)
expected = nulls.ap_pvalues(*args, backend="numba")
assert numba.threading_layer() == "workqueue"
barrier = Barrier(2, timeout=10)

def score():
    barrier.wait()
    return nulls.ap_pvalues(*args, backend="numba")

with ThreadPoolExecutor(max_workers=2) as pool:
    pending = [pool.submit(score) for _ in range(2)]
    for future in pending:
        np.testing.assert_array_equal(future.result(), expected)
""")


@pytest.mark.parametrize("hist_bytes", [16, 64, 800, 2**28])
def test_numba_count_histograms_within_bound(hist_bytes, monkeypatch):
    """Numba's count_ge keeps each histogram within _HIST_BYTES, counts unchanged.

    A histogram has a bin per score, so scores are batched, and a
    configuration's scores split, until each batch fits.
    """
    pytest.importorskip("numba")
    from copairs.nulls import _numba

    rng = np.random.default_rng(3)
    lengths = [0, 1, 37, 200, 3]
    null = rng.integers(0, 50, size=(len(lengths), 3000)) / 50
    null[1, :5] = np.nan
    pad = 4  # a batch of configurations starts past the first scores
    ptr = pad + np.concatenate([[0], np.cumsum(lengths)])
    thr = rng.integers(0, 50, size=ptr[-1]) / 50
    for c in range(len(lengths)):
        thr[ptr[c] : ptr[c + 1]].sort()
    expected = np.zeros(len(thr), dtype=np.int64)
    pvalues._count_ge_host(null, thr, ptr, expected)

    calls = []
    kernel = _numba._count_ge_kernel

    def recorded(*args):
        ptr, max_blocks = args[-3], args[-1]  # bins: a segment's scores plus one
        calls.append((int(ptr[-1] - ptr[0]) + len(ptr) - 1, max_blocks))
        kernel(*args)

    monkeypatch.setattr(_numba, "_HIST_BYTES", hist_bytes)
    monkeypatch.setattr(_numba, "_count_ge_kernel", recorded)
    counts = np.zeros(len(thr), dtype=np.int64)
    _numba.count_ge(null, thr, ptr, counts)
    np.testing.assert_array_equal(counts, expected)
    assert all(8 * bins * max_blocks <= hist_bytes for bins, max_blocks in calls)
    assert (len(calls) > 1) == (hist_bytes < 8 * (sum(lengths) + len(lengths)))


@pytest.mark.parametrize("n_blocks", [1, 2, 3, 7, 1499, 1500, 1501, 4000])
def test_numba_group_counts_independent_of_blocks(n_blocks):
    """Numba's group counts equal NumPy's for any number of sample blocks.

    Blocks beyond the samples are empty, and the counts are integers, so
    splitting the samples into fewer, longer blocks leaves them bitwise equal.
    """
    pytest.importorskip("numba")
    from copairs.nulls import _numba

    rng = np.random.default_rng(5)
    ptr, conf_ix, conf_cnt = random_groups(rng, 30)
    null = rng.integers(0, 40, size=(len(CONFS), 1500)) / 40
    n_group = np.add.reduceat(conf_cnt, ptr[:-1])
    thr = rng.integers(0, 40, size=30) / 40
    args = (null, ptr, conf_ix, conf_cnt, n_group, thr)
    expected = np.full(30, 3, dtype=np.int64)  # counts accumulate
    pvalues._group_ge_host(*args, expected)
    counts = np.full(30, 3, dtype=np.int64)
    _numba._group_ge(*args, counts, n_blocks)
    np.testing.assert_array_equal(counts, expected)


@pytest.mark.parametrize("backend", [name for name in BACKENDS if name != "cuda"])
def test_map_pvalues_counts_within_budget(backend, monkeypatch):
    """The CPU mAP counts' temporaries fit the budget next to the null chunk.

    The budget holds a chunk of 2**15 samples of one configuration, for 2**17
    groups. Numba's count held a slot per group and block of 2**14 samples, 2
    MiB, so the chunk and the count peaked at 2.25x the budget. The p-values of
    groups with equal scores and members are equal.
    """
    budget, n_groups = 2**20, 2**17
    if backend == "numba":
        from copairs.nulls import _numba as owner

        name = "group_ge"
    else:
        owner, name = pvalues, "_group_ge_host"
        n_groups = 2**10  # NumPy's temporaries do not grow with the groups
    confs = MEMORY_CONFS[2:3]
    levels = np.linspace(0.0, 0.01, 8)
    scores = levels[np.arange(n_groups) % len(levels)]
    kwargs = dict(null_size=2**15, seed=0, backend=backend, budget_bytes=budget)

    def groups(n):  # n groups of one member with the configuration
        return np.arange(n + 1), np.zeros(n, np.int64), np.ones(n, np.int64), confs

    # Also compiles the kernel before it is measured.
    expected = nulls.map_pvalues(levels, *groups(len(levels)), **kwargs)
    kernel = getattr(owner, name)
    peaks = []

    def measured(null, *rest):
        tracemalloc.start()
        try:
            kernel(null, *rest)
            peaks.append(null.nbytes + tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()

    monkeypatch.setattr(owner, name, measured)
    got = nulls.map_pvalues(scores, *groups(n_groups), **kwargs)
    np.testing.assert_array_equal(got, expected[np.arange(n_groups) % len(levels)])
    assert peaks
    assert max(peaks) <= budget, max(peaks) / budget


# Numba and NumPy nulls, Numba p-values, and the cache hits of the sampler and
# count kernels, of a copy of copairs in the directory argv[1].
_CACHE_PROBE = """
import sys, json
import numpy as np
import copairs
from copairs import nulls
from copairs.nulls import _numba

assert copairs.__file__.startswith(sys.argv[1]), copairs.__file__
confs = np.array([[1, 7], [3, 10], [9, 49], [3, 1000]])
nb = nulls.ap_nulls(confs, 50, 0, backend="numba", dtype=np.float64)
ref = nulls.ap_nulls(confs, 50, 0, backend="numpy", dtype=np.float64)
scores = np.linspace(0.05, 0.95, 12)
p = nulls.ap_pvalues(scores, np.arange(12) % 4, confs, 200, 0, backend="numba")
hits = [sum(k.stats.cache_hits.values()) for k in (_numba._ap_nulls, _numba._count_ge_kernel)]
print(json.dumps({"numba": nb.tolist(), "numpy": ref.tolist(), "pvalues": p.tolist(),
                  "hits": hits}))
"""


@pytest.mark.parametrize(
    "path,old,new,changed",
    [
        ("nulls/philox.py", ") * INV_2_53\n", ") * (INV_2_53 * 0.5)\n", "all"),
        (
            "nulls/sampler.py",
            "    while quot > u:\n",
            "    while quot > 0.5 * u:\n",
            "numba",
        ),
        ("_search.py", "v <= key)", "v <= key + 0.25)", "pvalues"),
    ],
    ids=["philox", "sampler", "upper_bound"],
)
def test_numba_cache_follows_edits_to_compiled_files(tmp_path, path, old, new, changed):
    """Cached Numba kernels follow edits to the files of the functions they compile.

    Numba checks a cached kernel only against its own file. The kernel of
    ``ap_nulls`` compiles the sampler, which compiles Philox, and the count
    kernel inlines ``upper_bound`` from _search.py. After an edit, the next
    process gives the values of a process with an empty cache, while a
    process after an unchanged one loads both kernels from the cache. Philox
    is the NumPy sampler's too; its gap loop is not, and the counts read the
    Numba samples.
    """
    pytest.importorskip("numba")
    copy_copairs(tmp_path)
    before = run_on_copy(tmp_path, _CACHE_PROBE)
    assert run_on_copy(tmp_path, _CACHE_PROBE)["hits"] == [1, 1]
    source = tmp_path / "copairs" / path
    text = source.read_text()
    assert text.count(old) == 1
    source.write_text(text.replace(old, new))
    after = run_on_copy(tmp_path, _CACHE_PROBE)
    fresh = run_on_copy(tmp_path, _CACHE_PROBE, cache="empty_cache")
    changed = {
        "all": {"numba", "numpy", "pvalues"},
        "numba": {"numba", "pvalues"},
        "pvalues": {"pvalues"},
    }[changed]
    for key in ("numba", "numpy", "pvalues"):
        assert after[key] == fresh[key], key
        assert (after[key] != before[key]) == (key in changed), key
    if "numpy" in changed:  # the Numba sampler compiled the edited Philox
        assert after["numba"] == after["numpy"]
