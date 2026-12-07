"""Tests for the joint mAP null (copairs.nulls.joint)."""

import math
import tracemalloc

import numpy as np
import pytest
from scipy import stats

from copairs import nulls
from copairs.nulls import joint, common, permutation
from copairs.nulls import backend as backend_module
from copairs._backend import cpu_backends
from copairs.nulls.sampler import ap_nulls

COMPLETE4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
SIGNATURES = [
    ([(3, 100)] * 4, COMPLETE4),
    ([(3, 50), (3, 60), (3, 50), (3, 60)], [(0, 1), (1, 2), (2, 3), (3, 0)]),
    ([(1, 30), (2, 40), (2, 40), (1, 30)], [(0, 1), (1, 2), (2, 3)]),
    ([(3, 100)], []),
    ([(1, 0), (1, 0)], [(0, 1)]),
    # BTRS binomials, and more positives than the insertion sort handles
    ([(40, 5000), (40, 3000)], [(0, 1)]),
    ([(5, 20_000)] * 3, [(0, 1), (0, 2), (1, 2)]),
]
# This null has no GPU kernels; "cuda" runs it as "numba" (test_cuda).
BACKENDS = cpu_backends()


def null_of(members, edges, size, seed=0, start=0):
    """Joint null samples of one group."""
    plan = joint.joint_plan([joint.canonical_signature(members, edges)], seed)
    return joint.joint_nulls(plan, size, start)[0]


def random_map(members, edges, null_size, seed):
    """#151's joint sampler, the reference the module reproduces in distribution.

    Draws a group's edge uniforms and each member's private positives, then drops
    the member's negatives into the gaps between its sorted positives with one
    multinomial draw.
    """
    rng = np.random.default_rng(seed)
    edges = sorted({(min(i, j), max(i, j)) for i, j in edges})
    shared = rng.random((null_size, len(edges)))
    total = np.zeros(null_size)
    for i, (num_pos, num_neg) in enumerate(members):
        mine = [e for e, pair in enumerate(edges) if i in pair]
        private = rng.random((null_size, num_pos - len(mine)))
        vals = -np.sort(-np.concatenate([shared[:, mine], private], axis=1), axis=1)
        ends = np.ones((null_size, 1)), np.zeros((null_size, 1))
        gaps = -np.diff(np.concatenate([ends[0], vals, ends[1]], axis=1), axis=1)
        above = np.cumsum(rng.multinomial(num_neg, gaps), axis=1)[:, :-1]
        t = np.arange(1, num_pos + 1)
        total += (t / (t + above)).sum(axis=1) / num_pos
    return total / len(members)


def explicit_map_null(members, edges, null_size, seed):
    """Draw every similarity explicitly and sort each full list, as a reference for `random_map`."""
    rng = np.random.default_rng(seed)
    shared = rng.random((null_size, len(edges)))
    total = np.zeros(null_size)
    for i, (num_pos, num_neg) in enumerate(members):
        mine = [e for e, pair in enumerate(edges) if i in pair]
        private = rng.random((null_size, num_pos - len(mine) + num_neg))
        vals = np.concatenate([shared[:, mine], private], axis=1)
        labels = np.r_[np.ones(num_pos), np.zeros(num_neg)]
        rel = labels[np.argsort(-vals, axis=1)]
        precision = np.cumsum(rel, axis=1) / np.arange(1, num_pos + num_neg + 1)
        total += (precision * rel).sum(axis=1) / num_pos
    return total / len(members)


def scalar_nulls(plan, size, start):
    """Return every signature's samples from the scalar sampler, one at a time."""
    width = max(int(np.max(plan[1])), int(np.max(np.diff(plan[3]))), 1)
    ev, vals = np.empty(width), np.empty(width)
    n_sig = len(plan[0]) - 1
    return np.array(
        [
            [joint.joint_sample(s, start + j, *plan, ev, vals) for j in range(size)]
            for s in range(n_sig)
        ]
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_vectorized_matches_scalar_draws(backend):
    """Each backend returns the scalar sampler's samples, bit for bit."""
    plan = joint.joint_plan([joint.canonical_signature(*sig) for sig in SIGNATURES], 7)
    got = joint.joint_nulls(plan, 300, start=2**33 - 100, backend=backend)
    np.testing.assert_array_equal(got, scalar_nulls(plan, 300, 2**33 - 100))


def random_signatures(rng, count):
    """Signatures of 1-6 members with random pair counts and edge sets."""
    sigs = set()
    while len(sigs) < count:
        n = int(rng.integers(1, 7))
        edges = [
            (i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.6
        ]
        degree = np.bincount(np.ravel(edges), minlength=n) if edges else np.zeros(n)
        members = [
            (int(d + rng.integers(0 if d else 1, 60)), int(rng.integers(0, 5000)))
            for d in degree
        ]
        sigs.add(joint.canonical_signature(members, edges))
    return sorted(sigs)


def test_numba_matches_numpy_draws():
    """Numba's sample of every (signature, j) is NumPy's, bit for bit.

    The signatures cover both binomial branches (inversion and BTRS), insertion
    and quick sorts, and counters on both sides of the 32-bit word boundary.
    """
    pytest.importorskip("numba")
    sigs = sorted(
        {joint.canonical_signature(*sig) for sig in SIGNATURES}
        | set(random_signatures(np.random.default_rng(3), 40))
    )
    plan = joint.joint_plan(sigs, 2**64 - 5)
    start = 2**32 - 1000
    numpy = joint.joint_nulls(plan, 3000, start, backend="numpy")
    numba = joint.joint_nulls(plan, 3000, start, backend="numba")
    assert numba.shape == (len(sigs), 3000)
    np.testing.assert_array_equal(numba, numpy)
    rows = slice(len(sigs) - 2, 3, -5)  # any slice of signatures
    np.testing.assert_array_equal(
        joint.joint_nulls(plan, 3000, start, rows, backend="numba"), numpy[rows]
    )


@pytest.mark.parametrize("batch_bytes", [8 * 200 * 2, 8 * 200 * 5, 2**26])
def test_numba_samples_batches_of_signatures(batch_bytes, monkeypatch):
    """Numba samples a chunk of a batch of used signatures per launch.

    Batches of 2, 5 or all 11 used signatures (signature 0 has no group)
    over 3 chunks give the NumPy backend's p-values.
    """
    pytest.importorskip("numba")
    from copairs.nulls import _numba

    sigs = random_signatures(np.random.default_rng(8), 12)
    sig_ix = np.repeat(np.arange(1, len(sigs)), 2)
    scores = np.random.default_rng(2).random(len(sig_ix)) / 2
    expected = joint.joint_pvalues(scores, sig_ix, sigs, 500, 4, backend="numpy")
    launches = []
    kernel = _numba.joint_nulls

    def recorded(*args):
        launches.append(args[-3].tolist())  # the signatures
        kernel(*args)

    monkeypatch.setattr(_numba, "joint_nulls", recorded)
    monkeypatch.setattr(joint, "_CHUNK", 200)  # chunks of 200, 200 and 100
    monkeypatch.setattr(joint, "_BATCH_BYTES", batch_bytes)
    got = joint.joint_pvalues(scores, sig_ix, sigs, 500, 4, backend="numba")
    np.testing.assert_array_equal(got, expected)
    batch = batch_bytes // (8 * 200)
    used = list(range(1, len(sigs)))
    batches = [used[b : b + batch] for b in range(0, len(used), batch)]
    assert launches == batches * 3


def test_numba_joint_scratch_ignores_unselected_signature():
    """Allocating scratch for a selected signature uses its own counts."""
    numba = pytest.importorskip("numba")
    small = joint.canonical_signature([(1, 29)], [])
    n_edges = 4096
    large = joint.canonical_signature(
        [(1_000_000, 0)] + [(1, 29)] * n_edges,
        [(0, i) for i in range(1, n_edges + 1)],
    )
    plans = [
        joint.joint_plan(signatures, 7) for signatures in ([small], [large, small])
    ]
    rows = slice(-1, None)
    expected = joint.joint_nulls(plans[0], 4, rows=rows, backend="numpy")

    def measure(plan):
        tracemalloc.start()
        try:
            samples = joint.joint_nulls(plan, 4, rows=rows, backend="numba")
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        np.testing.assert_array_equal(samples, expected)
        return peak

    previous_threads = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        for plan in plans:
            joint.joint_nulls(plan, 4, rows=rows, backend="numba")
        small_peak, expanded_peak = (measure(plan) for plan in plans)
    finally:
        numba.set_num_threads(previous_threads)
    # Allow call overhead, well below either unselected scratch array's size.
    assert expanded_peak <= small_peak + 8192, (small_peak, expanded_peak)


@pytest.mark.parametrize(
    "rows", [slice(None, None, 2), slice(None, None, -1), slice(5, 1, -2), slice(1, 3)]
)
def test_rows_take_any_slice(rows):
    """``rows`` selects signatures as indexing a list with that slice does."""
    plan = joint.joint_plan([joint.canonical_signature(*sig) for sig in SIGNATURES], 7)
    every = joint.joint_nulls(plan, 50, start=3)
    np.testing.assert_array_equal(joint.joint_nulls(plan, 50, 3, rows), every[rows])


def test_chunks_bound_the_per_sample_arrays(monkeypatch):
    """Samples per vectorized call shrink with edges and positives; draws do not change."""
    complete = [(i, j) for i in range(10) for j in range(i + 1, 10)]
    sigs = [
        joint.canonical_signature([(9, 40)] * 10, complete),  # 45 edges
        joint.canonical_signature([(90, 30), (3, 30)], [(0, 1)]),  # 90 positives
        joint.canonical_signature(*SIGNATURES[3]),
    ]
    plan = joint.joint_plan(sigs, 5)
    expected = joint.joint_nulls(plan, 500, start=11, backend="numpy")
    sizes = []
    full = joint._joint_null_np

    def spy(plan, s, start, size):
        n_edge = plan[3][s + 1] - plan[3][s]
        width = max(n_edge, int(plan[1][plan[0][s] : plan[0][s + 1]].max()))
        sizes.append(size * width)
        return full(plan, s, start, size)

    monkeypatch.setattr(joint, "_joint_null_np", spy)
    monkeypatch.setattr(joint, "_CHUNK_ELEMENTS", 2**9, raising=False)

    def unexpected_backend_probe():
        pytest.fail("the default joint null should use NumPy directly")

    monkeypatch.setattr(backend_module, "cpu_backends", unexpected_backend_probe)
    got = joint.joint_nulls(plan, 500, 11, slice(None))
    np.testing.assert_array_equal(got, expected)
    assert max(sizes) <= 2**9
    p = joint.joint_pvalues(np.full(3, 0.3), np.arange(3), sigs, 500, 5, False)
    assert max(sizes) <= 2**9 and 0 < p.min() and p.max() <= 1
    singleton = joint.group_pvalues(
        [0.3], [np.array([0])], np.array([3]), np.array([100]), 500, 5,
        None, None, False,
    )  # fmt: skip
    np.testing.assert_array_equal(singleton, p[2:])


def test_joint_batches_are_lazy(monkeypatch):
    """Start sampling before scheduling later chunks and count every batch."""
    monkeypatch.setattr(joint, "_CHUNK", 16)
    sigs = [joint.canonical_signature(*sig) for sig in SIGNATURES[:3]]
    null_size = 37
    args = (np.array([0.2, 0.3]), [0, 2], sigs, null_size, 5)
    expected = joint.joint_pvalues(*args)
    chunks = joint.chunks
    scheduled = []

    def record_chunks(size, limit):
        for start, width in chunks(size, limit):
            if size == null_size:
                scheduled.append(start)
            yield start, width

    def check_progress(work, total, *_):
        assert not scheduled
        seen = []
        for item in work:
            assert item[0] == scheduled[-1]
            seen.append(item[0])
            yield item
        assert seen == [0, 0, 16, 16, 32, 32]
        assert total == len(seen)

    monkeypatch.setattr(joint, "chunks", record_chunks)
    monkeypatch.setattr(joint, "progress", check_progress)
    np.testing.assert_array_equal(joint.joint_pvalues(*args), expected)


@pytest.mark.parametrize("backend", BACKENDS)
def test_pvalue_hits_match_scalar_draws(backend, monkeypatch):
    """Joint p-values count exactly the scalar samples at or above each score.

    Half the scores are atoms of the null, which count as ties.
    """
    monkeypatch.setattr(joint, "_CHUNK", 64)  # several chunks per signature
    sigs = [joint.canonical_signature(*sig) for sig in SIGNATURES[:4]]
    sig_ix = np.array([0, 0, 1, 2, 3, 1, 0, 1, 2, 3, 3, 2])
    null = scalar_nulls(joint.joint_plan(sigs, 11), 400, 0)
    scores = np.array([0.1, 0.07, 0.3, 0.5, 0.02, 0.2] + [0.0] * 6)
    scores[6:] = null[sig_ix[6:], [3, 50, 101, 222, 307, 399]]  # null atoms
    p = joint.joint_pvalues(scores, sig_ix, sigs, 400, seed=11, backend=backend)
    hits = (null[sig_ix] >= common.tie_thresholds(scores)[:, None]).sum(axis=1)
    np.testing.assert_array_equal(p, (hits + 1) / 401)


@pytest.mark.parametrize("backend", BACKENDS)
def test_joint_pvalues_preserve_missing_observations(backend):
    """Missing scores preserve NaN and leave the finite result independent."""
    signature = joint.canonical_signature([(2, 29)], [])
    scores = np.array([np.nan, 0.5])
    args = ([signature], 999, 1)
    got = joint.joint_pvalues(scores, [0, 0], *args, backend=backend)
    reference = joint.joint_pvalues(scores, [0, 0], *args, backend="numpy")
    np.testing.assert_array_equal(np.isnan(got), [True, False])
    np.testing.assert_array_equal(got, reference)
    np.testing.assert_array_equal(
        got[1:], joint.joint_pvalues(scores[1:], [0], *args, backend=backend)
    )


def test_log_is_accurate_and_vectorizes_exactly():
    """The series logarithm is within a few ulp and identical elementwise."""
    rng = np.random.default_rng(0)
    x = np.concatenate(
        [rng.random(5000), np.exp(rng.normal(0, 30, 5000)), [1.0, 0.5, 2.0, 5e-324]]
    )
    got = joint._log_np(x)
    np.testing.assert_array_equal(got, [joint._log(float(v)) for v in x])
    exact = np.log(x.astype(np.longdouble))
    assert (np.abs(got - exact) <= 4 * np.spacing(np.abs(got))).all()
    assert joint._log(0.0) == -math.inf and joint._log_np(np.zeros(1))[0] == -np.inf


@pytest.mark.parametrize(
    "n, p",
    [(5, 0.3), (40, 0.1), (100, 0.5), (1000, 0.03), (1000, 0.9), (7, 0.99)],
)
def test_binomial_matches_scipy(n, p):
    """The counter-based binomial (inversion and BTRS branches) has the right law."""
    j = np.arange(20_000, dtype=np.uint64)
    c0, c1 = j & joint.M32, j >> joint.S32
    key = (np.uint64(1), np.uint64(2))
    draws, blocks = joint._binomial_np(
        np.full(len(j), n), np.full(len(j), p), c0, c1, np.full(len(j), 3), 0, *key
    )
    scalar = [joint.binomial(n, p, c0[i], c1[i], 3, 0, *key) for i in range(500)]
    assert [tuple(map(int, d)) for d in scalar] == list(zip(draws[:500], blocks[:500]))
    ks = np.arange(n + 1)
    expected = stats.binom.pmf(ks, n, p) * len(draws)
    observed = np.bincount(draws, minlength=n + 1)
    keep = expected > 5
    chi2 = ((observed[keep] - expected[keep]) ** 2 / expected[keep]).sum()
    assert stats.chi2.sf(chi2, keep.sum() - 1) > 1e-3


@pytest.mark.parametrize("conf", [(3, 100), (1, 30), (20, 50)])
def test_singleton_is_the_ap_null(conf):
    """A group of one member follows the AP null of its configuration."""
    got = null_of([conf], [], 200_000)
    ref = ap_nulls([[conf[0], conf[0] + conf[1]]], 200_000, seed=1, dtype=np.float64)[0]
    assert stats.ks_2samp(got, ref).pvalue > 1e-3


@pytest.mark.parametrize("members, edges", SIGNATURES[:3] + [([(2, 4)] * 2, [(0, 1)])])
def test_matches_numpy_reference(members, edges):
    """The sampler has the law of `random_map` (#151's sampler)."""
    got = null_of(members, edges, 100_000)
    ref = random_map(members, edges, 100_000, seed=4)
    assert stats.ks_2samp(got, ref).pvalue > 1e-3


@pytest.mark.parametrize("members, edges", SIGNATURES[:3])
def test_reference_matches_explicit_simulation(members, edges):
    """`random_map`'s gaps reproduce drawing every similarity explicitly."""
    fast = random_map(members, edges, 50_000, seed=3)
    slow = explicit_map_null(members, edges, 50_000, seed=4)
    assert stats.ks_2samp(fast, slow).pvalue > 1e-3


def test_replicate_moments():
    """Mean and sd of four replicates with 3 positives among 103 (closed forms)."""
    got = null_of([(3, 100)] * 4, COMPLETE4, 400_000)
    assert abs(got.mean() - 0.069263) < 3e-4
    assert abs(got.std() - 0.049071) < 3e-4


def test_atom_of_two_members():
    """Perfect retrieval of two replicates among 4 controls has probability 1/9."""
    got = null_of([(1, 4)] * 2, [(0, 1)], 200_000)
    rate = np.mean(got >= 1 - 1e-12)
    assert abs(rate - 1 / 9) < 4 * np.sqrt(1 / 9 * 8 / 9 / 200_000)


def test_stream_is_reproducible(monkeypatch):
    """Samples depend only on (seed, signature, index), not chunking or rows."""
    sigs = [
        joint.canonical_signature([(3, 20)] * 4, COMPLETE4),
        joint.canonical_signature([(1, 5), (2, 9)], [(0, 1)]),
    ]
    plan = joint.joint_plan(sigs, 7)
    full = joint.joint_nulls(plan, 1000)
    np.testing.assert_array_equal(full[:, 300:700], joint.joint_nulls(plan, 400, 300))
    np.testing.assert_array_equal(
        full[1:], joint.joint_nulls(plan, 1000, rows=slice(1, 2))
    )
    alone = joint.joint_plan(sigs[1:], 7)
    np.testing.assert_array_equal(full[1], joint.joint_nulls(alone, 1000)[0])
    monkeypatch.setattr(joint, "_CHUNK", 64)
    np.testing.assert_array_equal(full, joint.joint_nulls(plan, 1000))
    other = joint.joint_nulls(joint.joint_plan(sigs, 8), 1000)
    assert not np.array_equal(full, other)


def test_canonical_signature_ignores_member_order():
    """Replicate groups listing the same members in another order share a null."""
    a = joint.canonical_signature([(3, 100), (3, 99), (3, 100), (3, 100)], COMPLETE4)
    b = joint.canonical_signature([(3, 99), (3, 100), (3, 100), (3, 100)], COMPLETE4)
    assert a == b
    path = [(0, 1), (1, 2)]
    c = joint.canonical_signature([(1, 9), (2, 9), (1, 8)], path)
    d = joint.canonical_signature([(1, 8), (2, 9), (1, 9)], path)
    assert c != d  # not complete: member order carries the structure


def test_joint_pvalues_counts_ties():
    """Two perfect replicates among 100 profiles: P(mAP >= 1) = 1/199."""
    sig = joint.canonical_signature([(1, 99)] * 2, [(0, 1)])
    p = joint.joint_pvalues(np.array([1.0, 1.0]), [0, 0], [sig], 200_000, seed=0)
    assert p[0] == p[1]
    assert abs(p[0] - 1 / 199) < 5 * np.sqrt(1 / 199 / 200_000)


def test_plan_validates():
    """Edges outside the group or beyond a member's positives are rejected."""
    with pytest.raises(ValueError, match="distinct members"):
        joint.joint_plan([(((1, 3), (1, 3)), ((0, 0),))], 0)
    with pytest.raises(ValueError, match="positive pairs inside the group"):
        joint.joint_plan([(((1, 3), (1, 3), (1, 3)), ((0, 1), (0, 2), (1, 2)))], 0)
    with pytest.raises(ValueError, match="sig_ix must index"):
        joint.joint_pvalues(np.array([0.5]), [1], [((((1, 3),), ()))], 10, 0)


def test_stream_keys_are_pinned():
    """Both nulls key their streams with common.stream_key; its derivation is fixed."""
    sig = joint.canonical_signature([(1, 5), (2, 9)], [(0, 1)])
    k0, k1 = joint.signature_keys(7, [sig])
    assert (int(k0[0]), int(k1[0])) == common.stream_key(7, sig)
    assert common.stream_key(7, sig) == (1817989492, 2765743222)
    assert permutation.group_key(3, [12, 4, 7]) == common.stream_key(3, (4, 7, 12))
    assert common.stream_key(3, (4, 7, 12)) == (1999174365, 1542470604)


@pytest.mark.parametrize("n", [0, 1, 2, 31, 32, 33, 100])
def test_head_sort_sorts_the_head_only(n):
    """The kernels' head sort sorts vals[:n] by insertion up to its threshold, beyond it too."""
    vals = np.random.default_rng(n).random(n + 4)
    head, tail = np.sort(vals[:n]), vals[n:].copy()
    common.make_head_sort(32)(vals, n)
    np.testing.assert_array_equal(vals[:n], head)
    np.testing.assert_array_equal(vals[n:], tail)
