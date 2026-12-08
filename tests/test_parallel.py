"""Affinity-aware pool defaults and explicit AP worker limits."""

import os
from multiprocessing.pool import ThreadPool

import numpy as np
import pandas as pd
import pytest

from copairs import compute, _parallel
from copairs.map import multilabel, average_precision
from copairs.nulls import sampler
from tests.helpers import run_isolated


def test_affinity_wins_over_host_count(monkeypatch):
    """A four-CPU allocation on a 96-core node reports four, without caching."""
    monkeypatch.setattr(os, "cpu_count", lambda: 96)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 96, raising=False)
    monkeypatch.setattr(
        os, "sched_getaffinity", lambda pid: {1, 3, 5, 7}, raising=False
    )
    assert _parallel.available_cpu_count() == sampler._numpy_workers() == 4
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {1})
    assert _parallel.available_cpu_count() == sampler._numpy_workers() == 1


@pytest.mark.parametrize("failure", [None, OSError, NotImplementedError])
@pytest.mark.parametrize(
    "process,host,expected", [(3, 96, 3), (None, 8, 8), (None, None, 1)]
)
def test_unavailable_affinity_fallbacks(monkeypatch, failure, process, host, expected):
    """Unsupported or failing OS probes fall back safely across platforms."""
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    if failure is not None:

        def unavailable(pid):
            raise failure

        monkeypatch.setattr(os, "sched_getaffinity", unavailable, raising=False)
    monkeypatch.setattr(os, "process_cpu_count", lambda: process, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: host)
    assert _parallel.available_cpu_count() == expected


def test_older_python_and_empty_affinity(monkeypatch):
    """An empty affinity mask and absent process count cannot create zero workers."""
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(), raising=False)
    monkeypatch.delattr(os, "process_cpu_count", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    assert _parallel.available_cpu_count() == 2
    monkeypatch.setattr(os, "cpu_count", lambda: 0)
    assert _parallel.available_cpu_count() == 1


@pytest.fixture
def pools(monkeypatch):
    """Record real pool sizes, retaining actual execution and exceptions."""
    sizes = []

    def recorded(size):
        sizes.append(size)
        return ThreadPool(size)

    monkeypatch.setattr(compute, "ThreadPool", recorded)
    monkeypatch.setattr(compute, "available_cpu_count", lambda: 4)
    return sizes


@pytest.mark.parametrize(
    "workers,count,expected",
    [(None, 96, [4]), (2, 96, [2]), (100, 3, [3]), (1, 8, [1]), (None, 0, [])],
)
def test_pool_size_and_complete_execution(pools, workers, count, expected):
    """Automatic/explicit limits process each item once, including empty input."""
    seen = []
    compute.parallel_map(seen.append, np.arange(count), False, max_workers=workers)
    assert pools == expected
    assert sorted(seen) == list(range(count))


def test_pool_exception_propagates(pools):
    """Worker errors still reach the caller."""

    def fail(item):
        raise RuntimeError("batch failed")

    with pytest.raises(RuntimeError, match="batch failed"):
        compute.parallel_map(fail, [0, 1], False, max_workers=1)


@pytest.mark.parametrize("workers", [0, -1, 1.5, True, np.bool_(False), "2"])
def test_invalid_workers_rejected_even_for_empty_input(workers):
    """Worker limits use the same positive-integer convention as mAP."""
    with pytest.raises(ValueError, match="max_workers"):
        compute.parallel_map(lambda item: None, [], False, max_workers=workers)
    with pytest.raises(ValueError, match="max_workers"):
        compute.get_similarity_fn("cosine", max_workers=workers)


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("distance", ["cosine", "hamming"])
@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_public_ap_workers_preserve_scores(pools, multi, distance, backend):
    """Both public AP entry points forward the limit without changing results."""
    if backend == "numba":
        pytest.importorskip("numba")
    meta = pd.DataFrame({"group": np.repeat(np.arange(4), 4)})
    feats = np.random.default_rng(12).normal(size=(len(meta), 5))
    fn = multilabel.average_precision if multi else average_precision
    extra = {}
    if multi:
        meta["group"] = meta["group"].map(lambda value: [str(value)])
        extra["multilabel_col"] = "group"
    results = []
    for workers, expected in [(None, 4), (np.int64(2), 2), (1, 1)]:
        pools.clear()
        result = fn(
            meta,
            feats,
            ["group"],
            [],
            [],
            ["group"],
            batch_size=2,
            distance=distance,
            backend=backend,
            progress_bar=False,
            max_workers=workers,
            **extra,
        )
        if backend == "numba" and distance == "cosine":
            assert pools == []  # Dedicated kernels keep their own thread settings.
        else:
            assert pools and set(pools) == {expected}
        result.attrs.clear()
        results.append(result)
    for result in results[1:]:
        pd.testing.assert_frame_equal(results[0], result, check_exact=True)


@pytest.mark.skipif(
    not hasattr(os, "sched_setaffinity"), reason="Linux CPU affinity required"
)
def test_real_affinity_in_child():
    """Exercise a real cpuset restriction without changing the test runner."""
    result = run_isolated("""
import os
from copairs import compute
from copairs._parallel import available_cpu_count
from copairs.nulls.sampler import _numpy_workers
cpus = sorted(os.sched_getaffinity(0))[:2]
os.sched_setaffinity(0, cpus)
assert available_cpu_count() == _numpy_workers() == len(cpus)
original = compute.ThreadPool
sizes = []
def pool(size):
    sizes.append(size)
    return original(size)
compute.ThreadPool = pool
seen = []
compute.parallel_map(seen.append, list(range(8)), False)
assert sizes == [len(cpus)], sizes
assert sorted(seen) == list(range(8))
""")
    assert result.returncode == 0, result.stderr
