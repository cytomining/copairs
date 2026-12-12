"""Affinity-aware pool defaults and explicit AP worker limits."""

import os
from multiprocessing.pool import ThreadPool

import numpy as np
import pandas as pd
import pytest

from copairs import compute, _parallel
from copairs.map import multilabel, average_precision
from copairs.nulls import sampler


def test_affinity_and_python_cpu_cap(monkeypatch):
    """Use the smaller CPU limit and observe affinity changes without caching."""
    monkeypatch.setattr(os, "cpu_count", lambda: 96)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 96, raising=False)
    monkeypatch.setattr(
        os, "sched_getaffinity", lambda pid: {1, 3, 5, 7}, raising=False
    )
    assert _parallel.available_cpu_count() == sampler._numpy_workers() == 4
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2)
    assert _parallel.available_cpu_count() == sampler._numpy_workers() == 2
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {1})
    assert _parallel.available_cpu_count() == sampler._numpy_workers() == 1


def test_unavailable_affinity_fallbacks(monkeypatch):
    """Fall back to process count, host count, then one worker."""
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 3, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    assert _parallel.available_cpu_count() == 3
    monkeypatch.delattr(os, "process_cpu_count", raising=False)
    assert _parallel.available_cpu_count() == 8
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert _parallel.available_cpu_count() == 1


@pytest.fixture
def pools(monkeypatch):
    """Record real pool sizes while executing the work."""
    sizes = []

    def recorded(size):
        sizes.append(size)
        return ThreadPool(size)

    monkeypatch.setattr(compute, "ThreadPool", recorded)
    monkeypatch.setattr(compute, "available_cpu_count", lambda: 4)
    return sizes


def test_pool_capped_by_item_count(pools):
    """A worker limit larger than the workload still processes each item once."""
    seen = []
    compute.parallel_map(seen.append, np.arange(3), False, max_workers=100)
    assert pools == [3]
    assert sorted(seen) == [0, 1, 2]


@pytest.mark.parametrize("multi", [False, True])
def test_public_ap_workers_preserve_scores(pools, multi):
    """Both public AP entry points forward the limit without changing results."""
    meta = pd.DataFrame({"group": np.repeat(np.arange(4), 4)})
    feats = np.random.default_rng(12).normal(size=(len(meta), 5))
    fn = multilabel.average_precision if multi else average_precision
    extra = {}
    if multi:
        meta["group"] = meta["group"].map(lambda value: [str(value)])
        extra["multilabel_col"] = "group"
    results = []
    for workers, expected in [(None, 4), (1, 1)]:
        pools.clear()
        result = fn(
            meta,
            feats,
            ["group"],
            [],
            [],
            ["group"],
            batch_size=2,
            progress_bar=False,
            max_workers=workers,
            **extra,
        )
        assert pools and set(pools) == {expected}
        result.attrs.clear()
        results.append(result)
    pd.testing.assert_frame_equal(*results, check_exact=True)


@pytest.mark.parametrize("size", [-1, 0, True, 1.5])
def test_invalid_similarity_batch_size(size):
    """A skipped batch must never return uninitialized scores."""
    fn = compute.get_similarity_fn("euclidean", progress_bar=False)
    feats = np.array([[0.0], [1.0]])
    pairs = np.array([[0, 1]])
    np.testing.assert_array_equal(fn(feats, pairs, np.int64(1)), [0.5])
    with pytest.raises(ValueError, match="batch_size"):
        fn(feats, pairs, size)


@pytest.mark.parametrize("multi", [False, True])
def test_public_ap_validates_batch_size(multi):
    """Reject an invalid step before matching or constructing a null callback."""
    labels = list("aabb")
    fn = multilabel.average_precision if multi else average_precision
    if multi:
        labels = [[label] for label in labels]
    extra = {"multilabel_col": "group"} if multi else {}
    with pytest.raises(ValueError, match="batch_size"):
        fn(
            pd.DataFrame({"group": labels}),
            np.eye(4),
            ["group"],
            [],
            [],
            ["group"],
            batch_size=-1,
            **extra,
        )
