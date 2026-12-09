"""Tests for the replicating module."""

import numpy as np
import pandas as pd
import pytest
from numpy.random import default_rng

from copairs import Matcher
from tests.helpers import create_dframe
from copairs.replicating import (
    corr_from_pairs,
    correlation_test,
    corr_between_replicates,
    correlation_test_from_pairs,
)

SEED = 0


def test_corr_between_replicates():
    """Test calculating correlation between replicates."""
    rng = default_rng(SEED)
    num_samples = 10
    X = rng.normal(size=[num_samples, 6])
    meta = create_dframe(5, num_samples)
    corr_between_replicates(X, meta, sameby=["c"], diffby=["p", "w"])


def test_correlation_test():
    """Test correlation test."""
    rng = default_rng(SEED)
    num_samples = 10
    X = rng.normal(size=[num_samples, 6])
    meta = create_dframe(5, num_samples)
    result = correlation_test(X, meta, sameby=["c"], diffby=["p", "w"])
    result.percent_score_left()
    result.percent_score_right()
    result.percent_score_both()


@pytest.mark.parametrize(("override", "width"), [(None, 4), (10, 10)])
def test_correlation_tests_agree_on_null_sample_width(override, width):
    """Generated and precomputed null pairs use the same sample width."""
    sameby = ["compound", "dose"]
    diffby = ["plate"]
    profiles_per_group = 5
    n_samples = 12
    meta = pd.DataFrame(
        {
            "compound": np.repeat(["a", "b", "c"], profiles_per_group),
            "dose": np.repeat([1, 2, 3], profiles_per_group),
            "plate": np.tile(np.arange(profiles_per_group), 3),
        }
    )
    feats = default_rng(SEED).normal(size=(len(meta), 6))
    matcher = Matcher(meta, sameby + diffby, seed=0)
    observed_pairs = matcher.get_all_pairs(sameby, diffby, original_index=False)
    null_pairs = [
        matcher.sample_null_pair(sameby + diffby) for _ in range(n_samples * width)
    ]
    stats, n_profiles = corr_between_replicates(feats, meta, sameby, diffby, False)
    assert n_profiles == 5
    np.testing.assert_array_equal(stats["count"], [10, 10, 10])

    kwargs = {} if override is None else {"null_pairs_per_sample": override}
    generated = correlation_test(
        feats, meta, sameby, diffby, n_samples, False, **kwargs
    )
    precomputed = correlation_test_from_pairs(
        feats, observed_pairs, null_pairs, sameby, False, **kwargs
    )
    assert len(precomputed.null_dist) == n_samples
    np.testing.assert_array_equal(generated.null_dist, precomputed.null_dist)


def test_corr_from_pairs():
    """Test calculating correlation from a list of named pairs."""
    num_samples = 10
    sameby = ["c"]
    diffby = ["p", "w"]
    rng = default_rng(SEED)
    X = rng.normal(size=[num_samples, 6])
    meta = create_dframe(5, num_samples)
    matcher = Matcher(meta, sameby + diffby, seed=0)
    pairs = matcher.get_all_pairs(sameby, diffby)
    corr_from_pairs(X, pairs, sameby)
