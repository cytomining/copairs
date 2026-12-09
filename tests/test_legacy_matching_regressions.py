"""Regression tests for the legacy matching and correlation APIs."""

import numpy as np
import pandas as pd
import pytest

from copairs import Matcher, MatcherMultilabel
from copairs.matching import UnpairedException
from copairs.replicating import (
    CorrelationTestResult,
    corr_from_pairs,
    corr_between_replicates,
    correlation_test_from_pairs,
)


def test_replicate_features_follow_row_positions():
    """Metadata index labels do not choose feature rows."""
    meta = pd.DataFrame({"c": ["a", "a", "b", "b"], "plate": [0, 1, 0, 1]})
    feats = np.array([[0, 1, 2], [0, 1, 2], [2, 1, 0], [2, 1, 0]], dtype=float)
    for index in ([0, 2, 1, 3], [10, 20, 30, 40]):
        stats, width = corr_between_replicates(
            feats, meta.set_axis(index), ["c"], ["plate"], progress_bar=False
        )
        np.testing.assert_allclose(stats["median"], [1.0, 1.0])
        assert width == 2


def test_replicate_correlation_requires_known_different_plates():
    """Exclude a profile whose unknown plate cannot establish a replicate."""
    meta = pd.DataFrame({"c": ["a"] * 3, "plate": ["P1", "P2", None]})
    feats = np.array([[0, 1, -1], [1, -1, 0], [1, 0, -1]], dtype=float)
    stats, width = corr_between_replicates(feats, meta, ["c"], ["plate"], False)
    assert stats.loc["a", "median"] == pytest.approx(-0.5)
    assert stats.loc["a", "count"] == 1
    assert width == 2


def test_replicate_group_keys_and_endpoint_counts():
    """Compound groups remain distinct and both pair endpoints are counted."""
    feats = np.tile([0.0, 1.0, 2.0], (7, 1))
    pairs = {
        ("a_b", "c"): [(0, 1), (0, 2), (0, 3)],
        ("a", "b_c"): [(4, 5)],
        ("a", 1): [(5, 6)],
    }
    stats, width = corr_from_pairs(feats, pairs, ["c", "dose"], progress_bar=False)
    assert set(stats.index) == set(pairs)
    assert stats["count"].sum() == 5
    assert width == 2

    _, width = corr_from_pairs(feats, {"a": pairs[("a_b", "c")]}, ["c"], False)
    assert width == 4


def test_correlation_null_uses_the_pair_count():
    """Stored null pairs keep their old widths unless a caller overrides it."""
    feats = np.tile([0.0, 1.0, 2.0], (4, 1))
    observed = {"a": [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]}
    null = [(0, 1)] * 12

    result = correlation_test_from_pairs(feats, observed, null, ["c"], False)
    assert len(result.null_dist) == 4
    result = correlation_test_from_pairs(
        feats, observed, null, ["c"], False, null_pairs_per_sample=6
    )
    assert len(result.null_dist) == 2
    with pytest.raises(ValueError, match="multiple"):
        correlation_test_from_pairs(feats, observed, null[:-1], ["c"], False)


def test_correlation_without_observed_pairs():
    """Reject an observed distribution with no pairs explicitly."""
    with pytest.raises(UnpairedException, match="replicate pairs"):
        corr_from_pairs(np.empty((0, 2)), {"a": []}, ["c"], False)


def test_wasserstein_distance_ignores_nan():
    """Compare the available correlation values on both sides."""
    stats = pd.DataFrame({"median": [0.0, float("nan"), 1.0]})
    result = CorrelationTestResult(stats, pd.Series([float("nan"), 0.0, 0.5]))
    assert result.wasserstein_distance() == pytest.approx(0.25)


@pytest.mark.parametrize("diffby", [["a", "b"], {"all": ["a"], "any": ["b", "c"]}])
def test_matcher_empty_pairs_with_multiple_rules(diffby):
    """Empty intermediate pair arrays remain valid."""
    meta = pd.DataFrame({"a": [0, 0], "b": [1, 1], "c": [2, 3]})
    matcher = Matcher(meta, list(meta), seed=0)
    assert matcher.get_all_pairs([], diffby) == {None: []}


def test_matcher_requires_all_and_any():
    """An empty all-match set cannot admit any-match pairs."""
    meta = pd.DataFrame({"a": [0, 1], "b": [0, 0], "c": [0, 0]})
    matcher = Matcher(meta, list(meta), seed=0)
    assert matcher.get_all_pairs({"all": ["a"], "any": ["b", "c"]}, []) == {}


def test_matcher_sameby_any_returns_canonical_pairs():
    """The any union merges a shared pair even if orientations differ."""
    meta = pd.DataFrame({"a": range(9), "b": range(9)})
    meta.loc[[1, 8], "a"] = 1
    shared = [1, 2, 3, 4, 8]
    meta.loc[shared, "b"] = 1
    matcher = Matcher(meta, list(meta), seed=0)
    observed = matcher.get_all_pairs({"any": ["a", "b"]}, [])[None]
    expected = [(a, b) for a in shared for b in shared if a < b]
    assert observed == expected


def test_matcher_composite_keys_allow_punctuation():
    """Keep key values in requested column order and name valid fields."""
    meta = pd.DataFrame({"c": [2, 2, 2], "plate-id": [3, 3, 4]})
    matcher = Matcher(meta, list(meta), seed=0)
    pairs = matcher.get_all_pairs(["c", "plate-id"], [])
    assert pairs == {(2, 3): [(0, 1)]}
    assert next(iter(pairs)).c == 2


@pytest.mark.parametrize("multilabel", [False, True], ids=["scalar", "multilabel"])
def test_matcher_diffby_requires_known_different_values(multilabel):
    """Apply known-only inequality in every enumeration and sampling path."""
    meta = pd.DataFrame(
        {
            "g": [0] * 6,
            "d1": [pd.NA, "x", "y", pd.NA, "x", np.nan],
            "d2": ["P", "P", "Q", "R", "Q", np.nan],
            "d3": [0] * 6,
            "t": [["a"]] * 6,
        }
    )
    if multilabel:
        matcher = MatcherMultilabel(meta, list(meta), "t", seed=0)
    else:
        columns = [col for col in meta if col != "t"]
        matcher = Matcher(meta, columns, seed=0)

    any_different = {
        (0, 2),
        (0, 3),
        (0, 4),
        (1, 2),
        (1, 3),
        (1, 4),
        (2, 3),
        (2, 4),
        (3, 4),
    }
    for diffby, expected in (
        (["d1"], {(1, 2), (2, 4)}),
        (["d1", "d2"], {(1, 2)}),
        ({"any": ["d1", "d2"]}, any_different),
        ({"all": ["d1"], "any": ["d2", "d3"]}, {(1, 2)}),
    ):
        for sameby, group in ((["g"], 0), ([], None)):
            pairs = matcher.get_all_pairs(sameby, diffby)[group]
            assert {tuple(sorted(pair)) for pair in pairs} == expected
        for _ in range(20):
            pair = matcher.sample_null_pair(diffby, n_tries=100)
            assert tuple(sorted(pair)) in expected


def test_multilabel_matcher_distinguishes_missing_label_sets_from_empty_sets():
    """A missing label set is unknown, while an empty set has no shared labels."""
    meta = pd.DataFrame({"t": [None, [], [None, "a"], ["a"], pd.NA]})
    matcher = MatcherMultilabel(meta, list(meta), "t", seed=0)
    assert matcher.get_all_pairs([], ["t"]) == {None: [(1, 2), (1, 3)]}
    assert matcher.get_all_pairs(["t"], []) == {"a": [(2, 3)]}
    pairs = matcher.get_null_pairs(["t"], 50, progress_bar=False)
    assert {tuple(sorted(pair)) for pair in pairs} == {(1, 2), (1, 3)}


@pytest.mark.parametrize("diffby", [["plate"], {"any": ["plate", "well"]}])
def test_matcher_null_skips_anchors_with_only_missing_values(diffby):
    """Spend retries on profiles whose known values could satisfy the rules."""
    meta = pd.DataFrame({"plate": [None] * 98 + ["P1", "P2"], "well": pd.NA})
    matcher = Matcher(meta, list(meta), seed=0)
    assert set(matcher.sample_null_pair(diffby)) == {98, 99}


def test_multilabel_matcher_maps_unique_profiles():
    """Group exploded rows by distinct profile before returning index labels."""
    meta = pd.DataFrame(
        {"g": [0, 0, 0], "t": [["x", "y"], ["x", "z"], ["w"]]},
        index=["row-a", "row-b", "row-c"],
    )
    matcher = MatcherMultilabel(meta, list(meta), "t", seed=0)
    disjoint = [("row-a", "row-c"), ("row-b", "row-c")]
    assert matcher.get_all_pairs(["g"], []) == {0: [("row-a", "row-b"), *disjoint]}
    assert matcher.get_all_pairs(["g"], ["t"]) == {0: disjoint}
    assert matcher.get_all_pairs([], ["t"]) == {None: disjoint}


def test_multilabel_matcher_omits_groups_with_no_pairs():
    """Filter out empty sameby groups and keep the ungrouped result shape."""
    meta = pd.DataFrame(
        {
            "g": [0, 0, 1, 1],
            "plate": [0, 1, 0, 1],
            "t": [["x", "y"], ["x", "z"], ["a"], ["b"]],
        }
    )
    matcher = MatcherMultilabel(meta, list(meta), "t", seed=0)
    assert matcher.get_all_pairs(["g"], ["t"]) == {1: [(2, 3)]}

    overlapping = MatcherMultilabel(meta.iloc[:2], list(meta), "t", seed=0)
    assert overlapping.get_all_pairs(["g"], ["t"]) == {}
    assert overlapping.get_all_pairs([], ["t"]) == {None: []}
    assert overlapping.get_all_pairs([], ["t", "plate"]) == {None: []}


def test_multilabel_null_pairs_satisfy_profile_diffby():
    """Sampling never returns a self-pair or a pair sharing a forbidden label."""
    meta = pd.DataFrame(
        {"plate": [0, 1, 2], "t": [["x", "y"], ["x", "z"], ["w"]]},
        index=[10, 20, 30],
    )
    matcher = MatcherMultilabel(meta, list(meta), "t", seed=0)
    null_pairs = matcher.get_null_pairs(["t", "plate"], 512, progress_bar=False)
    assert null_pairs.shape == (512, 2)
    for a, b in null_pairs:
        assert {a, b} in ({10, 30}, {20, 30})

    matcher = MatcherMultilabel(meta.iloc[:2], list(meta), "t", seed=0)
    with pytest.raises(ValueError, match="valid pair"):
        matcher.sample_null_pair(["t"])


def test_multilabel_diffby_dict_uses_profile_level_rules():
    """Apply any and all to whole label sets and scalar metadata together."""
    meta = pd.DataFrame(
        {
            "group": [0] * 4,
            "plate": [0, 0, 1, 0],
            "t": [["x", "y"], ["x"], ["x"], ["w"]],
        }
    )
    matcher = MatcherMultilabel(meta, list(meta), "t", seed=0)
    diffby = {"any": ["t", "plate"]}
    expected = {(0, 2), (0, 3), (1, 2), (1, 3), (2, 3)}
    assert set(matcher.get_all_pairs([], diffby)[None]) == expected
    assert set(matcher.get_all_pairs(["group"], diffby)[0]) == expected
    assert matcher.get_all_pairs([], {"all": ["t", "plate"]}) == {None: [(2, 3)]}
    pairs = matcher.get_null_pairs(diffby, 100, progress_bar=False)
    assert {tuple(sorted(pair)) for pair in pairs} == expected


def test_multilabel_bulk_null_can_sample_sparse_eligible_pairs():
    """The proposal budget does not prevent sampling a sparse exact support."""
    meta = pd.DataFrame({"t": [["a"]] * 19 + [["b"]]})
    matcher = MatcherMultilabel(meta, list(meta), "t", seed=0)
    pairs = matcher.get_null_pairs(["t"], 100, progress_bar=False)
    assert pairs.shape == (100, 2)
    assert (pairs == 19).sum(axis=1).tolist() == [1] * 100
