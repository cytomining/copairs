"""Tests data filtering by query."""

import numpy as np
import pandas as pd
import pytest

import copairs.map.filter as map_filter
from tests.helpers import simulate_random_dframe
from copairs.map.filter import (
    evaluate_and_filter,
    prepare_pipeline_input,
    validate_pipeline_input,
)

SEED = 0


@pytest.fixture
def mock_dataframe():
    """Create a mock dataframe."""
    length = 10
    vocab_size = {"p": 3, "w": 3, "l": 10}
    pos_sameby = ["l"]
    pos_diffby = ["p"]
    rng = np.random.default_rng(SEED)
    df = simulate_random_dframe(length, vocab_size, pos_sameby, pos_diffby, rng)
    df.drop_duplicates(subset=pos_sameby, inplace=True)
    return df


def test_correct(mock_dataframe):
    """Test correct query."""
    df, parsed_cols = evaluate_and_filter(mock_dataframe, ["p == 'p1'", "w > 'w2'"])
    assert not df.empty
    assert "p" in parsed_cols and "w" in parsed_cols
    assert all(df["w"].str.extract(r"(\d+)")[0].astype(int) > 2)


def test_invalid_query(mock_dataframe):
    """Test invalid query."""
    with pytest.raises(ValueError) as excinfo:
        evaluate_and_filter(mock_dataframe, ['l == "lHello"'])
    assert "Invalid combined query expression" in str(excinfo.value)
    assert "No data matched the query" in str(excinfo.value)


def test_empty_result(mock_dataframe):
    """Test empty result."""
    with pytest.raises(ValueError) as excinfo:
        evaluate_and_filter(mock_dataframe, ['p == "p1"', 'p == "p2"'])
    assert "Duplicate queries for column" in str(excinfo.value)


def test_empty_result_from_valid_query(mock_dataframe):
    """Test empty result from valid query."""
    with pytest.raises(ValueError) as excinfo:
        evaluate_and_filter(mock_dataframe, ['p == "p4"'])
    assert "No data matched the query" in str(excinfo.value)


@pytest.mark.parametrize("expression", ["`plate id` in [1, 3]", "2 != `plate id`"])
def test_queries_resolve_membership_and_right_hand_columns(expression):
    """Membership and reversed comparisons keep the named matching column."""
    meta = pd.DataFrame({"plate id": [1, 2, 3], "compound": ["a", "b", "c"]})
    filtered, columns = evaluate_and_filter(meta, [expression, "compound"])
    assert columns == ["plate id", "compound"]
    assert filtered.index.tolist() == [0, 2]


@pytest.mark.parametrize(
    "expression",
    [
        "a != b",
        "b == a",
        "0 < a < b",
        "`a` >= `b`",
        "a in [1] and a == b",
        "a in b",
        "a not in b",
        "a + b > 1",
        "a > 1 + b",
        "(a - b) == 0",
        "(a & b) == 0",
        "(a | b) == 0",
        "a == (b & 1)",
    ],
)
def test_queries_comparing_two_columns_are_rejected(expression):
    """Only the first column would be checked for missing values, so refuse."""
    meta = pd.DataFrame({"a": [1, 1, 2, 2], "b": [1.0, np.nan, 3.0, 2.0]})
    with pytest.raises(ValueError, match="one column with constants"):
        prepare_pipeline_input(meta, np.eye(4), [expression], [], [], ["a"])
    with pytest.raises(ValueError, match="one column with constants"):
        evaluate_and_filter(meta, [expression])


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("a > 1 and b < 3", ["a", "b"]),
        ("a == 1 & b == 2", ["a", "b"]),
        ("(a == 1) | (b == 2)", ["a", "b"]),
        ("a in [1, 2]", ["a"]),
        ("not (a == 1)", ["a"]),
        ("a == 1 and flag", ["a", "flag"]),
    ],
)
def test_queries_may_compare_different_columns_in_separate_clauses(
    expression, expected
):
    """Boolean operators separate clauses; each clause names one column."""
    meta = pd.DataFrame(
        {
            "a": [1, 1, 2, 2],
            "b": [1.0, 2.0, 3.0, 2.0],
            "flag": [True, False, True, False],
        }
    )
    _, columns = evaluate_and_filter(meta, [expression])
    assert columns == expected


def test_queries_may_name_another_column_in_a_string_constant():
    """A quoted column name is a constant, not a second column."""
    meta = pd.DataFrame({"a": ["b", "b", "c"], "b": [1, 2, 3]})
    filtered, columns = evaluate_and_filter(meta, ["a == 'b'"])
    assert columns == ["a"]
    assert filtered.index.tolist() == [0, 1]


def test_query_keywords_are_columns_only_when_backticked():
    """Resolve a backticked keyword and ignore keywords used as operators."""
    meta = pd.DataFrame({"a": [1, 2, 2], "not": [1, 1, 1], "in": [1, 1, 2]})
    filtered, columns = evaluate_and_filter(meta, ["a not in [1] and `in` == 1"])
    assert columns == ["a", "in"]
    assert filtered.index.tolist() == [1]


def test_prepare_pipeline_input_resolves_plain_and_queried_matching_columns():
    """Retain a match column once per rule and apply its filter to both inputs."""
    meta = pd.DataFrame({"plate": [1, 0, 1], "group": ["a", "drop", "b"]})
    feats = np.eye(3)
    filtered, selected, rules = prepare_pipeline_input(
        meta, feats, ["plate", "plate > 0", "group"], [], [], ["plate"]
    )
    assert filtered.index.tolist() == [0, 2]
    np.testing.assert_array_equal(selected, feats[[0, 2]])
    assert rules == [["plate", "group"], [], [], ["plate"]]


def test_validate_pipeline_input_accepts_a_dataframe_of_features():
    """Inspect DataFrame features positionally, with scalar validity checks."""
    meta = pd.DataFrame({"compound": ["a", "b"]})
    feats = pd.DataFrame([[0.0, 1.0], [1.0, 0.0]])
    validate_pipeline_input(meta, feats, ["compound"])
    with pytest.raises(ValueError, match="infinite"):
        validate_pipeline_input(meta, feats.replace(1.0, np.inf), ["compound"])


def test_validate_pipeline_input_checks_the_metric_only_when_given():
    """Zero and constant rows are valid for a validation without a metric."""
    meta = pd.DataFrame({"g": ["a", "b", "c"]})
    zero = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]])
    constant = np.array([[2.0, 2.0], [1.0, 2.0], [3.0, 1.0]])
    for feats in (zero, constant):
        validate_pipeline_input(meta, feats, ["g"])
        validate_pipeline_input(meta, feats, ["g"], distance="euclidean")
    with pytest.raises(ValueError, match="zero-norm"):
        validate_pipeline_input(meta, zero, ["g"], distance="cosine")
    with pytest.raises(ValueError, match="constant"):
        validate_pipeline_input(meta, constant, ["g"], distance="correlation")


def test_prepare_pipeline_input_filters_and_validates_the_selected_rows():
    """Gather features only when a query drops rows; validate what remains."""
    meta = pd.DataFrame({"g": list("aabb"), "p": [1, 2, 1, 2]})
    feats = np.arange(1.0, 9.0).reshape(4, 2)

    kept_meta, kept, rules = prepare_pipeline_input(meta, feats, ["g", "p > 0"], "g")
    assert kept is feats and len(kept_meta) == 4
    assert rules == [["g", "p"], "g"]

    subset_meta, subset, _ = prepare_pipeline_input(meta, feats, ["g", "p > 1"])
    assert subset_meta.index.tolist() == [1, 3]
    np.testing.assert_array_equal(subset, feats[[1, 3]])

    feats[0] = 0
    prepare_pipeline_input(meta, feats, ["g", "p > 1"])
    with pytest.raises(ValueError, match="zero-norm"):
        prepare_pipeline_input(meta, feats, ["g", "p > 0"])
    prepare_pipeline_input(meta, feats, ["g", "p > 0"], distance="euclidean")


def test_validate_pipeline_input_reports_non_finite_features_in_any_block(monkeypatch):
    """Check features block by block; a NaN anywhere still wins over an infinity."""
    monkeypatch.setattr(map_filter, "_FINITE_BLOCK", 4)  # two rows per block
    meta = pd.DataFrame({"g": list("abcdef")})
    feats = np.arange(1.0, 13.0).reshape(6, 2)
    validate_pipeline_input(meta, feats, ["g"])

    nan_after_inf = feats.copy()
    nan_after_inf[0, 0], nan_after_inf[5, 1] = np.inf, np.nan
    with pytest.raises(ValueError, match="null values"):
        validate_pipeline_input(meta, nan_after_inf, ["g"])
    only_inf = feats.copy()
    only_inf[5, 0] = -np.inf
    with pytest.raises(ValueError, match="infinite values"):
        validate_pipeline_input(meta, only_inf, ["g"])
    validate_pipeline_input(meta, feats.astype(int), ["g"])


@pytest.mark.parametrize("index", [range(4), [7, 7, 7, 7]])
@pytest.mark.parametrize(
    "query",
    [
        "plate.dropna() == 2",
        "plate.sort_values() == 2",
        "plate.sort_values(ignore_index=True) == 2",
        "plate.sort_values().reset_index(drop=True) == 2",
    ],
)
def test_query_mask_preserves_source_positions(index, query):
    """A shortened or reordered mask cannot index the original rows."""
    meta = pd.DataFrame({"plate": [np.nan, 1, 2, 2]}, index=index)
    feats = np.eye(4)
    _, selected, _ = prepare_pipeline_input(meta, feats, ["plate == 2"])
    np.testing.assert_array_equal(selected, feats[2:])
    with pytest.raises(ValueError, match="row order"):
        prepare_pipeline_input(meta, feats, [query])


def test_query_duplicate_index_preserves_labels():
    """Index comparisons must use the original index labels."""
    meta = pd.DataFrame({"plate": [2, 1, 2, 1]}, index=[3, 3, 1, 1])
    _, selected, _ = prepare_pipeline_input(
        meta, np.eye(4), ["plate > 0 and index == 1"]
    )
    np.testing.assert_array_equal(selected, np.eye(4)[2:])


def test_query_preserves_unnamed_index_levels():
    """Pandas exposes unnamed levels through ilevel_N."""
    meta = pd.DataFrame(
        {"plate": [1, 2, 3]},
        index=pd.MultiIndex.from_tuples([(4, "x"), (6, "y"), (8, "x")]),
    )
    selected = map_filter.apply_filters(meta, ["ilevel_0 > 5", "ilevel_1 == 'y'"])
    pd.testing.assert_frame_equal(selected, meta.iloc[[1]])


def test_query_named_index_does_not_expose_positional_level():
    """An index named well does not define pandas' unnamed ilevel_0."""
    meta = pd.DataFrame(
        {"plate": [1, 2, 3, 4]}, index=pd.Index([10, 20, 30, 40], name="well")
    )
    expected = map_filter.apply_filters(meta, ["well > 20"])
    pd.testing.assert_frame_equal(expected, meta.iloc[2:])
    with pytest.raises(ValueError, match="ilevel_0"):
        map_filter.apply_filters(meta, ["ilevel_0 > 2"])
