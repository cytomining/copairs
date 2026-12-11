"""Regressions for matching profiles through metadata and feature positions."""

from textwrap import dedent

import numpy as np
import duckdb
import pandas as pd
import pytest

from copairs import Matcher, MatcherMultilabel
from copairs.map import multilabel, average_precision, mean_average_precision
from tests.helpers import run_isolated
from copairs.matching import find_pairs, find_pairs_multilabel
from copairs.map.filter import extract_filters


@pytest.mark.parametrize("multi", [False, True], ids=["single", "multilabel"])
@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_ap_uses_positions_with_conflicting_metadata_columns(
    multi, backend, monkeypatch
):
    """AP and its attached pairs use profile positions with either backend."""
    if backend == "numba":
        fast_multi = pytest.importorskip("copairs.fastap.multilabel")
        monkeypatch.setattr(fast_multi, "_MAX_INDEXED_LABEL_PAIRS", 0)

    meta = pd.DataFrame(
        {
            "group": ["a", "a", "b", "b"],
            "label": [["a"], ["a"], ["b"], ["b"]],
            "index": [0, 2, 1, 3],
            "index_1": [10, 20, 30, 40],
            "ix": [11, 22, 33, 44],
            "shared_items": [1, 2, 3, 4],
            "matched_item": [1, 2, 3, 4],
            "_c": [1, 2, 3, 4],
            "average_precision": -1.0,
        },
        index=pd.Index([17, 42, 30, 51], name="profile_id"),
    )
    feats = np.repeat(np.eye(2), 2, axis=0)
    ap = multilabel.average_precision if multi else average_precision
    group = "label" if multi else "group"
    kwargs = {"multilabel_col": group} if multi else {}
    frame, pairs = ap(
        meta, feats, [group], [], [], [group],
        progress_bar=False, max_workers=1, return_pairs=True, backend=backend, **kwargs,
    )  # fmt: skip
    assert frame["average_precision"].tolist() == [1.0] * 4
    assert frame.sort_index()["ix"].tolist() == [11, 22, 33, 44]
    assert set(frame.columns) == set(meta.columns) | {
        "normalized_average_precision",
        "n_pos_pairs",
        "n_total_pairs",
    }
    assert sorted(map(tuple, pairs["pos"])) == [(0, 1), (2, 3)]


def test_matching_retains_direct_index_labels_and_distinct_column_names():
    """Column names and numeric index labels retain their pandas meanings."""
    meta = pd.DataFrame(
        {
            "Plate": [1, 1, 2],
            "plate": [1, 2, 1],
            "well id": [1, 2, 1],
            "label-id": [["a"], ["a"], ["a"]],
            "index": [0, 1, 2],
        },
        index=pd.Index([40, 20, 10], name="profile_id"),
    )
    np.testing.assert_array_equal(find_pairs(meta, ["Plate"], []), [[20, 40]])
    np.testing.assert_array_equal(find_pairs(meta, ["plate"], []), [[10, 40]])
    np.testing.assert_array_equal(find_pairs(meta, ["well id"], []), [[10, 40]])
    pairs, keys, counts = find_pairs_multilabel(
        meta, ["label-id", "plate", "well id"], [], "label-id"
    )
    np.testing.assert_array_equal(pairs, [[10, 40]])
    np.testing.assert_array_equal(keys, ["a"])
    np.testing.assert_array_equal(counts, [1])


@pytest.mark.parametrize("sql_type", ["FLOAT", "DOUBLE"])
def test_relation_nan_is_missing_in_scalar_matching(sql_type):
    """Apply the same known-value rules to native floating-point NaNs and NULLs."""
    with duckdb.connect(":memory:") as connection:
        source = connection.sql(f"""
            SELECT * FROM (VALUES
                (0, 'NaN'::{sql_type}), (1, 'NaN'::{sql_type}),
                (2, 1), (3, 1), (4, 'Infinity'::{sql_type}), (5, NULL)
            ) AS input("index", "plate.id")
        """)
        equal = find_pairs(source, ["PLATE.ID"], [])
        distinct = find_pairs(source, [], ["plate.id"])
        multilabel = find_pairs_multilabel(
            source.select("*, ['label'] AS targets"),
            ["targets"],
            ["plate.id"],
            "targets",
        )[0]
        assert equal.tolist() == [[2, 3]]
        assert sorted(distinct.tolist()) == [[2, 4], [3, 4]]
        assert sorted(multilabel.tolist()) == [[2, 4], [3, 4]]


def test_relation_nan_is_missing_in_multilabel_matching():
    """Ignore NaN label elements and distinguish empty lists from NULL lists."""
    with duckdb.connect(":memory:") as connection:
        source = connection.sql("""
            SELECT * FROM (VALUES
                (0, ['NaN'::DOUBLE, 1]), (1, ['NaN'::DOUBLE, 2]),
                (2, [1]), (3, NULL), (4, ['NaN'::DOUBLE]), (5, [])
            ) AS input("index", targets)
        """)
        shared, labels, _ = find_pairs_multilabel(source, ["targets"], [], "targets")
        disjoint = find_pairs_multilabel(source, [], ["targets"], "targets")
        assert shared.tolist() == [[0, 2]]
        assert labels.tolist() == [1.0]
        known = [0, 1, 2, 4, 5]
        assert {tuple(pair) for pair in disjoint} == {
            (i, j) for i in known for j in known if i < j and (i, j) != (0, 2)
        }


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("source", ["pandas", "duckdb-list", "duckdb-array"])
@pytest.mark.parametrize(
    "missing, missing_sql, label, other, sql_type",
    [
        (np.nan, "'NaN'::DOUBLE", 1.0, 2.0, "DOUBLE"),
        (None, "NULL", "x", "y", "VARCHAR"),
    ],
    ids=["float-nan", "string-null"],
)
def test_shared_and_distinct_label_lists_ignore_missing_elements(
    source, backend, missing, missing_sql, label, other, sql_type
):
    """Matching compares only the known elements of label lists.

    Lists that differ only in missing elements count as equal, and a NULL
    list holds no labels, whichever rules use the label column.
    """
    if backend == "numba":
        pytest.importorskip("copairs.fastap.multilabel")

    def check(frame):
        def find(sameby, diffby):
            return find_pairs_multilabel(
                frame, sameby, diffby, "targets", backend=backend
            )

        pairs, keys, counts = find(["targets"], ["targets"])
        assert sorted(map(tuple, pairs)) == [(0, 2), (1, 2), (2, 4)]
        assert keys.tolist() == [label, other]
        assert counts.tolist() == [2, 1]
        pairs, keys, counts = find(["targets"], [])
        assert sorted(map(tuple, pairs)) == [(0, 1), (0, 2), (1, 2), (2, 4)]
        assert keys.tolist() == [label, other]
        assert counts.tolist() == [3, 1]
        pairs = find([], ["targets"])
        assert sorted(map(tuple, pairs)) == [(0, 4), (1, 4)]

    if source == "pandas":
        lists = [[missing, label], [label, missing], [label, other], None]
        check(pd.DataFrame({"targets": [*lists, [other, missing]]}))
    else:
        cast = f"::{sql_type}[2]" if source == "duckdb-array" else ""
        with duckdb.connect(":memory:") as connection:
            frame = connection.sql(
                f"""
                SELECT "index", targets{cast} AS targets FROM (VALUES
                    (0, [{missing_sql}, $label]), (1, [$label, {missing_sql}]),
                    (2, [$label, $other]), (3, NULL), (4, [$other, {missing_sql}])
                ) AS input("index", targets)
                """,
                params={"label": label, "other": other},
            )
            check(frame)


def test_matching_accepts_a_relation_on_its_own_connection():
    """Queries involving a relation use the connection that owns the relation."""
    with duckdb.connect(":memory:") as connection:
        frame = pd.DataFrame({"index": [1, 3, 5], "label-id": [["a"], ["a"], ["b"]]})
        relation = connection.from_df(frame)
        np.testing.assert_array_equal(find_pairs(relation, ["label-id"], []), [[1, 3]])
        pairs, keys, counts = find_pairs_multilabel(
            relation, ["label-id"], [], "label-id"
        )
        np.testing.assert_array_equal(pairs, [[1, 3]])
        np.testing.assert_array_equal(keys, ["a"])
        np.testing.assert_array_equal(counts, [1])


@pytest.mark.parametrize(
    "index", [[1, 1], [-1, 1], [0, 2**32], [0, 0.5], [0, np.nan], ["0", "1"]]
)
@pytest.mark.parametrize("source", ["pandas", "duckdb"])
def test_direct_matching_rejects_ambiguous_index_labels(index, source):
    """Direct matchers reject row labels that they cannot represent as unique IDs."""
    meta = pd.DataFrame({"label": [["a"], ["a"]]}, index=pd.Index(index, name="index"))
    with duckdb.connect(":memory:") as connection:
        frame = connection.from_df(meta.reset_index()) if source == "duckdb" else meta
        with pytest.raises(ValueError, match="unique integers in the uint32 range"):
            find_pairs(frame, ["label"], [])
        with pytest.raises(ValueError, match="unique integers in the uint32 range"):
            find_pairs_multilabel(frame, ["label"], [], "label")


def test_direct_matching_accepts_uint32_index_boundaries():
    """Keep numeric labels that are exactly representable as uint32."""
    meta = pd.DataFrame({"label": [["a"], ["a"]]}, index=[2**32 - 1.0, 0.0])
    pairs = find_pairs(meta, ["label"], [])
    assert pairs.dtype == np.uint32
    np.testing.assert_array_equal(pairs, [[0, 2**32 - 1]])


def test_accelerated_matching_validates_index_labels():
    """The accelerated path also rejects nonnumeric labels that compare equal to positions."""
    pytest.importorskip("numba")
    meta = pd.DataFrame({"label": [["a"], ["a"]]}, index=[False, True])
    with pytest.raises(ValueError, match="unique integers in the uint32 range"):
        find_pairs_multilabel(meta, ["label"], [], "label", backend="numba")


@pytest.mark.parametrize("multi", [False, True], ids=["single", "multilabel"])
@pytest.mark.parametrize("query", ["plate == 1", "plate in [1]", "1 == plate"])
def test_ap_queries_match_manual_filtering_and_permutation(multi, query):
    """Metadata and features retain the same filtered positions through mAP."""
    meta = pd.DataFrame(
        {
            "g": ["a", "drop", "a", "b", "drop", "b"],
            "label": [[k] for k in ["a", "drop", "a", "b", "drop", "b"]],
            "plate": [1, 0, 1, 1, 0, 1],
        },
        index=pd.Index([22, 22, 11, 11, 11, 2], name="profile_id"),
    )
    feats = np.eye(2)[[0, 1, 0, 1, 0, 1]]
    group = "label" if multi else "g"
    ap = multilabel.average_precision if multi else average_precision
    kwargs = {"multilabel_col": group} if multi else {}
    kwargs.update(progress_bar=False, max_workers=1, return_pairs=True)
    actual, actual_pairs = ap(meta, feats, [group], [], [query], [group], **kwargs)
    keep = [0, 2, 3, 5]
    expected, expected_pairs = ap(
        meta.iloc[keep], feats[keep], [group], [], ["plate"], [group], **kwargs
    )
    pd.testing.assert_frame_equal(actual, expected)
    for key in ["pos", "neg"]:
        np.testing.assert_array_equal(actual_pairs[key], expected_pairs[key])
    ap_rows = dict(
        null_size=32,
        threshold=0.05,
        seed=0,
        null="permutation",
        progress_bar=False,
        max_workers=1,
    )
    actual_map = mean_average_precision(actual, [group], **ap_rows)
    assert actual_map["p_value"].notna().all()
    pd.testing.assert_frame_equal(
        actual_map, mean_average_precision(expected, [group], **ap_rows)
    )


@pytest.mark.parametrize("columns", [["plate == 1", "plate"], ["plate", "plate == 1"]])
def test_plain_and_queried_matching_column_resolve_independent_of_order(columns):
    """Filter and match on the same metadata column in either order."""
    assert extract_filters(columns, pd.Index(["plate"])) == (["plate == 1"], ["plate"])


def test_concurrent_matching_uses_independent_connections():
    """Match independent input frames concurrently with a bounded subprocess."""
    script = dedent(
        """
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        import pandas as pd
        from copairs.matching import find_pairs, find_pairs_multilabel

        ready = Barrier(2, timeout=4)

        def run(groups, expected):
            meta = pd.DataFrame({"g": groups, "label": [[k] for k in groups]})
            for _ in range(3):
                ready.wait()
                one = find_pairs(meta, ["g"], [])
                multi = find_pairs_multilabel(meta, ["label"], [], "label")[0]
                assert sorted(map(tuple, one)) == sorted(map(tuple, multi)) == expected

        with ThreadPoolExecutor(2) as executor:
            first = executor.submit(run, [0, 0, 1, 1], [(0, 1), (2, 3)])
            other = executor.submit(run, [0, 1, 0, 1], [(0, 2), (1, 3)])
            first.result()
            other.result()
        """
    )
    result = run_isolated(script, timeout=15)
    assert result.returncode == 0, result.stderr


def _ordered_pairs(pairs):
    return [(min(a, b), max(a, b)) for a, b in map(tuple, pairs)]


MISSING_RULES = [
    pytest.param(
        [], ["d"], [(0, 2), (0, 3), (0, 6), (2, 3), (2, 6), (3, 6)], id="diff"
    ),
    pytest.param([], ["d", "e"], [(0, 3)], id="diff-two"),
    pytest.param(["g"], ["d"], [(0, 2), (0, 3), (2, 3)], id="same-diff"),
    pytest.param(["g"], ["d", "e"], [(0, 3)], id="same-diff-two"),
    pytest.param(["g", "h"], ["d"], [(0, 3)], id="same-two-diff"),
    pytest.param(
        ["h"], [], [(0, 1), (0, 3), (1, 3), (4, 5), (4, 6), (5, 6)], id="same-missing"
    ),
]


@pytest.mark.parametrize(("sameby", "diffby", "expected"), MISSING_RULES)
def test_find_pairs_requires_known_values(sameby, diffby, expected):
    """Equality and inequality compare only known values in SQL and Matcher."""
    meta = pd.DataFrame(
        {
            "g": [1, 1, 1, 1, 2, 2, 2],
            "h": ["x", "x", None, "x", "y", "y", "y"],
            "d": [1, np.nan, 2, 4, np.nan, np.nan, 3],
            "e": [1, 1, np.nan, 2, 5, 5, np.nan],
        }
    )
    assert sorted(_ordered_pairs(find_pairs(meta, sameby, diffby))) == expected
    with duckdb.connect(":memory:") as connection:
        source = connection.from_df(meta.assign(index=meta.index))
        assert sorted(_ordered_pairs(find_pairs(source, sameby, diffby))) == expected
    legacy = Matcher(meta, list(meta), seed=0).get_all_pairs(sameby, diffby)
    assert (
        sorted(_ordered_pairs(p for pairs in legacy.values() for p in pairs))
        == expected
    )


MISSING_MULTILABEL_RULES = [
    pytest.param([], ["t", "p"], [(0, 1)], id="disjoint-diff"),
    pytest.param(["t"], ["p"], [("b", (1, 3))], id="shared-diff"),
    pytest.param(["t", "g"], ["p"], [("b", (1, 3))], id="shared-same-diff"),
    pytest.param(["g"], ["t", "p"], [(0, 1)], id="same-disjoint-diff"),
]


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize(("sameby", "diffby", "expected"), MISSING_MULTILABEL_RULES)
def test_find_pairs_multilabel_requires_known_values(sameby, diffby, expected, backend):
    """SQL and the label index require known distinct plate values."""
    if backend == "numba":
        pytest.importorskip("copairs.fastap.multilabel")
    meta = pd.DataFrame(
        {
            "g": [1, 1, 1, 1, 2, 2],
            "p": [1, 2, np.nan, 1, np.nan, np.nan],
            "t": [["a"], ["b"], ["a", "c"], ["a", "b"], ["c"], ["b"]],
        }
    )
    found = find_pairs_multilabel(meta, sameby, diffby, "t", backend=backend)
    legacy = MatcherMultilabel(meta, list(meta), "t", seed=0)
    legacy_pairs = legacy.get_all_pairs(sameby, diffby)
    if "t" in sameby:
        pairs, labels, counts = found
        observed = sorted(zip(np.repeat(labels, counts), _ordered_pairs(pairs)))
        legacy_observed = sorted(
            (key.t if isinstance(key, tuple) else key, pair)
            for key, values in legacy_pairs.items()
            for pair in _ordered_pairs(values)
        )
    else:
        observed = sorted(_ordered_pairs(found))
        legacy_observed = sorted(
            _ordered_pairs(p for pairs in legacy_pairs.values() for p in pairs)
        )
    assert observed == expected
    assert legacy_observed == expected


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_multilabel_diffby_requires_two_known_label_cells(backend):
    """Missing lists are ineligible in either position. Empty lists are known."""
    if backend == "numba":
        pytest.importorskip("copairs.fastap.multilabel")
    meta = pd.DataFrame({"t": [["a"], None, [], ["b"], [None]]})
    expected = [(0, 2), (0, 3), (0, 4), (2, 3), (2, 4), (3, 4)]
    found = find_pairs_multilabel(meta, [], ["t"], "t", backend=backend)
    assert sorted(_ordered_pairs(found)) == expected
    legacy = MatcherMultilabel(meta, ["t"], "t", seed=0)
    assert sorted(_ordered_pairs(legacy.get_all_pairs([], ["t"])[None])) == expected
