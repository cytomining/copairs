"""Sample pairs with given column restrictions."""

import re
import logging
import warnings
import itertools
from math import comb
from typing import Set, Dict, Tuple, Union, Literal, Sequence
from contextlib import contextmanager
from collections import namedtuple

import numpy as np
import duckdb
import pandas as pd

from copairs._backend import kernels

logger = logging.getLogger("copairs")
ColumnList = Union[Sequence[str], pd.Index]
ColumnDict = Dict[str, ColumnList]


def assign_reference_index(
    df: pd.DataFrame,
    condition: Union[str, pd.Index],
    reference_col: str = "Metadata_Reference_Index",
    default_value: int = -1,
    inplace: bool = False,
):
    """Assign reference index to a specified column based on a given condition."""
    if not inplace:
        df = df.copy()
    df[reference_col] = default_value
    if isinstance(condition, str):
        condition = df.query(condition).index
    df.loc[condition, reference_col] = condition
    return df if not inplace else None


def reverse_index(col: pd.Series) -> pd.Series:
    """Build a reverse_index for a given column in the DataFrame."""
    return pd.Series(col.groupby(col, observed=True).indices, name=col.name)


def dict_to_dframe(dict_pairs, sameby: Union[str, list]):
    """Convert the Matcher.get_all_pairs output to pd.DataFrame."""
    if not dict_pairs:
        raise ValueError("dict_pairs empty")
    keys = np.array(list(dict_pairs.keys()))
    counts = [len(pairs) for pairs in dict_pairs.values()]
    keys = np.repeat(keys, counts, axis=0)

    if keys.ndim > 1:
        # is a ComposedKey
        keys_df = pd.DataFrame(keys)  # , columns=sameby)
    else:
        if isinstance(sameby, list):
            sameby = sameby[0]
        keys_df = pd.DataFrame({sameby: keys})

    # Concat all pairs
    pairs_ix = itertools.chain.from_iterable(dict_pairs.values())
    pairs_df = pd.DataFrame(pairs_ix, columns=["ix1", "ix2"])
    return pd.concat([keys_df, pairs_df], axis=1)


class UnpairedException(Exception):
    """Exception raised when a row can not be paired with any other row in the data."""


class Matcher:
    """Class to get pair of rows given contraints in the columns."""

    def __init__(self, dframe: pd.DataFrame, columns: ColumnList, seed: int):
        """max_size: max number of rows to consider from the same value."""
        rng = np.random.default_rng(seed)
        self.original_index = dframe.index
        dframe = dframe[columns].reset_index(drop=True).copy()
        if (self.original_index == dframe.index).all():
            self.original_index = None
        dframe.index.name = "__copairs_ix"

        mappers = [reverse_index(dframe[col]) for col in dframe]

        # Create a column order based on the number of potential row matches
        # Useful to solve queries with more than one sameby
        n_pairs = {}
        for mapper in mappers:
            n_combs = mapper.apply(lambda x: comb(len(x), 2)).sum()
            n_pairs[mapper.name] = n_combs
        col_order = sorted(n_pairs, key=n_pairs.get)
        self.col_order = {column: i for i, column in enumerate(col_order)}

        self.values = dframe[columns].values
        self.reverse = {mapper.name: mapper.apply(set).to_dict() for mapper in mappers}
        self._missing = {
            col: set(np.flatnonzero(dframe[col].isna())) for col in columns
        }
        self.rng = rng
        self.frozen_valid = frozenset(range(len(self.values)))
        self.col_to_ix = {c: i for i, c in enumerate(columns)}
        self.columns = columns
        self.n_pairs = n_pairs
        self.rand_iter = iter([])

    def _null_sample(
        self, diffby_all: ColumnList, diffby_any: ColumnList, anchors: Sequence[int]
    ):
        """Sample a pair from the frame."""
        if len(anchors) < 2:
            raise UnpairedException("At least two rows are needed to sample a pair.")
        id1 = anchors[self.integers(0, len(anchors) - 1)]
        valid = set(anchors)
        valid.remove(id1)
        valid = self._filter_diffby(id1, diffby_all, diffby_any, valid)

        if len(valid) == 0:
            # row1 = self.values[id1]
            # assert np.any(row1 == self.values, axis=1).all()
            raise UnpairedException(f"{id1} has no pairs")
        id2 = self.choice(list(valid))
        return id1, id2

    def sample_null_pair(self, diffby: ColumnList, n_tries=5):
        """Sample pairs from the data. It tries multiple times before raising an error."""
        if isinstance(diffby, dict):
            diffby_all, diffby_any = diffby.get("all", []), diffby.get("any", [])
            if len(diffby_any) == 1:
                raise ValueError("diffby: any should have more than one column")
        else:
            diffby_all = [diffby] if isinstance(diffby, str) else diffby
            diffby_any = []

        missing = set().union(*(self._missing[col] for col in diffby_all))
        if len(diffby_any):
            missing.update(
                set.intersection(*(self._missing[col] for col in diffby_any))
            )
        anchors = (
            sorted(self.frozen_valid - missing)
            if missing
            else range(len(self.frozen_valid))
        )
        for _ in range(n_tries):
            try:
                return self._null_sample(diffby_all, diffby_any, anchors)
            except UnpairedException:
                pass
        raise ValueError("Number of tries exhusted. Could not find a valid pair")

    def rand_next(self):
        """Get next value from the precomputed value."""
        try:
            value = next(self.rand_iter)
        except StopIteration:
            rands = self.rng.uniform(size=int(1e6))
            self.rand_iter = iter(rands)
            value = next(self.rand_iter)
        return value

    def integers(self, min_val, max_val):
        """Get a random integer value between the specified range."""
        return int(self.rand_next() * (max_val - min_val + 1) + min_val)

    def choice(self, items):
        """Select a random item from the given list."""
        min_val, max_val = 0, len(items) - 1
        pos = self.integers(min_val, max_val)
        return items[pos]

    def get_all_pairs(
        self,
        sameby: Union[str, ColumnList, ColumnDict],
        diffby: Union[str, ColumnList, ColumnDict],
        original_index: bool = True,
    ):
        """Get all pairs with given params.

        Each comparison requires known values on both sides.
        """
        sameby, diffby = self._normalize_sameby_diffby(sameby, diffby)
        sameby, diffby = self._validate_inputs(sameby, diffby)

        pairs = dict()
        if sameby["all"] or sameby["any"]:
            if sameby["all"]:
                pairs = self._sameby_all(sameby, diffby)
            if sameby["any"]:
                pairs = self._sameby_any(sameby, diffby, pairs)
        else:
            pairs = self._no_sameby(diffby)

        if original_index and self.original_index is not None:
            return self._get_original_index(pairs)

        return pairs

    def _get_original_index(self, pairs):
        return {
            k: [tuple(self.original_index[i] for i in p) for p in v]
            for k, v in pairs.items()
        }

    def _normalize_sameby_diffby(self, sameby, diffby):
        """Convert sameby and diffby to a consistent format: {'all': [...], 'any': [...]}."""
        keys = ["all", "any"]
        result = []

        for param in [sameby, diffby]:
            param_dict = {key: [] for key in keys}
            if isinstance(param, dict):
                for key in keys:
                    param_dict[key] = param.get(key, [])
            else:
                param_list = [param] if isinstance(param, str) else param
                param_dict["all"] = param_list
            result.append(param_dict)

        return tuple(result)

    def _validate_inputs(self, sameby, diffby):
        def validate_condition(condition_dict):
            new_condition_dict = {"all": [], "any": []}
            for key in ["all", "any"]:
                for item in condition_dict[key]:
                    evaluated_columns = self._evaluate_and_filter(item)
                    new_condition_dict[key].extend(evaluated_columns)
            return new_condition_dict

        sameby = validate_condition(sameby)
        diffby = validate_condition(diffby)

        if set(sameby["all"] + sameby["any"]) & set(diffby["all"] + diffby["any"]):
            raise ValueError("sameby and diffby must be disjoint lists")
        if not any([sameby["all"], sameby["any"], diffby["all"], diffby["any"]]):
            raise ValueError("sameby, diffby: at least one should be provided")
        if len(sameby["any"]) == 1:
            raise ValueError("sameby: any should have more than one column")
        if len(diffby["any"]) == 1:
            raise ValueError("diffby: any should have more than one column")

        return sameby, diffby

    def _evaluate_and_filter(self, item: str) -> list:
        if item in self.columns:
            return [item]

        column_names = re.findall(r"(\w+)\s*[=<>!]+", item)
        valid_column_names = [col for col in column_names if col in self.columns]
        if not valid_column_names:
            raise ValueError(f"Invalid query or column name: {item}")

        return valid_column_names

    def _no_sameby(self, diffby):
        if not diffby["any"]:
            return self._only_diffby_all(diffby["all"])
        elif not diffby["all"]:
            return self._only_diffby_any(diffby["any"])
        else:
            return self._only_diffby_all_any(diffby["all"], diffby["any"])

    def _sameby_all(self, sameby, diffby):
        if len(sameby["all"]) == 1:
            key = next(iter(sameby["all"]))
            return self._get_all_pairs_single(key, diffby["all"], diffby["any"])
        else:
            fields = sameby["all"]
            ComposedKey = namedtuple("ComposedKey", fields, rename=True)
            search_col = min(fields, key=self.col_order.get)
            anchor = fields.index(search_col)
            candidates = self._get_all_pairs_single(
                search_col, diffby["all"], diffby["any"]
            )
            col_ix = [
                self.col_to_ix[col] for col in fields[:anchor] + fields[anchor + 1 :]
            ]
            values = self.values[:, col_ix]
            complete = ~pd.isna(values).any(axis=1)

            pairs = dict()
            for key, indices in candidates.items():
                for id1, id2 in indices:
                    row1, row2 = values[id1], values[id2]
                    if not (complete[id1] and complete[id2] and np.all(row1 == row2)):
                        continue
                    key_tuple = ComposedKey(*row1[:anchor], key, *row1[anchor:])
                    pair = (id1, id2)
                    pairs.setdefault(key_tuple, list()).append(pair)

            return pairs

    def _sameby_any(self, sameby, diffby, pairs):
        if sameby["all"]:
            if not pairs:
                return pairs
            pair_values = list(set(itertools.chain.from_iterable(pairs.values())))
            pairs_any = self._filter_pairs_by_condition(
                pair_values, sameby["any"], condition="any_same"
            )
            matching_pairs = set(map(tuple, pairs_any))
            filtered = {
                k: [tuple(sorted(p)) for p in v if p in matching_pairs]
                for k, v in pairs.items()
            }
            return {k: v for k, v in filtered.items() if v}
        else:
            pairs = set()
            for col in sameby["any"]:
                col_pairs = self._get_all_pairs_single(
                    col, diffby["all"], diffby["any"]
                )
                pairs.update(
                    tuple(sorted(pair))
                    for pair in itertools.chain.from_iterable(col_pairs.values())
                )
            return {None: sorted(pairs)}

    def _get_all_pairs_single(
        self, sameby: str, diffby_all: ColumnList, diffby_any: ColumnList
    ):
        """Get all valid pairs for a single column."""
        mapper = self.reverse[sameby]
        pairs = dict()
        for key, rows in mapper.items():
            processed = set()
            for id1 in rows:
                valid = set(rows)
                processed.add(id1)
                valid -= processed
                valid = self._filter_diffby(id1, diffby_all, diffby_any, valid)
                for id2 in valid:
                    pair = (id1, id2)
                    pairs.setdefault(key, list()).append(pair)
        return pairs

    def _only_diffby_all(self, diffby_all: ColumnList):
        """Generate a dict with single NaN key containing all of the pairs with different values in the column list."""
        diffby_all = sorted(diffby_all, key=self.col_order.get)

        # Cartesian product for one of the diffby columns
        mapper = self.reverse[diffby_all[0]]
        pairs = self._get_full_pairs(mapper)

        if len(diffby_all) > 1:
            pairs = self._filter_pairs_by_condition(
                pairs, diffby_all[1:], condition="all_diff"
            )

        pairs = np.unique(pairs, axis=0)
        return {None: list(map(tuple, pairs))}

    def _only_diffby_any(self, diffby: ColumnList):
        """Generate a dict with single NaN key containing all of the pairs with different values in any of specififed columns."""
        diffby = sorted(diffby, key=self.col_order.get)

        pairs = np.concatenate(
            [self._get_full_pairs(self.reverse[diff_col]) for diff_col in diffby]
        )
        pairs = np.unique(pairs, axis=0)
        return {None: list(map(tuple, pairs))}

    def _only_diffby_all_any(self, diffby_all: ColumnList, diffby_any: ColumnList):
        """Generate a dict with single NaN key containing all of the pairs with different values in any of specififed columns."""
        diffby_all_pairs = np.asarray(self._only_diffby_all(diffby_all)[None])
        diffby_all_any = self._filter_pairs_by_condition(
            diffby_all_pairs, diffby_any, condition="any_diff"
        )
        return {None: list(map(tuple, diffby_all_any))}

    def _filter_diffby(
        self, idx: int, diffby_all: ColumnList, diffby_any: ColumnList, valid: Set[int]
    ):
        """Keep candidates that satisfy the requested known differences."""
        row = self.values[idx]
        for col in diffby_all:
            val = row[self.col_to_ix[col]]
            if pd.isna(val):
                return set()
            valid = valid.difference(self.reverse[col][val], self._missing[col])
        if len(diffby_any) == 0:
            return valid

        # A pair fails an any-different rule if every comparison is equal
        # or unknown. Skip columns where the reference row is missing.
        excluded = None
        for col in diffby_any:
            val = row[self.col_to_ix[col]]
            if pd.isna(val):
                continue
            equal = self.reverse[col][val]
            missing = self._missing[col]
            blocked = equal | missing if missing else equal
            excluded = blocked if excluded is None else excluded & blocked
        return set() if excluded is None else valid - excluded

    def _get_full_pairs(self, mapper):
        pairs = []
        for key_a, key_b in itertools.combinations(mapper.keys(), 2):
            pairs.extend(itertools.product(mapper[key_a], mapper[key_b]))
        return np.sort(np.asarray(pairs, dtype=np.intp).reshape(-1, 2), axis=1)

    def _filter_pairs_by_condition(self, pairs, columns, condition="all_same"):
        pairs = np.asarray(pairs, dtype=np.intp).reshape(-1, 2)
        col_ix = [self.col_to_ix[col] for col in columns]
        vals_a = self.values[np.ix_(pairs[:, 0], col_ix)]
        vals_b = self.values[np.ix_(pairs[:, 1], col_ix)]

        comparable = ~(pd.isna(vals_a) | pd.isna(vals_b))
        equal = np.zeros_like(comparable)
        equal[comparable] = vals_a[comparable] == vals_b[comparable]
        if "same" in condition:
            valid = equal
        elif "diff" in condition:
            valid = comparable & ~equal

        if "all" in condition:
            valid = np.all(valid, axis=1)
        elif "any" in condition:
            valid = np.any(valid, axis=1)

        return pairs[valid]


def _known_label_set(labels):
    """Return the known labels in a list or None for a missing list."""
    if pd.api.types.is_scalar(labels) and pd.isna(labels):
        return None
    return {label for label in labels if not pd.isna(label)}


class MatcherMultilabel:
    """
    Class to get pair of rows given contraints in the columns.

    Support one multilabel column.
    """

    def __init__(
        self, dframe: pd.DataFrame, columns: ColumnList, multilabel_col: str, seed: int
    ):
        self.multilabel_col = multilabel_col
        self.size = dframe.shape[0]
        self.original_index = dframe.index
        profiles = dframe[list(columns)]
        self._profile_values = {
            col: profiles[col].to_numpy() for col in profiles.columns
        }
        self.multilabel_set = dframe[multilabel_col].map(_known_label_set).to_numpy()
        exploded = dframe.reset_index(drop=True).explode(multilabel_col)
        self._exploded_positions = exploded.index.to_numpy()
        self.matcher = Matcher(exploded.reset_index(drop=True), columns, seed)

    def get_all_pairs(
        self,
        sameby: str | ColumnList | ColumnDict,
        diffby: str | ColumnList | ColumnDict,
    ):
        """Get distinct profile pairs in each matching group.

        Each comparison requires known values on both sides. A pair satisfies
        ``diffby`` on the multilabel column when its known lists are disjoint.
        """
        sameby, diffby = self.matcher._normalize_sameby_diffby(sameby, diffby)
        sameby, diffby = self.matcher._validate_inputs(sameby, diffby)
        multilabel = self.multilabel_col
        exploded_diffby = {
            "all": [col for col in diffby["all"] if col != multilabel],
            # A label set can satisfy any-difference, so the other columns
            # cannot filter exploded candidates in this case.
            "any": [] if multilabel in diffby["any"] else diffby["any"],
        }
        rules = self._difference_columns(diffby)
        grouped = any(sameby.values())
        if not grouped and not any(exploded_diffby.values()):
            candidates = itertools.combinations(range(self.size), 2)
            return {None: self._profile_pairs(candidates, rules)}

        pairs = self.matcher.get_all_pairs(
            sameby, exploded_diffby, original_index=False
        )
        result = {}
        for key, values in pairs.items():
            rows = np.asarray(values, dtype=np.intp).reshape(-1, 2)
            profiles = np.sort(self._exploded_positions[rows], axis=1)
            distinct = np.unique(profiles[profiles[:, 0] != profiles[:, 1]], axis=0)
            profile_pairs = self._profile_pairs(distinct, rules)
            if profile_pairs or not grouped:
                result[key] = profile_pairs
        return result

    def _profile_pairs(self, pairs, rules):
        if any(rules):
            pairs = ((a, b) for a, b in pairs if self._eligible(a, b, rules))
        return [(self.original_index[a], self.original_index[b]) for a, b in pairs]

    def _difference_columns(self, rules):
        def get_columns(columns):
            return [
                (col == self.multilabel_col, self._profile_values[col])
                for col in columns
            ]

        return get_columns(rules["all"]), get_columns(rules["any"])

    def _eligible(self, a, b, rules):
        def differs(rule):
            multilabel, values = rule
            if multilabel:
                left, right = self.multilabel_set[a], self.multilabel_set[b]
                return left is not None and right is not None and left.isdisjoint(right)
            left, right = values[a], values[b]
            return not pd.isna(left) and not pd.isna(right) and left != right

        diffby_all, diffby_any = rules
        return all(map(differs, diffby_all)) and (
            not diffby_any or any(map(differs, diffby_any))
        )

    def _sample_profile_pairs(self, diffby, size, n_tries, *, exact_fallback=False):
        if size == 0:
            return
        if self.size < 2:
            raise ValueError(
                "Could not find a valid pair with fewer than two profiles."
            )
        sameby, diffby = self.matcher._normalize_sameby_diffby([], diffby)
        if len(diffby["all"]) or len(diffby["any"]):
            _, diffby = self.matcher._validate_inputs(sameby, diffby)
        rules = self._difference_columns(diffby)

        rng = self.matcher.rng
        for _ in range(size * n_tries):
            # Each ordered distinct pair has the same proposal probability.
            a = rng.integers(self.size)
            b = rng.integers(self.size - 1)
            b += b >= a
            if not self._eligible(a, b, rules):
                continue
            yield a, b
            size -= 1
            if size == 0:
                return
        if exact_fallback and size > 0 and n_tries > 0:
            yield from self._sample_exact_profile_pairs(rules, size)
            return
        raise ValueError("Number of tries exhausted. Could not find a valid pair.")

    def _sample_exact_profile_pairs(self, rules, size):
        # Count the support and draw ranks into a second pass over it. The
        # search has at most two passes and stores only the requested draws.
        def eligible():
            for a, b in itertools.combinations(range(self.size), 2):
                if self._eligible(a, b, rules):
                    yield a, b

        count = sum(1 for _ in eligible())
        if count == 0:
            raise ValueError("Could not find a valid pair.")

        ordered_ranks = self.matcher.rng.integers(2 * count, size=size)
        ranks = ordered_ranks // 2
        pairs = np.empty((size, 2), dtype=np.intp)
        support = eligible()
        previous_rank = -1
        for i in np.argsort(ranks):
            rank = int(ranks[i])
            if rank != previous_rank:
                pair = next(itertools.islice(support, rank - previous_rank - 1, None))
                previous_rank = rank
            pairs[i] = pair[::-1] if ordered_ranks[i] % 2 else pair
        yield from map(tuple, pairs)

    def sample_null_pair(self, diffby: str | ColumnList | ColumnDict, n_tries=5):
        """Sample a distinct profile pair satisfying the difference rules.

        The proposal is uniform over distinct profile pairs. Raise ValueError
        if no proposal satisfies the rules within ``n_tries``.
        """
        a, b = next(self._sample_profile_pairs(diffby, 1, n_tries))
        return self.original_index[a], self.original_index[b]

    def get_null_pairs(
        self,
        diffby: str | ColumnList | ColumnDict,
        size: int,
        n_tries=5,
        progress_bar: bool = True,
    ):
        """Sample null pairs with a shared proposal budget and a sparse fallback.

        After ``size * n_tries`` proposals, sample any remaining draws by
        scanning the eligible pair support without storing it.
        """
        iterator = self._sample_profile_pairs(
            diffby, size, n_tries, exact_fallback=True
        )
        if progress_bar:
            from tqdm.auto import tqdm

            iterator = tqdm(iterator, total=size)

        return self.original_index.to_numpy()[
            np.asarray(list(iterator), dtype=np.intp).reshape(-1, 2)
        ]


def find_pairs(
    dframe: Union[pd.DataFrame, duckdb.DuckDBPyRelation],
    sameby: Union[str, ColumnList],
    diffby: Union[str, ColumnList],
    rev: bool = False,
) -> np.ndarray:
    """Find the indices pairs sharing values in `sameby` columns but not on `diffby` columns.

    If `rev`  is True sameby and diffby are swapped.
    Pairs use the numeric DataFrame index or a relation's ``index`` column.
    Index labels must be unique integers representable as ``uint32``.
    Each ``sameby`` or ``diffby`` comparison requires a known value on both rows.
    Floating-point NaNs in DuckDB relations count as missing.
    """
    sameby, diffby = _validate(sameby, diffby)

    if len(set(sameby).intersection(diffby)):
        raise ValueError("sameby and diffby must be disjoint lists")

    if rev:
        sameby, diffby = diffby, sameby
    with _matching_source(dframe, [*sameby, *diffby]) as (source, row, aliases):
        candidates = _matching_candidates(source, row, aliases, sameby, diffby)
        pairs = candidates.select(f"a.{row} AS row_1, b.{row} AS row_2")
        return _fetch_pairs(pairs)


def _quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


_PAIR_ID_MAX = np.iinfo(np.uint32).max
_PAIR_ID_ERROR = (
    "Pair matching requires unique integers in the uint32 range as index labels."
)
_PAIR_ID_SQL_TYPES = {
    "tinyint",
    "smallint",
    "integer",
    "bigint",
    "hugeint",
    "utinyint",
    "usmallint",
    "uinteger",
    "ubigint",
    "uhugeint",
    "float",
    "double",
    "decimal",
}


def _dataframe_row_ids(index: pd.Index):
    """Validate row IDs before any conversion to the pair output dtype."""
    if index.empty:
        return np.empty(0, dtype=np.uint32)
    if isinstance(index, pd.RangeIndex):
        if 0 <= index.min() <= index.max() <= _PAIR_ID_MAX:
            return index
        raise ValueError(_PAIR_ID_ERROR)

    values = index.to_numpy()
    if values.dtype.kind in "iuf":
        valid = 0 <= values.min().item() <= values.max().item() <= _PAIR_ID_MAX
        if valid and values.dtype.kind == "f":
            valid = np.equal(values, np.trunc(values)).all()
    elif values.dtype.kind == "O" and pd.api.types.infer_dtype(
        values, skipna=False
    ) in {
        "integer",
        "floating",
        "mixed-integer-float",
        "decimal",
    }:
        valid = all(
            not pd.isna(value) and 0 <= value <= _PAIR_ID_MAX and value == int(value)
            for value in values
        )
    else:
        valid = False
    if not valid or not index.is_unique:
        raise ValueError(_PAIR_ID_ERROR)
    return values.astype(np.uint32, copy=False)


def _relation_row_id_column(source: duckdb.DuckDBPyRelation) -> str:
    """Validate the relation's index in its owning connection."""
    fields = [i for i, name in enumerate(source.columns) if name.lower() == "index"]
    if len(fields) != 1:
        raise ValueError("A DuckDB relation must have exactly one 'index' column.")
    position = fields[0]
    if source.types[position].id not in _PAIR_ID_SQL_TYPES:
        raise ValueError(_PAIR_ID_ERROR)
    row = _quote_identifier(source.columns[position])
    count, unique = source.aggregate(
        "count(*), count(DISTINCT CASE"
        f" WHEN {row} = trunc({row}) THEN try_cast({row} AS UINTEGER) END)"
    ).fetchall()[0]
    if count != unique:
        raise ValueError(_PAIR_ID_ERROR)
    return row


@contextmanager
def _matching_source(dframe, columns, multilabel_col=None):
    """Expose only columns used by a match and keep its connection alive."""
    if isinstance(dframe, duckdb.DuckDBPyRelation):
        row = _relation_row_id_column(dframe)
        aliases = {name: _quote_identifier(name) for name in columns}
        types = {}
        for name, dtype in zip(dframe.columns, dframe.types):
            # DuckDB folds ASCII letters only, including in quoted identifiers.
            types.setdefault(name.encode().lower(), dtype)
        float_types = {"float", "double"}
        # A native relation can retain IEEE NaNs as values. Pandas input
        # already maps them to SQL NULL, which cannot satisfy = or <>.
        known = [
            f"NOT isnan({alias})"
            for name, alias in aliases.items()
            if name != multilabel_col
            and (dtype := types.get(name.encode().lower())) is not None
            and dtype.id in float_types
        ]
        source = dframe.filter(" AND ".join(known)) if known else dframe
        if multilabel_col is not None:
            source = _known_label_elements(
                source,
                aliases[multilabel_col],
                types.get(multilabel_col.encode().lower()),
            )
        yield source, row, aliases
        return

    # DuckDB compares identifiers case-insensitively, even when quoted. Use
    # unique internal aliases to preserve exact pandas column names and row IDs.
    row_ids = _dataframe_row_ids(dframe.index)
    aliases = {name: f"col_{i}" for i, name in enumerate(dict.fromkeys(columns))}
    frame = dframe[list(aliases)].copy(deep=False)
    frame.columns = list(aliases.values())
    if multilabel_col is not None:
        name = aliases[multilabel_col]
        frame[name] = _as_label_lists(frame[name])
    frame["copairs_row_id"] = row_ids
    with duckdb.connect(":memory:") as connection:
        source = connection.from_df(frame)
        if multilabel_col is not None:
            name = aliases[multilabel_col]
            source = _known_label_elements(
                source, name, dict(zip(source.columns, source.types))[name]
            )
        yield source, "copairs_row_id", aliases


def _known_label_elements(source, label, dtype):
    """Drop missing elements (NULL, and NaN in float lists) from label lists.

    Matching then compares only known labels: list_intersect ignores NULL
    elements, but whole-list inequality would compare them.
    """
    if dtype is None or dtype.id not in {"list", "array"}:
        return source
    keep = "item IS NOT NULL"
    if dict(dtype.children)["child"].id in {"float", "double"}:
        keep += " AND NOT isnan(item)"
    return source.project(
        f"* REPLACE (list_filter({label}, lambda item: {keep}) AS {label})"
    )


def _matching_candidates(source, row, aliases, sameby, diffby):
    conditions = [f"a.{row} < b.{row}"]
    conditions.extend(f"a.{aliases[name]} = b.{aliases[name]}" for name in sameby)
    conditions.extend(f"a.{aliases[name]} <> b.{aliases[name]}" for name in diffby)
    return source.set_alias("a").join(source.set_alias("b"), " AND ".join(conditions))


def _fetch_pairs(relation):
    values = relation.fetchnumpy()
    return np.array((values["row_1"], values["row_2"]), dtype=np.uint32).T


def _validate(sameby, diffby):
    if isinstance(sameby, str):
        warnings.warn(
            "Passing strings to 'sameby' is deprecated and will be removed in v0.5.3.",
            DeprecationWarning,
            stacklevel=2,
        )
        sameby = (sameby,)
    if isinstance(diffby, str):
        warnings.warn(
            "Passing strings to 'diffby' is deprecated and will be removed in v0.5.3.",
            DeprecationWarning,
            stacklevel=2,
        )
        diffby = (diffby,)

    if not (len(sameby) or len(diffby)):
        raise ValueError("at least one should be provided")

    return sameby, diffby


def find_pairs_multilabel(
    dframe: Union[pd.DataFrame, duckdb.DuckDBPyRelation],
    sameby: Union[str, ColumnList],
    diffby: Union[str, ColumnList],
    multilabel_col: str,
    backend: Literal["numpy", "numba", "cuda"] = "numpy",
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Find pairs of rows in a DataFrame that have the same or different values in certain columns.

    The function takes into account columns with multiple labels (i.e., a list of identifiers).

    Parameters
    ----------
    dframe : Union[pd.DataFrame, duckdb.DuckDBPyRelation]
        Input DataFrame.
    sameby : Union[str, ColumnList]
        List of column names to consider for finding identical values.
    diffby : Union[str, ColumnList]
        List of column names to consider for finding different values.
    multilabel_col : str
        Name of the column containing multiple labels.
    backend : {"numpy", "numba", "cuda"}
        ``"numpy"`` (default) matches in DuckDB SQL. ``"numba"`` (install
        ``copairs[numba]``) enumerates pairs through an inverted label index
        when the input allows it (a DataFrame with a default index, list cells
        without missing or repeated labels, one label type, and a bounded
        number of shared-label pairs), and uses SQL otherwise. The bound
        limits the index's eager expansion. Matching results can still be
        large. Both backends find the same pairs, possibly in a different order.
        ``"cuda"`` uses Numba for matching.

    Returns
    -------
    np.ndarray
        Array of pairs using the numeric DataFrame index or a relation's ``index`` column.
        Index labels must be unique integers representable as ``uint32``.
        With ``multilabel_col`` in ``sameby``, also the labels and the number of
        pairs of each label, pairs grouped by label.

    Notes
    -----
    The function asserts that `multilabel_col` is present in either `sameby` or `diffby`.
    Comparisons require a known value on both rows. An empty label list is a
    known set of labels. Missing elements in a present list are ignored.
    """
    find, _ = _multilabel_matcher(dframe, multilabel_col, kernels("ap_cpu", backend))
    return find(sameby, diffby)


def _multilabel_matcher(dframe, multilabel_col: str, fastap=None):
    """Return the pair finder and indexed label counts, or None for SQL counts.

    Given ``fastap`` (:mod:`copairs.fastap`), every call takes its pairs
    from one inverted label index built here, where the input allows it (see
    :func:`find_pairs_multilabel`), and uses SQL otherwise.
    """
    found = counts = None
    if (
        fastap is not None
        and isinstance(dframe, pd.DataFrame)
        and dframe.index.equals(pd.RangeIndex(len(dframe)))
    ):
        _dataframe_row_ids(dframe.index)
        labels = _as_label_lists(dframe[multilabel_col])
        dframe = dframe.assign(**{multilabel_col: labels})
        index = fastap.multilabel.multilabel_pairs(
            dframe, multilabel_col, with_counts=True
        )
        if index is not None:
            found, sizes = index
            counts = (found[0], sizes)

    def find(sameby, diffby):
        sameby, diffby = _validate(sameby, diffby)
        sameby = list(sameby)
        diffby = list(diffby)
        assert (multilabel_col in sameby) or (multilabel_col in diffby), (
            f"Missing {multilabel_col} in sameby and diffby"
        )
        # find_pairs' check on the monolabel columns, which the label index
        # skips; multilabel_col may be in both (label lists that differ).
        if set(sameby).difference([multilabel_col]).intersection(diffby):
            raise ValueError("sameby and diffby must be disjoint lists")
        if found is None:
            return _find_pairs_multilabel_sql(
                dframe,
                sameby,
                diffby,
                multilabel_col,
                ordered=fastap is not None,
            )
        return fastap.multilabel.indexed_pairs(
            dframe, sameby, diffby, multilabel_col, found
        )

    return find, counts


def _find_pairs_multilabel_sql(
    dframe, sameby, diffby, multilabel_col, *, ordered=False
):
    """:func:`find_pairs_multilabel` in DuckDB SQL.

    With ``ordered``, pairs are also sorted by their row positions (within
    each label when the label column is shared) instead of following DuckDB's
    row order. Shared labels are always sorted.
    """
    shared = multilabel_col in sameby
    sameby = [name for name in sameby if name != multilabel_col]
    if not shared:
        diffby = [name for name in diffby if name != multilabel_col]

    columns = [*sameby, *diffby, multilabel_col]
    with _matching_source(dframe, columns, multilabel_col) as (source, row, aliases):
        # Join on the other metadata rules before expanding shared labels.
        label = aliases[multilabel_col]
        candidates = _matching_candidates(source, row, aliases, sameby, diffby)
        if not shared:
            # DuckDB can return an empty intersection when the right list is NULL.
            candidates = candidates.filter(
                f"a.{label} IS NOT NULL AND b.{label} IS NOT NULL"
            )
        overlap = candidates.select(
            f"a.{row} AS row_1, b.{row} AS row_2, "
            f"list_intersect(a.{label}, b.{label}) AS shared_items"
        )
        if not shared:
            negatives = overlap.filter("len(shared_items) = 0").select("row_1, row_2")
            return _fetch_pairs(
                negatives.order("row_1, row_2") if ordered else negatives
            )

        by_label = overlap.select("row_1, row_2, unnest(shared_items) AS matched_item")
        order = "matched_item, row_1, row_2" if ordered else "matched_item"
        pairs = _fetch_pairs(by_label.order(order).select("row_1, row_2"))
        counts = (
            by_label.aggregate("matched_item, count(*) AS n_pairs", "matched_item")
            .order("matched_item")
            .fetchnumpy()
        )
        return pairs, counts["matched_item"], counts["n_pairs"]


def _as_label_lists(labels: pd.Series) -> pd.Series:
    """Cells as lists, converting ExtensionArray cells from groupby().unique().

    pandas groupby().unique() can produce ExtensionArray cells, which DuckDB
    otherwise infers as VARCHAR instead of LIST. Keep NumPy arrays and missing
    cells intact; list(ndarray) would leave unsupported NumPy scalar elements.
    """
    return labels.map(
        lambda labels: (
            labels.tolist()
            if isinstance(labels, pd.api.extensions.ExtensionArray)
            else labels
        )
    )


def _pair_keys(pairs: np.ndarray) -> np.ndarray:
    """uint64 keys ``i << 32 | j`` of ``(i, j)`` pairs; they sort like the pairs."""
    pairs = np.asarray(pairs)
    high = pairs[:, 0].astype(np.uint64) << np.uint64(32)
    return high | pairs[:, 1].astype(np.uint64)


def _key_pairs(keys: np.ndarray) -> np.ndarray:
    """uint32 ``(i, j)`` pairs of :func:`_pair_keys` keys."""
    return np.stack(
        [keys >> np.uint64(32), keys & np.uint64(0xFFFFFFFF)], axis=1
    ).astype(np.uint32)


# Rows per chunk of _sorted_unique's check: 2 MiB of keys.
_SORTED_CHECK_ROWS = 2**18


def _sorted_unique(pairs: np.ndarray) -> bool:
    """Whether ``(i, j)`` pairs are strictly increasing, chunk by chunk.

    Consecutive chunks overlap by one row, so order across their boundary is
    checked too; the temporaries are a few chunk-sized arrays.
    """
    step = _SORTED_CHECK_ROWS
    for start in range(0, len(pairs) - 1, step):
        keys = _pair_keys(pairs[start : start + step + 1])
        if not (keys[1:] > keys[:-1]).all():
            return False
    return True


def _unique_pairs(pairs: np.ndarray) -> np.ndarray:
    """``np.unique(pairs, axis=0)`` for uint32 ``(i, j)`` pairs, via packed keys.

    Pairs that are already sorted and unique, such as the label index's pairs
    sharing no label, are returned as they are, after a check in bounded
    memory.
    """
    if _sorted_unique(pairs):
        return pairs
    return _key_pairs(np.unique(_pair_keys(pairs)))
