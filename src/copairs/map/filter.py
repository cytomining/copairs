"""Functions to support query-like syntax when finding the matches."""

import re
import ast
import itertools
from typing import List, Tuple
from collections.abc import Callable

import numpy as np
import pandas as pd

# Elements per slice of the finiteness check; its boolean temporary stays near 1 MB.
_FINITE_BLOCK = 1 << 20


def validate_pipeline_input(
    meta: pd.DataFrame,
    feats: np.ndarray,
    columns: list[str],
    *,
    distance: str | Callable | None = None,
) -> None:
    """Validate the metadata and features for consistency and completeness.

    Parameters
    ----------
    meta : pd.DataFrame
        The metadata DataFrame describing the profiles.
    feats : np.ndarray or pd.DataFrame
        The feature matrix where rows correspond to profiles in the metadata.
    columns : list[str]
        List of column names in the metadata to validate for null values.
    distance : str or callable, optional
        Metric used to score pairs. ``"cosine"`` and ``"abs_cosine"`` require
        nonzero rows and ``"correlation"`` requires nonconstant rows. By default
        (``None``), and for any other metric or a callable, no metric-specific
        check runs.

    Raises
    ------
    ValueError:
        - If any of the specified metadata columns contain null values.
        - If the number of rows in the metadata and features are not equal.
        - If the feature matrix has invalid shape or values for the metric.
    """
    # Check for null values in the specified metadata columns
    if meta[columns].isna().any(axis=None):
        raise ValueError("metadata columns should not have null values.")

    feats = np.asarray(feats)
    if feats.ndim != 2 or feats.shape[1] == 0:
        raise ValueError("features must be a 2D matrix with at least one column.")
    if len(meta) != len(feats):
        raise ValueError("Metadata and features must have the same number of rows.")
    if feats.dtype.kind not in "biu" and not _all_finite(feats):
        if np.isnan(feats).any():
            raise ValueError("features should not have null values.")
        raise ValueError("features should not have infinite values.")
    _validate_angular_rows(feats, distance)


def _validate_angular_rows(
    feats: np.ndarray, distance: str | Callable | None, *pairs: np.ndarray
) -> None:
    """Reject undefined angular rows, limited to the pairs when supplied."""
    if not isinstance(distance, str):
        return
    if distance in {"cosine", "abs_cosine"}:
        invalid = ~feats.any(axis=1)
        message = f"{distance} is undefined for zero-norm feature rows."
    elif distance == "correlation":
        invalid = feats.min(axis=1) == feats.max(axis=1)
        message = "correlation is undefined for constant feature rows."
    else:
        return
    if not invalid.any():
        return
    if pairs:
        paired = np.zeros(len(feats), dtype=bool)
        for pair_set in pairs:
            paired[pair_set[:, 0]] = True
            paired[pair_set[:, 1]] = True
        if not (invalid & paired).any():
            return
    raise ValueError(message)


def _all_finite(feats: np.ndarray) -> bool:
    """``np.isfinite(feats).all()`` without an n x d boolean temporary."""
    rows = max(1, _FINITE_BLOCK // feats.shape[1])
    return all(
        np.isfinite(feats[start : start + rows]).all()
        for start in range(0, max(len(feats), 1), rows)
    )


def flatten_str_list(*args):
    """Collect distinct specifications in their first occurrence order."""
    columns = []
    for col in args:
        if isinstance(col, str):
            columns.append(col)
        elif isinstance(col, dict):
            columns.extend(itertools.chain.from_iterable(col.values()))
        else:
            columns.extend(col)
    return list(dict.fromkeys(columns))


def prepare_pipeline_input(
    meta: pd.DataFrame,
    feats: np.ndarray,
    *rules,
    distance: str | Callable = "cosine",
):
    """Resolve pair rules, apply their combined row filter and validate the inputs.

    Returns the filtered metadata and features, and each rule's resolved columns.
    The filtered inputs are validated as :func:`validate_pipeline_input` does for
    ``distance``.
    """
    feats = np.asarray(feats)
    if feats.ndim == 0:
        raise ValueError("features must be a 2D matrix with at least one column.")
    if len(meta) != len(feats):
        raise ValueError("Metadata and features must have the same number of rows.")

    queries, resolved = _resolve_columns(flatten_str_list(*rules), meta.columns)
    columns = flatten_str_list(*resolved.values())
    resolved_rules = []
    for rule in rules:
        if isinstance(rule, str):
            names = resolved[rule]
            resolved_rules.append(names[0] if len(names) == 1 else names)
        else:
            resolved_rules.append(flatten_str_list(*(resolved[spec] for spec in rule)))
    if queries:
        keep = _filter_positions(meta, queries)
        meta = meta.iloc[keep]
        # keep is sorted and unique: as many positions as rows is every row in order.
        if len(keep) < len(feats):
            feats = feats[keep]
    validate_pipeline_input(meta, feats, columns, distance=distance)
    return meta, feats, resolved_rules


def evaluate_and_filter(
    df: pd.DataFrame, columns: List[str]
) -> Tuple[pd.DataFrame, List[str]]:
    """Evaluate query filters and filter the metadata DataFrame based on specified columns.

    This function processes column specifications, extracts any filter conditions,
    applies these conditions to the metadata DataFrame, and returns the filtered metadata
    along with the updated list of columns.

    Parameters
    ----------
    df : pd.DataFrame
        The metadata DataFrame containing information about profiles to be filtered.
    columns : List[str]
        A list of metadata column names.

    Returns
    -------
    Tuple[pd.DataFrame, List[str]]
        - The filtered metadata DataFrame.
        - The updated list of columns after processing any filter specifications.
    """
    # Extract query filters from the column specifications
    query_list, columns = extract_filters(columns, df.columns)

    # Apply the extracted filters to the metadata DataFrame
    df = apply_filters(df, query_list)

    # Return the filtered metadata DataFrame and the updated list of columns
    return df, columns


def extract_filters(
    columns: List[str], df_columns: List[str]
) -> Tuple[List[str], List[str]]:
    """Extract and validate query filters from selected metadata columns.

    Parameters
    ----------
    columns : List[str]
        A list of selected metadata column names or query expressions. Query expressions
        can use comparisons and membership tests on matching columns.
    df_columns : List[str]
        All available metadata column names to validate against.

    Returns
    -------
    Tuple[List[str], List[str]]
        - `queries_to_eval`: A list of valid query expressions to evaluate.
        - `parsed_cols`: A list of valid metadata column names extracted from the input `columns`.

    Raises
    ------
    ValueError:
        - If a metadata column or query expression is invalid (e.g., references a non-existent column).
        - If a predicate in a query uses different columns.
        - If duplicate queries are found for the same metadata column.
    """
    queries, resolved = _resolve_columns(columns, df_columns)
    return queries, flatten_str_list(*resolved.values())


# Match literals first so that quoted operators and backticks stay intact.
_QUERY_SYNTAX = re.compile(
    r"'''(?:\\.|[^\\])*?'''|"
    r'"""(?:\\.|[^\\])*?"""|'
    r"""'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|`(?P<column>[^`]+)`|[&|]"""
)


def _query_predicates(node):
    """Yield clauses joined by boolean operators outside other expressions."""
    if isinstance(node, ast.BoolOp):
        for value in node.values:
            yield from _query_predicates(value)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.Invert)):
        yield from _query_predicates(node.operand)
    else:
        yield node


def _query_columns(expression, df_columns):
    """Find the metadata columns, requiring one per query predicate."""
    prefix = "_copairs_query_column_"
    while prefix in expression:
        prefix = "_" + prefix
    aliases = {}

    def replace(match):
        if match["column"] is not None:
            alias = f"{prefix}{len(aliases)}"
            aliases[alias] = match["column"]
            return alias
        # Match the precedence of & and | in pandas eval.
        return {"&": " and ", "|": " or "}.get(match[0], match[0])

    try:
        tree = ast.parse(_QUERY_SYNTAX.sub(replace, expression).strip(), mode="eval")
    except SyntaxError as e:
        raise ValueError(f"Invalid query or metadata column name: {expression}") from e

    names = []
    for clause in _query_predicates(tree.body):
        identifiers = {
            aliases.get(node.id, node.id)
            for node in ast.walk(clause)
            if isinstance(node, ast.Name)
        }
        found = identifiers.intersection(df_columns)
        if len(found) > 1:
            raise ValueError(
                "Use one column with constants in each predicate. "
                f"Query {expression!r} uses multiple columns in a predicate."
            )
        names.extend(found)
    return list(dict.fromkeys(names))


def _resolve_columns(columns, df_columns):
    queried = set()
    queries = []
    resolved = {}
    for spec in dict.fromkeys(columns):
        if spec in df_columns:
            names = [spec]
        else:
            names = _query_columns(spec, df_columns)
            if not names:
                raise ValueError(f"Invalid query or metadata column name: {spec}")
            queries.append(spec)
            for name in names:
                if name in queried:
                    raise ValueError(f"Duplicate queries for column: {name}")
                queried.add(name)
        resolved[spec] = names
    return queries, resolved


def apply_filters(df: pd.DataFrame, query_list: List[str]) -> pd.DataFrame:
    """Combine and apply query filters to a DataFrame.

    This function takes a list of query expressions and applies them to a DataFrame
    to filter its rows. If no query expressions are provided, the original DataFrame
    is returned unchanged.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to which the filters will be applied.
    query_list : List[str]
        A list of query expressions (e.g., "column_name > 5"). These expressions
        should follow the syntax supported by `pd.DataFrame.query`.

    Returns
    -------
    pd.DataFrame
        The DataFrame filtered based on the provided query expressions.

    Raises
    ------
    ValueError:
        - If the combined query results in an empty DataFrame.
        - If the combined query expression is invalid.
    """
    if not query_list:
        return df
    return df.iloc[_filter_positions(df, query_list)]


def _filter_positions(df: pd.DataFrame, query_list: list[str]) -> np.ndarray:
    combined_query = " & ".join(f"({query})" for query in query_list)
    # A sort can discard its index, or duplicate labels can hide a reorder.
    # Evaluate against unique, non-default positions while leaving index
    # references in the expression bound to the original labels.
    source = df.copy(deep=False)
    # An unnamed temporary index would expose a spurious ilevel_0.
    position = "_copairs_position"
    while position in combined_query:
        position = "_" + position
    source.index = pd.RangeIndex(1, len(df) + 1, name=position)
    labels = {}
    if "index" in combined_query and "index" not in df.columns:
        labels["index"] = df.index.to_series(index=source.index)
    for level, name in enumerate(df.index.names):
        key = f"ilevel_{level}" if name is None else str(name)
        if key in combined_query and key not in df.columns:
            labels[key] = df.index.get_level_values(level).to_series(index=source.index)
    try:
        mask = source.eval(combined_query, resolvers=[labels])
    except (NameError, SyntaxError, TypeError, ValueError, NotImplementedError) as e:
        raise ValueError(
            f"Invalid combined query expression: {combined_query}. Error: {e}"
        ) from e
    if not isinstance(mask, pd.Series) or not pd.api.types.is_bool_dtype(mask.dtype):
        raise ValueError(
            f"Query must select rows with a boolean mask: {combined_query}"
        )
    if not mask.index.equals(source.index):
        raise ValueError(f"Query must preserve row order and length: {combined_query}")
    keep = np.flatnonzero(mask.to_numpy(dtype=bool, na_value=False))
    if not len(keep):
        raise ValueError(
            f"Invalid combined query expression: {combined_query}. No data matched the query."
        )
    return keep
