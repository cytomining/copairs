"""Hierarchical FDR correction for grouped hypothesis testing."""

import logging
from numbers import Real

import numpy as np
import pandas as pd
from scipy.special import digamma
from statsmodels.stats.multitest import multipletests

logger = logging.getLogger("copairs")


def _multipletests(
    pvals: np.ndarray, method: str = "fdr_bh"
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Correct only tested p-values; retain missing results and unknown rejection."""
    pvals = np.asarray(pvals, dtype=float)
    valid = ~np.isnan(pvals)
    corrected = np.full(len(pvals), np.nan)
    reject = np.zeros(len(pvals), dtype=bool)
    sidak = bonf = np.nan
    if valid.any():
        reject[valid], corrected[valid], sidak, bonf = multipletests(
            pvals[valid], method=method
        )
    if not valid.all():
        reject = pd.array(reject, dtype="boolean")
        reject[~valid] = pd.NA
    return reject, corrected, sidak, bonf


def check_group_columns(columns, name, frame=None):
    """Return a nonempty list of distinct grouping column names, or raise."""
    if isinstance(columns, str):
        columns = [columns]
    elif not isinstance(columns, (list, tuple, pd.Index)):
        raise ValueError(
            f"{name} must be a column name or a nonempty list of column names"
        )
    columns = list(columns)
    if not columns or any(
        not isinstance(column, str) or not column for column in columns
    ):
        raise ValueError(f"{name} must contain nonempty string column names")
    if len(set(columns)) != len(columns):
        raise ValueError(f"{name} must contain distinct column names")
    if frame is not None:
        for column in columns:
            if list(frame.columns).count(column) != 1:
                raise ValueError(
                    f"{name} column {column!r} must occur exactly once in the input"
                )
    return columns


def check_hierarchical_by(hierarchical_by: list[str], sameby: list[str]) -> None:
    """Raise ValueError unless ``hierarchical_by`` is a nonempty proper subset."""
    hierarchical_by = check_group_columns(hierarchical_by, "hierarchical_by")
    sameby = check_group_columns(sameby, "sameby")
    if not set(hierarchical_by).issubset(set(sameby)):
        raise ValueError(
            f"hierarchical_by columns {hierarchical_by} must be a subset of "
            f"sameby columns {sameby}"
        )

    if set(hierarchical_by) == set(sameby):
        raise ValueError(
            f"hierarchical_by columns {hierarchical_by} must be a proper subset of "
            f"sameby columns {sameby}. If they are equal, use standard correction "
            f"by not specifying hierarchical_by."
        )


def check_fdr_threshold(threshold: float) -> None:
    """Require a finite target in the closed unit interval."""
    if (
        isinstance(threshold, (bool, np.bool_))
        or not isinstance(threshold, Real)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("threshold must be a finite number between 0 and 1.")


def check_fdr_dependence(dependence: str) -> None:
    """Validate the dependence model for hierarchical correction."""
    if not isinstance(dependence, str) or dependence not in ("prds", "arbitrary"):
        raise ValueError("dependence must be 'prds' or 'arbitrary'.")


def _simes(pvals: pd.Series) -> float:
    ordered = np.sort(pvals.dropna().to_numpy(dtype=float))
    if not len(ordered):
        return np.nan
    return min(1.0, np.min(ordered * len(ordered) / np.arange(1, len(ordered) + 1)))


def _mark_significance(map_scores, threshold, *, existing_only=False):
    """Keep significance unknown for untested rows instead of comparing NaN."""
    for score, flag in (
        ("p_value", "below_p"),
        ("corrected_p_value", "below_corrected_p"),
    ):
        if existing_only and flag not in map_scores:
            continue
        significant = map_scores[score] < threshold
        if map_scores[score].isna().any():
            significant = significant.astype("boolean").mask(map_scores[score].isna())
        map_scores[flag] = significant
    return map_scores


def apply_hierarchical_fdr_correction(
    map_scores: pd.DataFrame,
    hierarchical_by: list[str],
    sameby: list[str],
    *,
    threshold: float = 0.05,
    dependence: str = "prds",
) -> pd.DataFrame:
    """Apply two-level TreeBH to valid p-values.

    Stage 1 selects families. Stage 2 applies the Benjamini–Hochberg (BH)
    procedure within each selected family, with a selection adjustment.

    Parameters
    ----------
    map_scores : pd.DataFrame
        DataFrame containing mAP scores with a 'p_value' column.
    hierarchical_by : list
        Metadata column(s) defining the group structure (e.g., ['compound']).
    sameby : list
        Metadata column(s) used for mAP calculation (e.g., ['compound', 'dose']).
    threshold : float
        Target FDR at the family level and target selective FDR at the leaf
        level, between 0 and 1 inclusive. A test passes when its adjusted
        value is below this threshold.
    dependence : {"prds", "arbitrary"}, default "prds"
        With independent p-values or positive regression dependence on the
        true nulls (PRDS), use Simes family p-values and BH for family selection.
        For arbitrary dependence, use Bonferroni family p-values, the
        Benjamini–Yekutieli procedure for family selection, and a harmonic
        adjustment within selected families.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with additional columns:
        - `corrected_p_value`: Leaf adjusted value for the supplied threshold
          (1.0 for tested leaves in groups that didn't pass Stage 1).
        - `stage1_p_value`: P-value for the family intersection null.
        - `stage1_corrected_p_value`: Adjusted Stage 1 p-value.
        - `stage1_significant`: Whether the group passed Stage 1.

    Raises
    ------
    ValueError
        If `hierarchical_by` is not a proper subset of `sameby` or the
        threshold or dependence model is invalid.

    Notes
    -----
    See Bogomolov et al., ``Hypotheses on a tree``, Sections 3.1 and 3.2
    (https://doi.org/10.1093/biomet/asaa086). Selective FDR averages the
    false discovery proportions within the selected families. Untested leaves
    and families are excluded. Recompute at a new threshold by passing this
    function's output back to it. Existing significance flags are refreshed.
    """
    check_fdr_threshold(threshold)
    check_fdr_dependence(dependence)
    sameby = check_group_columns(sameby, "sameby", map_scores)
    hierarchical_by = check_group_columns(hierarchical_by, "hierarchical_by")
    check_hierarchical_by(hierarchical_by, sameby)

    logger.info("Applying hierarchical FDR correction...")
    original_index = map_scores.index
    map_scores = map_scores.reset_index(drop=True)

    grouped = map_scores.groupby(hierarchical_by, observed=True)["p_value"]
    arbitrary = dependence == "arbitrary"
    if arbitrary:
        family_stats = grouped.agg(["min", "count"])
        family_p = (family_stats["min"] * family_stats["count"]).clip(upper=1.0)
    else:
        family_p = grouped.agg(_simes)
    _, family_adjusted, _, _ = _multipletests(
        family_p.to_numpy(dtype=float, na_value=np.nan),
        method="fdr_by" if arbitrary else "fdr_bh",
    )
    tested_families = family_p.notna()
    selected_families = family_adjusted < threshold
    stage1 = pd.DataFrame(
        {
            "stage1_p_value": family_p,
            "stage1_corrected_p_value": family_adjusted,
            "stage1_significant": pd.arrays.BooleanArray(
                selected_families, (~tested_families).to_numpy()
            ),
        }
    )
    stage1_by_row = map_scores[hierarchical_by].join(stage1, on=hierarchical_by)
    map_scores[stage1.columns] = stage1_by_row[stage1.columns]

    tested = map_scores["p_value"].notna() & map_scores["stage1_p_value"].notna()
    map_scores["corrected_p_value"] = np.where(tested, 1.0, np.nan)
    selected = map_scores.loc[map_scores["stage1_significant"].fillna(False)]
    n_families = int(tested_families.sum())
    n_selected = int(selected_families.sum())

    for _, family in selected.groupby(hierarchical_by, observed=True):
        leaf_p = family["p_value"].to_numpy(dtype=float, na_value=np.nan)
        _, leaf_adjusted, _, _ = _multipletests(leaf_p)
        scaled = leaf_adjusted * (n_families / n_selected)
        if arbitrary:
            n_leaves = int(np.count_nonzero(~np.isnan(leaf_p)))
            # H(m*k) for m tested families and k tested leaves in this family.
            scaled *= digamma(n_families * n_leaves + 1) + np.euler_gamma
        gate = family["stage1_corrected_p_value"].iloc[0]
        map_scores.loc[family.index, "corrected_p_value"] = np.clip(scaled, gate, 1.0)

    map_scores.index = original_index
    return _mark_significance(map_scores, threshold, existing_only=True)


def apply_fdr_correction(
    map_scores: pd.DataFrame,
    method: str = "fdr_bh",
) -> pd.DataFrame:
    """Apply standard FDR correction across all tests.

    Parameters
    ----------
    map_scores : pd.DataFrame
        DataFrame containing mAP scores with a 'p_value' column.
    method : str, optional
        Multiple testing correction method (default: 'fdr_bh').
        See statsmodels.stats.multitest.multipletests for options.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with 'corrected_p_value' column added.

    """
    map_scores = map_scores.copy()
    _, pvals_corrected, _, _ = _multipletests(map_scores["p_value"], method=method)
    map_scores["corrected_p_value"] = pvals_corrected
    return map_scores
