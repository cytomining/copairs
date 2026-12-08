"""Hierarchical FDR correction for grouped hypothesis testing."""

import logging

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


def apply_hierarchical_fdr_correction(
    map_scores: pd.DataFrame,
    hierarchical_by: list[str],
    sameby: list[str],
    *,
    threshold: float = 0.05,
) -> pd.DataFrame:
    """Apply two-level TreeBH for arbitrarily dependent valid p-values.

    Stage 1 uses a Bonferroni family p-value and selects families with the
    Benjamini–Yekutieli procedure. Stage 2 applies BH within the selected
    families using the selection and dependence adjustment in TreeBH.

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
        level. A test passes when its adjusted value is below this threshold.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with additional columns:
        - `corrected_p_value`: Leaf adjusted value for the supplied threshold
          (1.0 for tested leaves in groups that didn't pass Stage 1).
        - `stage1_p_value`: Bonferroni p-value for the family intersection null.
        - `stage1_corrected_p_value`: BY-adjusted Stage 1 p-value.
        - `stage1_significant`: Whether the group passed Stage 1.

    Raises
    ------
    ValueError
        If `hierarchical_by` is not a proper subset of `sameby`.

    Notes
    -----
    See Bogomolov et al., ``Hypotheses on a tree``, Section 3.2
    (https://doi.org/10.1093/biomet/asaa086). Selective FDR averages the
    false discovery proportions within the selected families. Untested leaves
    and families are excluded. Recompute the correction to change the threshold.
    """
    sameby = check_group_columns(sameby, "sameby", map_scores)
    hierarchical_by = check_group_columns(hierarchical_by, "hierarchical_by")
    check_hierarchical_by(hierarchical_by, sameby)

    logger.info("Applying hierarchical FDR correction...")
    map_scores = map_scores.copy()

    family_stats = map_scores.groupby(hierarchical_by, observed=True)["p_value"].agg(
        ["min", "count"]
    )
    family_p = (family_stats["min"] * family_stats["count"]).clip(upper=1.0)
    _, family_adjusted, _, _ = _multipletests(
        family_p.to_numpy(dtype=float, na_value=np.nan), method="fdr_by"
    )
    tested_families = family_p.notna()
    selected_families = family_adjusted < threshold
    stage1 = pd.DataFrame(
        {
            "stage1_p_value": family_p,
            "stage1_corrected_p_value": family_adjusted,
            "stage1_significant": pd.array(selected_families, dtype="boolean"),
        }
    )
    stage1.loc[~tested_families, "stage1_significant"] = pd.NA
    map_scores = map_scores.merge(stage1.reset_index(), on=hierarchical_by, how="left")

    tested = map_scores["p_value"].notna() & map_scores["stage1_p_value"].notna()
    map_scores["corrected_p_value"] = np.where(tested, 1.0, np.nan)
    selected = map_scores.loc[map_scores["stage1_significant"].fillna(False)]
    n_families = int(tested_families.sum())
    n_selected = int(selected_families.sum())

    for _, family in selected.groupby(hierarchical_by, observed=True):
        leaf_p = family["p_value"].to_numpy(dtype=float, na_value=np.nan)
        _, leaf_adjusted, _, _ = _multipletests(leaf_p)
        n_leaves = int(np.count_nonzero(~np.isnan(leaf_p)))
        # H(m*k) is the harmonic number for m tested families and k tested
        # leaves in this family. Digamma computes it without a table of size m*k.
        harmonic = digamma(n_families * n_leaves + 1) + np.euler_gamma
        scaled = leaf_adjusted * (n_families / n_selected) * harmonic
        gate = family["stage1_corrected_p_value"].iloc[0]
        map_scores.loc[family.index, "corrected_p_value"] = np.clip(scaled, gate, 1.0)

    return map_scores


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
