# Upcoming release changes

## Hierarchical mAP

Hierarchical mAP now uses the arbitrary-dependence variant of two-level
TreeBH. It computes Bonferroni family p-values, selects families with the
Benjamini–Yekutieli procedure, and tests their members with a selection and
dependence adjustment. Compared with 0.7.0, adjusted values and significance
calls can change. Recompute the correction when you change the threshold.
[TreeBH paper](https://doi.org/10.1093/biomet/asaa086)

## Replicate correlations

`corr_from_pairs` and `corr_between_replicates` now return a pandas
`MultiIndex` for multiple `sameby` columns. Each matching column gets its
own index level. Use `reset_index()` to bring those levels into the table.
See [replicating](api/replicating.md) for the sampling width and precomputed
null pair options.

The second value they return is now the median number of distinct profiles in
a group's pairs, which is `k` for a group of `k` replicates with all its pairs.
It used to be the median number of distinct first endpoints, `k - 1` for such
a group.

## Pair matching

`find_pairs` and `find_pairs_multilabel` now treat a missing value in a
`diffby` column as different from every value, including another missing
value, as `Matcher` does. They used to drop every pair with a missing value
in a `diffby` column. A missing value still never satisfies `sameby`. The
average-precision functions reject missing values in rule columns, so only
direct calls to the matching functions are affected.

## Average precision inputs

`average_precision` and its multilabel counterpart now raise `ValueError`
when a feature row is all zero (`cosine`, `abs_cosine`) or constant
(`correlation`). They used to return `NaN` or undefined average precisions
for those rows.

A rule query that compares two columns in one clause, such as `a == b`,
`a in b` or `a + b > 1`, now raises `ValueError`. Such a query used to
resolve to one of the columns and skip the missing-value check on the other.
Clauses joined by `and`, `or`, `&` or `|` may still name different columns.
