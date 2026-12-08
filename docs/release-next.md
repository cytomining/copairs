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

`Matcher` and `MatcherMultilabel` now follow the SQL matchers for scalar
metadata comparisons. A comparison requires a known value on both profiles.
For `diffby: any`, one known difference is enough to satisfy the rule.
This also applies when sampling pairs for replicate-correlation nulls.
Multilabel `diffby` requires a present label list on each profile. An explicit
empty list represents a known empty set.

## Average precision inputs

`average_precision` and its multilabel counterpart now raise `ValueError`
when a feature row is all zero (`cosine`, `abs_cosine`) or constant
(`correlation`). They used to return `NaN` or undefined average precisions
for those rows.

A rule query that compares two columns in one clause, such as `a == b`,
`a in b` or `a + b > 1`, now raises `ValueError`. Such a query used to
resolve to one of the columns and skip the missing-value check on the other.
Clauses joined by `and`, `or`, `&` or `|` may still name different columns.
