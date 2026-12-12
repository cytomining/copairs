# Upcoming release changes

## Hierarchical mAP

Hierarchical mAP now uses two-level TreeBH at the requested threshold. The
default uses Simes family p-values and Benjamini–Hochberg under independence
or positive regression dependence on the true nulls (PRDS). Set
`dependence="arbitrary"` for Bonferroni family p-values, Benjamini–Yekutieli
family selection, and a harmonic adjustment within families. That option
can require more null draws for p-values small enough to pass both stages.
Recompute the correction when you change the threshold or dependence model.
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

`correlation_test` and `correlation_test_from_pairs` both keep the historical
default width for null samples. The width uses the first-endpoint count and
is capped at 50 pairs per sample. Both accept `null_pairs_per_sample`.

## Pair matching

`Matcher` and `MatcherMultilabel` now follow the SQL matchers for scalar
metadata comparisons. A comparison requires a known value on both profiles.
For `diffby: any`, one known difference is enough to satisfy the rule.
This also applies when sampling pairs for replicate-correlation nulls.
Multilabel `diffby` requires a present label list on each profile. An explicit
empty list represents a known empty set. Native DuckDB relations also treat
floating-point NaNs as missing in scalar metadata and label lists.

## Average precision inputs

`average_precision` and its multilabel counterpart now raise `ValueError`
when a paired feature row is all zero (`cosine`, `abs_cosine`) or constant
(`correlation`). AP remains undefined for profiles with no positive pairs.

A rule query can use one metadata column per predicate. Expressions such as
`a == b`, `a in b`, `a + b > 1`, and `(a & b) == 0` raise `ValueError`.
Clauses joined by `and`, `or`, `&` or `|` can name different columns.
A column can appear in a query and as a plain match column.

Both AP entry points reject non-finite similarity scores before ranking
observed pairs on the CPU. SciPy estimates the scale for `seuclidean` and
`mahalanobis` separately in each batch. Even a globally variable feature
can have zero variance in a small batch. For a fixed scale, pass a callable
that uses the same variance or inverse covariance for every pair.
