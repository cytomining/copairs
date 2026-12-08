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
