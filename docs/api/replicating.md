# copairs.replicating

With multiple `sameby` columns, `corr_from_pairs` and `corr_between_replicates`
return correlation statistics indexed by a pandas `MultiIndex`, with one level
per grouping column. Use positional feature row indices when supplying pairs.

`correlation_test` uses the median number of valid observed pair correlations
per group, capped at 50, as the number of pairs per null sample.
`correlation_test_from_pairs` uses the historical block width by default for
stored pairs. Pass `null_pairs_per_sample` to use the width you chose when
generating the null pairs, including the median observed pair count.

::: copairs.replicating
