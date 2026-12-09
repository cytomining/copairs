# copairs.replicating

With multiple `sameby` columns, `corr_from_pairs` and `corr_between_replicates`
return correlation statistics indexed by a pandas `MultiIndex`, with one level
per grouping column. Their second return value is the median number of distinct
profiles represented in each group's pairs. Use positional feature row indices
when supplying pairs.

`correlation_test` and `correlation_test_from_pairs` default to the historical
number of pairs per null sample. This is the median number of distinct first
endpoints in each replicate group's pairs, rounded down and capped at 50. For
five profiles with all ten possible pairs, this gives four pairs per null
sample. Pass `null_pairs_per_sample` to choose a different width. When reusing
stored null pairs, pass the width used to generate them if it differed from
the default.

::: copairs.replicating
