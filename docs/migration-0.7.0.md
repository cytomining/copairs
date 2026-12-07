# Migrating to copairs 0.7.0

This guide describes the planned switch to streamed AP null sampling. The
switch can change seeded AP and copied mAP p-values. To reproduce results
from 0.6.0, use the pinned 0.6.0 software environment and the original inputs,
parameters, and seed. See [AP null sampling](ap-null-sampling.md) for the new
sampler and available backends.

## Update calls

- Remove `cache_dir` from `compute.get_null_dists`, `get_map_pvalue`,
  `mean_average_precision`, and `mean_average_precision_hierarchical`.
  Pass `progress_bar` by keyword to `get_null_dists`. That function accepts
  it for compatibility and returns a full array of draws. For the mAP
  functions, pass arguments after `max_workers` by keyword, including
  `pos_pairs`, `null`, and `pairs`.
- Remove `sampler=` if you used the interim development API. Choose the
  computation engine with `backend="auto"`, `"numpy"`, or `"numba"`.
  Joint and permutation mAP sampling default to NumPy. Copied mAP sampling
  defaults to `"auto"`. The default mAP model is `null="permutation"`.
- Replace calls to `compute.random_ap` and `compute.null_dist_cached` with
  `copairs.nulls.ap_nulls` for a materialized array of AP null draws, or use
  the p-value functions to process the draws in chunks.

```python
from copairs import compute
from copairs.map import mean_average_precision

draws = compute.get_null_dists(confs, 10_000, seed=0, progress_bar=False)
result = mean_average_precision(
    ap, ["compound"], null_size=10_000, threshold=0.05, seed=0,
    null="copied", progress_bar=False,
)
```

## Review changes to numerical results

- The sampler uses a Philox stream keyed by seed and pair-count configuration.
  Each draw also depends on its index in the stream. The random stream
  differs from 0.6.0, so reusing a seed can produce different draws. Seeds
  must be integers in `[0, 2**64)`. Pass `None` for fresh entropy, generated
  once per call.
- AP p-values now use dtype-aware inclusive ties. Copied mAP counts ties
  against float64 null draws. Both use `(hits + 1) / (draws + 1)` for positive
  draw counts. The [rounding tolerance](map-nulls.md#numerical-policy-and-reproducibility)
  can count very close distinct values as ties.
- The AP and joint mAP null p-value functions preserve `NaN` for missing
  observations.
  `compute.get_null_dists` returns `NaN` draws for configurations without
  positives. For mAP, `null_size=0` returns scores with missing p-values
  and significance flags of `pd.NA`.
- For fixed inputs, a fixed seed, and the same copairs revision, the NumPy
  and optional Numba engines return identical draws and p-values.

## Disk cache

Copairs no longer reads or writes AP null draws in `~/.copairs` or a custom
cache directory. Each call computes the requested draws. Keep older cache
files if you still run copairs 0.6.0. Numba can cache its compiled kernels
separately from the AP draws.
