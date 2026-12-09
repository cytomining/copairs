# AP null sampling

For AP p-values and [copied mAP p-values](map-nulls.md#copied), copairs draws
exact random samples from the AP null with Philox and Vitter's Algorithm A.
The p-value functions process draws in chunks and sample them again on each
call. See the [0.7.0 migration guide](migration-0.7.0.md) for changes to seeded
results and disk caching.

```python
from copairs.map import mean_average_precision
from copairs.map.average_precision import p_values

ap_pvalues = p_values(ap, null_size=10_000, seed=0)
copied_map = mean_average_precision(
    ap, ["compound"], null_size=10_000, threshold=0.05,
    seed=0, null="copied",
)
```

## Reproduce draws and p-values

Use a seed in `[0, 2**64)` to reproduce the draws or pass `None` for fresh
entropy on each call. A draw depends on the seed, pair counts, and draw index.
Copairs counts a null value when it equals or exceeds the observed score minus
the [rounding tolerance](map-nulls.md#numerical-policy-and-reproducibility).
Pass `null_size=0` to validate inputs and return `NaN` p-values without
generating draws.

Use `copairs.nulls.ap_nulls` when you need the draws themselves. It returns the
full array. Use the p-value functions to process draws in chunks.

## Choose a backend

See [GPU acceleration](cuda.md) for AP and copied mAP sampling on CUDA.

`backend="auto"` selects Numba when it imports and NumPy otherwise. Both
engines return the same draws and p-values for the same copairs revision. Install
the optional accelerator with `pip install 'copairs[numba]'`, or choose an
engine explicitly with `backend="numba"` or `backend="numpy"`. Where exposed,
`max_workers` controls the NumPy sampler. Use `NUMBA_NUM_THREADS` to set the
Numba thread count.
