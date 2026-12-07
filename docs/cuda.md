# GPU acceleration

On Linux or Windows with an NVIDIA GPU and a compatible driver, install
the optional CUDA 12 backend.

```bash
pip install 'copairs[gpu]'
```

The extra installs Numba and the `cupy-cuda12x` wheel. CuPy also needs
CUDA libraries from a CUDA 12 toolkit or from
`pip install 'cupy-cuda12x[ctk]'`. copairs compiles its kernels at runtime
with NVRTC and uses cuBLAS for batched AP draws.

Call `copairs.nulls.available_backends()` to check for `"cuda"` on the current
CUDA device. An explicit CUDA operation reports missing dependencies or an
unavailable device.
Use the multiprocessing `spawn` start method when workers need CUDA after
the parent has initialized it.

## Average precision

Pass `backend="cuda"` to `copairs.map.average_precision` or
`copairs.map.multilabel.average_precision`. The GPU computes supported pair
similarities and single-label AP, streaming negatives in chunks. Numba
handles matching by label, per-label AP and AP normalization. See
[AP performance](ap-performance.md) for supported distance kernels and
what to expect for near-tied similarities.

## Null sampling

Pass `backend="cuda"` for AP p-values, AP null draws, or copied mAP p-values.
The GPU runs the Philox sampler and counts exceedances. Automatic backend
selection considers CPU engines only. See [AP null sampling](ap-null-sampling.md)
for reproducibility.

The joint and permutation mAP samplers use Numba when given
`backend="cuda"`. If AP was computed using CUDA similarity kernels, the
permutation null reuses those kernels on the original CUDA device when
recomputing similarities.
