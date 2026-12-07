"""Tests for the optional CUDA backend (CuPy, ``pip install 'copairs[gpu]'``).

Tests marked ``needs_gpu`` run only where CuPy compiles kernels for a visible
GPU. The others cover machines without one: CuPy missing, CuPy installed
without a usable GPU, a GPU whose kernels fail to compile, and ``"auto"``
staying on the CPU where only an explicit ``"cuda"`` runs the GPU.
"""

import types
import warnings
import importlib.util
import multiprocessing
from weakref import ref

import numpy as np
import pandas as pd
import pytest

from copairs import nulls, compute, _backend, matching
from copairs.map import multilabel, average_precision, mean_average_precision
from copairs.nulls import backend, pvalues, sampler
from tests.helpers import (
    fake_gpu,
    run_isolated,
    without_modules,
    brute_map_pvalues,
)
from tests.markers import GPU, HAS_NUMBA, needs_gpu, needs_cupy
from copairs.map.normalization import normalize_ap
from copairs.map.average_precision import _FeatureSimilarity

CONFS = np.array(
    [[1, 1], [1, 7], [2, 2], [3, 10], [5, 20], [9, 49], [40, 45], [99, 1099], [3, 1000]]
)
# The guided gap search, then float32-stepped gap loops below 2**24 ranks.
# Without its error band the float32 loop changed 671 of 30,000 samples of
# similar loop configurations in a CPU emulation of the kernel.
WIDE = np.array(
    [[2, 5000], [3, 3000], [8, 20000], [4, 70000], [200, 30_000], [1000, 5000]]
)

# Calls that select the CUDA backend, run in a child interpreter: CALLS for the
# nulls, AP_CALLS for the AP stage.
_SETUP = """
import sys
import importlib.util
import numpy as np
import pandas as pd
from copairs import nulls, compute
from copairs.map import average_precision, mean_average_precision, multilabel

FRAME = pd.DataFrame({"g": ["a", "a"], "average_precision": [0.5, 0.6],
                      "normalized_average_precision": 0.0, "n_pos_pairs": 1,
                      "n_total_pairs": 10})
CALLS = [
    "nulls.ap_nulls([[2, 5]], 4, 0, backend='cuda')",
    "nulls.ap_pvalues([0.5], [0], [[2, 5]], 4, 0, backend='cuda')",
    "nulls.map_pvalues([0.5], [0, 1], [0], [1], [[2, 5]], 4, 0, backend='cuda')",
    "compute.get_null_dists(np.array([[2, 10]]), 10, 0, progress_bar=False,"
    " backend='cuda')",
    "compute.get_null_dists(np.array([[0, 10]]), 10, 0, backend='cuda')",
    "compute.p_values(np.array([0.5]), [[2, 10]], 10, 0, progress_bar=False,"
    " backend='cuda')",
    "compute.p_values(np.array([]), np.empty((0, 2)), 10, 0, backend='cuda')",
    "mean_average_precision(FRAME, ['g'], 10, 0.05, 0, progress_bar=False,"
    " null='copied', backend='cuda')",
    "mean_average_precision(FRAME.iloc[:0], ['g'], 10, 0.05, 0, null='copied',"
    " backend='cuda')",
]
META = pd.DataFrame({"l": list("aabb"), "p": list("xyxy")})
LABELS = META.assign(l=[["a"], ["a", "b"], ["b"], ["b"]])
AP_CALLS = [
    "average_precision(META, np.eye(4), ['l'], ['p'], [], ['l'], backend='cuda')",
    "multilabel.average_precision(LABELS, np.eye(4), ['l'], ['p'], [], ['l'], 'l',"
    " backend='cuda')",
]
if all(importlib.util.find_spec(name) for name in ("numba", "llvmlite")):
    from copairs.fastap.draws import _draw_average_precisions

    AP_CALLS.append(
        "_draw_average_precisions(np.eye(4), [[0, 1]], [[2, 3]], backend='cuda')"
    )


def raises(error, *needles, calls=CALLS + AP_CALLS):
    for call in calls:
        try:
            eval(call)
        except error as exc:
            assert all(n in str(exc) for n in needles), (call, exc)
        else:
            raise AssertionError(f"{call} did not raise {error.__name__}")
"""


def test_cuda_without_cupy_names_the_extra():
    """Without CuPy, "auto" stays on the CPU and "cuda" names the gpu extra."""
    result = run_isolated(
        without_modules("cupy")
        + _SETUP
        + "assert 'cuda' not in nulls.available_backends()\n"
        "assert nulls.resolve_backend('auto') != 'cuda'\n"
        "raises(ImportError, 'CuPy', \"pip install 'copairs[gpu]'\")\n"
        "assert 'cupy' not in sys.modules\n"
    )
    assert result.returncode == 0, result.stderr


def test_cuda_rejects_removed_sampler_argument(monkeypatch):
    """The removed sampler argument raises before any CUDA probe."""

    def unexpected_probe():
        pytest.fail("Invalid sampler argument should raise before probing CUDA")

    monkeypatch.setattr(backend, "_import_cuda_backend", unexpected_probe)
    with pytest.raises(TypeError, match="sampler"):
        compute.get_null_dists(CONFS, 10, 0, sampler="legacy", backend="cuda")
    with pytest.raises(TypeError, match="sampler"):
        compute.p_values([0.5], [[2, 5]], 10, 0, sampler="legacy", backend="cuda")
    with pytest.raises(TypeError, match="sampler"):
        mean_average_precision(
            pd.DataFrame(),
            ["g"],
            10,
            0.05,
            0,
            null="copied",
            sampler="legacy",
            backend="cuda",
        )


@needs_cupy
@pytest.mark.skipif(GPU, reason="a CUDA GPU is usable here")
def test_cuda_without_a_gpu():
    """With CuPy but no usable GPU, "auto" uses the CPU silently; "cuda" raises.

    A missing driver or device is not a misconfiguration, so it warns nothing;
    the error of an explicit "cuda" names the gpu extra and the reason.
    """
    result = run_isolated(
        _SETUP + "import warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    backends = nulls.available_backends()\n"
        "    auto = nulls.resolve_backend('auto')\n"
        "assert 'cuda' not in backends and auto != 'cuda', (backends, auto)\n"
        "shown = [str(w.message) for w in caught if 'CUDA' in str(w.message)\n"
        "         or 'CuPy' in str(w.message)]\n"
        "assert not shown, shown\n"
        "raises(RuntimeError, 'found none', \"pip install 'copairs[gpu]'\")\n"
    )
    assert result.returncode == 0, result.stderr


def test_auto_skips_a_cupy_that_fails_to_import(tmp_path):
    """An installed CuPy that fails to import is not listed, with one warning.

    The warning points at the caller of available_backends, and
    ``backend="cuda"`` raises the import error itself.
    """
    fake = tmp_path / "cupy"
    fake.mkdir()
    (fake / "__init__.py").write_text('raise ImportError("simulated broken cupy")\n')
    result = run_isolated(
        f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\n"
        + _SETUP
        + "import warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    assert 'cuda' not in nulls.available_backends()\n"
        "    assert nulls.resolve_backend('auto') != 'cuda'\n"
        "shown = [w for w in caught if 'CuPy' in str(w.message)]\n"
        "assert len(shown) == 1, [str(w.message) for w in shown]\n"
        "assert 'simulated broken cupy' in str(shown[0].message), shown[0]\n"
        "assert shown[0].filename == '<string>', shown[0].filename\n"
        "raises(ImportError, 'simulated broken cupy')\n"
    )
    assert result.returncode == 0, result.stderr


def test_installed_backends_looked_up_once(monkeypatch):
    """Listing and resolving backends looks each optional package up once.

    ``importlib.util.find_spec`` costs about 0.1 ms, on every call before.
    """
    looked_up = []
    find_spec = importlib.util.find_spec

    def counting(name, *args):
        looked_up.append(name)
        return find_spec(name, *args)

    for f in vars(_backend).values():
        if hasattr(f, "cache_clear"):
            f.cache_clear()  # refilled below, with the same answers
    monkeypatch.setattr(importlib.util, "find_spec", counting)
    for _ in range(3):
        nulls.available_backends()
        nulls.resolve_backend("auto")
    assert sorted(looked_up) == ["cupy", "numba"]


@pytest.mark.skipif(not HAS_NUMBA, reason="Numba optional extra is unavailable")
def test_cpu_steps_run_on_numba_under_cuda():
    """normalize_ap and find_pairs_multilabel have no GPU kernels: "cuda" runs them on Numba.

    They give Numba's results and ask for no GPU, which would raise here
    (no CuPy or no GPU).
    """
    frame = pd.DataFrame({"l": [["a"], ["a", "b"], ["b"]], "p": [0, 1, 2]})
    ap, num_pos, num_neg = np.array([0.5, 0.25, 1.0]), np.array([2, 1, 3]), 4
    np.testing.assert_array_equal(
        normalize_ap(ap, num_pos, num_neg, backend="cuda"),
        normalize_ap(ap, num_pos, num_neg, backend="numba"),
    )
    got = matching.find_pairs_multilabel(frame, ["l"], [], "l", backend="cuda")
    expected = matching.find_pairs_multilabel(frame, ["l"], [], "l", backend="numba")
    assert len(got) == len(expected) == 3
    for g, e in zip(got, expected):
        np.testing.assert_array_equal(g, e)


@needs_cupy
@pytest.mark.parametrize(
    "missing", [("numba", "llvmlite"), ("llvmlite",)], ids=["numba", "llvmlite"]
)
def test_cuda_ap_stage_without_numba_names_the_extra(missing):
    """The CUDA AP stage runs some steps on Numba, so without it "cuda" names the extra.

    So does a Numba without its compiler, llvmlite. The probe is stubbed to
    find a usable GPU, so the Numba import is what fails.
    """
    check = (
        "from copairs import _cuda\n"
        "_cuda.require = lambda: None\n"
        "assert len(AP_CALLS) == 2\n"
        "raises(ImportError, 'Numba', \"pip install 'copairs[gpu]'\", calls=AP_CALLS)\n"
    )
    result = run_isolated(without_modules(*missing) + _SETUP + check)
    assert result.returncode == 0, result.stderr


@needs_cupy
def test_import_does_not_load_cupy():
    """Importing copairs and running the default paths leave CuPy unloaded.

    ``"auto"``, the null functions' default, never runs the GPU, so it does
    not import CuPy either; only ``"cuda"`` and ``available_backends`` do.
    """
    result = run_isolated(
        "import sys\n"
        "import numpy as np\n"
        "import copairs, copairs.map, copairs.compute, copairs.nulls\n"
        "import copairs.map.multilabel, copairs.nulls.sampler\n"
        + ("import copairs.fastap\n" if HAS_NUMBA else "")
        + "from copairs import map, nulls\n"
        "from tests.helpers import simulate_random_dframe\n"
        "rng = np.random.default_rng(0)\n"
        "meta = simulate_random_dframe(60, {'p': 3, 'l': 6}, ['l'], ['p'], rng)\n"
        "feats = rng.normal(size=(len(meta), 4))\n"
        "ap = map.average_precision(meta, feats, ['l'], [], [], ['l'],\n"
        "                           progress_bar=False)\n"
        "map.mean_average_precision(ap, ['l'], null_size=10, threshold=0.05,\n"
        "                           seed=0, progress_bar=False)\n"
        "nulls.ap_nulls([[2, 5]], 4, 0, backend='numpy')\n"
        "nulls.ap_nulls([[2, 5]], 4, 0)\n"
        "nulls.ap_pvalues([0.5], [0], [[2, 5]], 4, 0)\n"
        "assert nulls.resolve_backend('auto') != 'cuda'\n"
        + ("nulls.ap_nulls([[2, 5]], 4, 0, backend='numba')\n" if HAS_NUMBA else "")
        + "assert 'cupy' not in sys.modules\n"
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def cuda_runtime(monkeypatch):
    """Isolate CUDA caches and emulate current-device selection."""
    from copairs import _cuda

    caches = [f for f in vars(_cuda).values() if hasattr(f, "cache_clear")]
    for cache in caches:
        cache.cache_clear()
    monkeypatch.setattr(_cuda, "_initialised_in", None)
    monkeypatch.setattr(_cuda, "_reported", set())
    current_device = 0

    class Device:
        def __init__(self, device_id=None):
            self.id = current_device if device_id is None else device_id

        def __enter__(self):
            nonlocal current_device
            self.previous = current_device
            current_device = self.id
            return self

        def __exit__(self, *exc):
            nonlocal current_device
            current_device = self.previous
            return False

    monkeypatch.setattr(_cuda.cp.cuda, "Device", Device)
    yield _cuda
    monkeypatch.undo()
    for cache in caches:
        cache.cache_clear()


@pytest.fixture
def mixed_cuda_devices(cuda_runtime, monkeypatch):
    """Emulate a failed compiler probe on device 0 and success on device 1."""
    runtime = cuda_runtime
    compiled = []

    def compile_probe():
        device_id = runtime.cp.cuda.Device().id
        compiled.append(device_id)
        if device_id == 0:
            raise RuntimeError("cannot compile on device 0")

    monkeypatch.setattr(runtime.cp.cuda.runtime, "getDeviceCount", lambda: 2)
    monkeypatch.setattr(
        runtime.cp,
        "RawKernel",
        lambda *args, **kwargs: types.SimpleNamespace(compile=compile_probe),
    )
    return runtime, compiled


@needs_cupy
def test_cuda_probe_follows_the_current_device(mixed_cuda_devices):
    """A failed compile on one device does not hide a working device."""
    runtime, compiled = mixed_cuda_devices
    with pytest.warns(RuntimeWarning, match="cannot compile on device 0"):
        assert "cuda" not in nulls.available_backends()
    with runtime.cp.cuda.Device(1):
        assert "cuda" in nulls.available_backends()
        runtime.require()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "cuda" not in nulls.available_backends()
        with pytest.raises(RuntimeError, match="cannot compile on device 0"):
            runtime.require()
    assert compiled == [0, 1]


@needs_cupy
def test_cuda_recompute_probes_only_the_pinned_device(mixed_cuda_devices, monkeypatch):
    """AP recomputation can use a working device from a different calling device."""
    runtime, compiled = mixed_cuda_devices

    def similarity(pairs):
        assert runtime.cp.cuda.Device().id == 1
        return np.full(len(pairs), 0.5)

    import_backend = _backend.import_backend

    def stub_ap_kernels(module, backend):
        if module == "copairs.fastap.cuda":
            return types.SimpleNamespace(
                cp=runtime.cp, pair_similarity=lambda *args: similarity
            )
        return import_backend(module, backend)

    monkeypatch.setattr(_backend, "import_backend", stub_ap_kernels)
    recompute = _FeatureSimilarity(np.eye(2), "cosine", 10, "cuda", 1)
    assert runtime.cp.cuda.Device().id == 0
    np.testing.assert_array_equal(recompute(np.array([[0, 1]])), [0.5])
    assert runtime.cp.cuda.Device().id == 0
    assert compiled == [1]


@needs_cupy
def test_cuda_unavailable_when_kernels_cannot_compile(cuda_runtime, monkeypatch):
    """A visible GPU whose kernels fail to compile is not offered, with one warning.

    ``backend="cuda"`` then raises a RuntimeError that names the failure.
    """

    def broken(*args, **kwargs):
        raise RuntimeError("NVRTC not found")

    monkeypatch.setattr(cuda_runtime.cp, "RawKernel", broken)
    monkeypatch.setattr(cuda_runtime.cp.cuda.runtime, "getDeviceCount", lambda: 1)
    with pytest.warns(RuntimeWarning, match="fail to compile.*NVRTC not found") as seen:
        assert "cuda" not in nulls.available_backends()
    assert [w.filename for w in seen] == [__file__]  # the warning points here
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no second warning for this device
        assert nulls.resolve_backend("auto") != "cuda"
        with pytest.raises(RuntimeError, match=r"fail to compile.*copairs\[gpu\]"):
            nulls.ap_nulls(CONFS, 4, seed=0, backend="cuda")


@needs_cupy
def test_cuda_compile_failure_reported_once(cuda_runtime, monkeypatch):
    """An explicit "cuda" on a GPU whose kernels fail to compile only raises.

    The RuntimeError names the failure; neither it nor a later listing of
    the backends warns about the same failure again.
    """

    def broken(*args, **kwargs):
        raise RuntimeError("NVRTC not found")

    monkeypatch.setattr(cuda_runtime.cp, "RawKernel", broken)
    monkeypatch.setattr(cuda_runtime.cp.cuda.runtime, "getDeviceCount", lambda: 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeError, match=r"fail to compile.*NVRTC not found"):
            nulls.ap_nulls(CONFS, 4, seed=0, backend="cuda")
        assert "cuda" not in nulls.available_backends()


@needs_cupy
def test_cuda_probed_once_per_process(cuda_runtime, monkeypatch):
    """Check device visibility once in each process that can use the runtime."""
    calls = []

    def device_count():
        calls.append(1)
        return 0

    pid = [100]
    monkeypatch.setattr(cuda_runtime.cp.cuda.runtime, "getDeviceCount", device_count)
    monkeypatch.setattr(
        cuda_runtime, "os", types.SimpleNamespace(getpid=lambda: pid[0])
    )
    assert not cuda_runtime.usable() and not cuda_runtime.usable()
    assert len(calls) == 1
    pid[0] = 101
    assert not cuda_runtime.usable()
    assert len(calls) == 2


@needs_cupy
def test_forked_child_does_not_call_cuda(cuda_runtime, monkeypatch):
    """A child of a process whose probe found a GPU reports none, silently.

    It does not call CUDA: there, the device is still counted but the first
    kernel load fails (CUDADriverError), which would warn of a compile
    failure in every forked worker.
    """
    pid = [100]
    monkeypatch.setattr(
        cuda_runtime, "os", types.SimpleNamespace(getpid=lambda: pid[0])
    )
    monkeypatch.setattr(cuda_runtime.cp.cuda.runtime, "getDeviceCount", lambda: 1)
    monkeypatch.setattr(
        cuda_runtime.cp,
        "RawKernel",
        lambda *args, **kwargs: types.SimpleNamespace(compile=lambda: None),
    )
    assert cuda_runtime.usable()

    def fails(*args, **kwargs):
        pytest.fail("forked child accessed CUDA")

    pid[0] = 101
    monkeypatch.setattr(cuda_runtime.cp, "RawKernel", fails)
    monkeypatch.setattr(cuda_runtime.cp.cuda, "Device", fails)
    monkeypatch.setattr(cuda_runtime.cp.cuda.runtime, "getDeviceCount", fails)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not cuda_runtime.usable()
        for device_id in (None, 1):
            with pytest.raises(RuntimeError, match="forked from process 100"):
                cuda_runtime.require(device_id)


@pytest.fixture
def fake_runtime(cuda_runtime, monkeypatch):
    """:mod:`copairs._cuda` on a fake CuPy that records compiles and driver queries."""
    calls = types.SimpleNamespace(compiled=[], fetched=[], queried=[])

    class Device:
        def __init__(self, device_id=None):
            self.id = 0 if device_id is None else device_id

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        @property
        def attributes(self):
            raise AssertionError("queried every device attribute")

    class Module:
        def __init__(self, code, options):
            calls.compiled.append(code)

        def get_function(self, name):
            calls.fetched.append(name)
            return name

    def get_attribute(attr, device_id):
        calls.queried.append((attr, device_id))
        return 3

    runtime = types.SimpleNamespace(
        deviceGetAttribute=get_attribute, cudaDevAttrMultiProcessorCount=16
    )
    fake = types.SimpleNamespace(
        RawModule=Module, cuda=types.SimpleNamespace(Device=Device, runtime=runtime)
    )
    monkeypatch.setattr(cuda_runtime, "cp", fake)
    return cuda_runtime, calls


@needs_cupy
def test_cuda_kernels_looked_up_once(fake_runtime):
    """Launches reuse each kernel: one compile per source, one fetch per kernel."""
    cuda_runtime, calls = fake_runtime
    source = "// test_cuda_kernels_looked_up_once"
    for _ in range(3):
        assert cuda_runtime.kernel(source, "a") == "a"
        assert cuda_runtime.kernel(source, "b") == "b"
    assert calls.compiled == [source]
    assert calls.fetched == ["a", "b"]


@needs_cupy
def test_cuda_multiprocessor_count_read_once(fake_runtime):
    """Grids read the multiprocessor count once per device, as one attribute.

    ``Device().attributes`` would query every attribute of the device.
    """
    cuda_runtime, calls = fake_runtime
    for _ in range(3):
        assert cuda_runtime.grid(10**9) == (3 * 32,)
        assert cuda_runtime.grid(1000) == (4,)
    assert calls.queried == [(16, 0)]


@needs_cupy
def test_cuda_grid_shapes(fake_runtime):
    """Grids cover n threads in blocks of any size, up to 32 blocks per SM.

    A y dimension of ``rows`` blocks stays within CUDA's 65535 and above 0.
    """
    cuda_runtime, _ = fake_runtime  # 3 multiprocessors
    assert cuda_runtime.grid(0) == (1,)
    assert cuda_runtime.grid(100, block=32) == (4,)
    assert cuda_runtime.grid(10**9, block=32) == (96,)
    assert cuda_runtime.grid(10**9, blocks_per_sm=8) == (24,)
    assert cuda_runtime.grid(300, rows=7) == (2, 7)
    assert cuda_runtime.grid(300, rows=10**6) == (2, 65535)
    assert cuda_runtime.grid(300, rows=0) == (2, 1)


class _HostCuda:
    """Stands in for :mod:`copairs.nulls.cuda` on the CPU, recording its calls.

    Samples and counts with the NumPy backend, so p-values must equal NumPy's.
    """

    def __init__(self):
        self.calls = 0

    def plan_on_device(self, plan):
        return plan

    def ap_nulls(self, plan, size, start, dtype):
        self.calls += 1
        return sampler._ap_nulls(plan, size, start, "numpy", dtype)

    def ap_nulls_to_host(self, plan, size, start, dtype, budget_bytes):
        return self.ap_nulls(plan, size, start, dtype)

    def count_ge(self, null, thr, ptr, counts, budget_bytes):
        pvalues._count_ge_host(null, thr, ptr, counts)

    def group_counts(self, *args):
        return pvalues._host_group_counts(pvalues._group_ge_host, *args)


@pytest.fixture
def host_cuda(monkeypatch):
    """Make a GPU look usable and run :class:`_HostCuda` in place of its kernels."""
    fake = _HostCuda()
    for module in (backend, sampler, pvalues):
        monkeypatch.setattr(module, "_import_cuda_backend", lambda: fake)
    monkeypatch.setattr(_backend, "_cuda_usable", lambda: True)
    return fake


def test_auto_never_runs_cuda(host_cuda):
    """Automatic selection runs the CPU kernels even with a usable GPU."""
    assert nulls.resolve_backend("auto") == ("numba" if HAS_NUMBA else "numpy")
    rng = np.random.default_rng(0)
    confs = np.concatenate([CONFS, WIDE[:4]])
    conf_ix = rng.integers(len(confs), size=40)
    scores = rng.random(40)
    ptr, conf_cnt = np.array([0, 3, 5, len(confs)]), np.arange(1, len(confs) + 1)
    group_args = (ptr, np.arange(len(confs)), conf_cnt, confs)
    numpy = {
        "nulls": nulls.ap_nulls(confs, 300, 7, backend="numpy"),
        "ap": nulls.ap_pvalues(scores, conf_ix, confs, 300, 7, backend="numpy"),
        "map": nulls.map_pvalues(scores[:3], *group_args, 300, 7, backend="numpy"),
    }
    for name, on_gpu in (("auto", False), ("cuda", True)):
        host_cuda.calls = 0
        got = {
            "nulls": nulls.ap_nulls(confs, 300, 7, backend=name),
            "ap": nulls.ap_pvalues(
                scores, conf_ix, confs, 300, 7, backend=name, budget_bytes=2**12
            ),
            "map": nulls.map_pvalues(
                scores[:3], *group_args, 300, 7, backend=name, budget_bytes=2**12
            ),
        }
        if on_gpu:
            assert host_cuda.calls > 3, "the small budget samples in chunks"
        else:
            assert not host_cuda.calls, name
        for key, expected in numpy.items():
            np.testing.assert_array_equal(got[key], expected, err_msg=(name, key))
    host_cuda.calls = 0
    frame = pd.DataFrame(
        {
            "g": list("aabbb"),
            "average_precision": [0.5, 0.6, 0.1, 0.2, 0.9],
            "normalized_average_precision": 0.0,
            "n_pos_pairs": [1, 2, 3, 3, 1],
            "n_total_pairs": 10,
        }
    )
    for backend_name, use_gpu in (("auto", False), ("cuda", True)):
        for fn, args, options in (
            (compute.get_null_dists, (confs, 50, 1), {}),
            (compute.p_values, (scores[:5], confs[conf_ix[:5]], 200, 1), {}),
            (mean_average_precision, (frame, ["g"], 200, 0.05, 1), {"null": "copied"}),
        ):
            host_cuda.calls = 0
            fn(*args, **options, backend=backend_name, progress_bar=False)
            assert bool(host_cuda.calls) == use_gpu, (fn.__name__, backend_name)


@pytest.mark.skipif(not HAS_NUMBA, reason="Numba optional extra is unavailable")
@pytest.mark.parametrize("null", ["joint", "permutation"])
def test_cpu_only_nulls_run_on_numba_under_cuda(host_cuda, null):
    """The joint and permutation nulls have no GPU kernels: "cuda" runs them on Numba.

    Their p-values are Numba's, and no GPU kernel runs where a GPU is usable.
    """
    meta = pd.DataFrame({"g": np.repeat(list("abcdef"), 4), "p": np.tile(range(4), 6)})
    feats = np.random.default_rng(1).standard_normal((len(meta), 5))
    labels = meta.assign(g=[[g] for g in meta["g"]])
    frames = (
        average_precision(meta, feats, ["g"], [], ["p"], ["g"], progress_bar=False),
        multilabel.average_precision(
            labels, feats, ["g"], [], ["p"], ["g"], "g", progress_bar=False
        ),
    )
    for frame in frames:
        options = dict(progress_bar=False, null=null)
        got = [
            mean_average_precision(frame, ["g"], 50, 0.05, 0, backend=b, **options)
            for b in ("cuda", "numba")
        ]
        pd.testing.assert_frame_equal(*got)
    assert not host_cuda.calls


def _numpy_ap_nulls(num_pos, total, k0, k1, start, size, n_conf, out):
    """Run the sampler kernel on the fake GPU's arrays with the NumPy backend."""
    plan = (num_pos, total, k0, k1)
    out[...] = sampler._ap_nulls(plan, int(size), int(start), "numpy", out.dtype)


@needs_cupy
@pytest.mark.parametrize("budget", [1, 64, 2**30])
def test_cuda_nulls_sampled_within_budget(monkeypatch, budget):
    """On the GPU, ap_nulls holds at most its budget of samples at a time.

    Chunks of rows, or of one row, are copied into the host output, which
    equals NumPy's; get_null_dists uses the same path.
    """
    kernels = {"ap_nulls_f32": _numpy_ap_nulls, "ap_nulls_f64": _numpy_ap_nulls}
    _, launches = fake_gpu(monkeypatch, kernels)
    monkeypatch.setattr(sampler, "DEFAULT_BUDGET", budget)
    confs = np.concatenate([CONFS, [[0, 5]]])  # no positives: NaN, not sampled
    for dtype in (np.float64, np.float32):
        expected = nulls.ap_nulls(CONFS, 40, 3, start=5, backend="numpy", dtype=dtype)
        launches.clear()
        got = nulls.ap_nulls(CONFS, 40, 3, start=5, backend="cuda", dtype=dtype)
        assert isinstance(got, np.ndarray) and got.dtype == dtype
        np.testing.assert_array_equal(got, expected)
        sizes = [args[-1].nbytes for _, args in launches]
        assert max(sizes) <= max(budget, np.dtype(dtype).itemsize), sizes
        assert sum(sizes) == expected.nbytes
        assert (len(launches) > 1) == (budget < expected.nbytes)
    expected = compute.get_null_dists(confs, 40, 3, backend="numpy", progress_bar=False)
    launches.clear()
    got = compute.get_null_dists(confs, 40, 3, backend="cuda", progress_bar=False)
    np.testing.assert_array_equal(got, expected)
    assert launches
    assert np.isnan(got[-1]).all()


@needs_cupy
def test_float32_gap_band_covers_rounding():
    """The float32 gap loop's band covers its worst-case rounding at every step.

    After ``g`` steps the float32 product is within ``(1 +- 2^-24)^(2g + 1)``
    of the exact product, the float64 one within ``(1 +- 2^-53)^(2g + 1)``,
    and ``uf`` and each threshold round once more. A float32 step (or stop)
    then implies the float64 step (or stop) for every ``g < F32_MAX_GAP``,
    with ``band``, ``1 + band`` and ``1 - band`` rounded as the kernel does.
    Products stay normal floats, since ``u >= 1e-30`` and factors ``> 2^-24``.
    """
    from copairs.nulls.cuda import _AP_NULLS, F32_MAX_GAP

    assert "(float)(2 * gap + 4) * 1.2e-7f" in _AP_NULLS  # the band checked here
    assert "u < 1e-30" in _AP_NULLS and "remaining >= (1LL << 24)" in _AP_NULLS
    assert 1e-30 * 2.0**-24 * (1 - 2.0**-24) ** 3 > np.finfo(np.float32).tiny
    e32, e64 = 2.0**-24, 2.0**-53
    for start in range(0, F32_MAX_GAP, 1 << 20):
        g = np.arange(start, min(F32_MAX_GAP, start + (1 << 20)))
        band = (2 * g + 4).astype(np.float32) * np.float32(1.2e-7)
        hi = (np.float32(1) + band).astype(np.float64)
        lo = (np.float32(1) - band).astype(np.float64)
        n = 2.0 * g + 1
        # log A_g >= 0: a float32 step implies the float64 product exceeds u.
        log_a = np.log(hi) + 2 * np.log1p(-e32) + n * (np.log1p(-e64) - np.log1p(e32))
        assert log_a.min() > 1e-12, g[np.argmin(log_a)]
        # log B_g <= 0: a float32 stop implies the float64 product is <= u
        # (with lo <= 0 the loop never stops in float32).
        ok = lo > 0
        log_b = np.log(lo[ok]) + 2 * np.log1p(e32)
        log_b += n[ok] * (np.log1p(e64) - np.log1p(-e32))
        assert not ok.any() or log_b.max() < -1e-12, g[ok][np.argmax(log_b)]


@needs_gpu
def test_cuda_samples_and_pvalues_bitwise_numpy():
    """CUDA samples and p-values are NumPy's bit for bit.

    The wide configurations step long gaps below 2**24 ranks, where the
    float32 loop runs.
    """
    confs = np.concatenate([CONFS, WIDE])
    for dtype, size in ((np.float64, 4000), (np.float32, 2000)):
        expected = nulls.ap_nulls(confs, size, 3, backend="numpy", dtype=dtype)
        got = nulls.ap_nulls(confs, size, 3, backend="cuda", dtype=dtype)
        assert got.tobytes() == expected.tobytes(), dtype
    rng = np.random.default_rng(1)
    conf_ix = rng.integers(len(confs), size=200)
    scores = nulls.ap_nulls(confs, 1, 11, dtype=np.float64, backend="numpy")[conf_ix, 0]
    kwargs = dict(null_size=5000, seed=2, budget_bytes=2**16)
    a = nulls.ap_pvalues(scores, conf_ix, confs, backend="numpy", **kwargs)
    b = nulls.ap_pvalues(scores, conf_ix, confs, backend="cuda", **kwargs)
    assert a.tobytes() == b.tobytes()


def _numpy_exceed_hist(null, size, n_seg, rows, ptr, thr, hist):
    """Run the exceed_hist kernel in NumPy on the fake GPU's arrays."""
    null = null.reshape(-1, int(size))
    for s in range(int(n_seg)):
        lo, hi = ptr[s], ptr[s + 1]
        if hi > lo:
            q = np.searchsorted(thr[lo:hi], null[rows[s]], side="right")
            np.add.at(hist, ptr[s] + s + q, 1)


def _numpy_suffix_add(ptr, n_seg, hist, counts):
    """Run the suffix_add kernel in NumPy on the fake GPU's arrays."""
    for s in range(int(n_seg)):
        lo, hi = ptr[s], ptr[s + 1]
        bins = hist[lo + s : hi + s + 1].astype(np.int64)
        counts[lo:hi] += np.cumsum(bins[::-1])[::-1][1:]


def _numpy_group_ge(null, size, n_groups, ptr, conf_ix, conf_cnt, n_group, thr, out):
    """Run the group_ge kernel in NumPy on the fake GPU's arrays."""
    counts = np.zeros(int(n_groups), dtype=np.int64)
    null = null.reshape(-1, int(size))
    pvalues._group_ge_host(null, ptr, conf_ix, conf_cnt, n_group, thr, counts)
    out += counts.astype(np.uint64)


def _numpy_member_sum(null, size, n_entries, conf_ix, conf_cnt, acc):
    """Run the member_sum kernel in NumPy on the fake GPU's arrays."""
    null = null.reshape(-1, int(size))
    for e in range(int(n_entries)):
        acc += conf_cnt[e] * null[conf_ix[e]]


def _numpy_mean_ge(acc, size, n, thr, hits):
    """Run the mean_ge kernel in NumPy on the fake GPU's arrays."""
    hits += np.uint64(np.count_nonzero(acc / n >= thr))


def _count_kernels():
    return {
        "exceed_hist": _numpy_exceed_hist,
        "suffix_add": _numpy_suffix_add,
        "group_ge": _numpy_group_ge,
        "member_sum": _numpy_member_sum,
        "mean_ge": _numpy_mean_ge,
    }


@needs_cupy
def test_cuda_releases_count_batch_before_allocating_next(monkeypatch):
    """Previous histogram and count buffers do not overlap the next batch."""
    from copairs.nulls import cuda

    device, _ = fake_gpu(monkeypatch)
    kernels = _count_kernels()
    previous = []
    allocations = []
    zeros = device.zeros

    def record_alloc(*args, **kwargs):
        allocations.append(tuple(buf() is not None for buf in previous))
        return zeros(*args, **kwargs)

    def kernel(source, name):
        def launch(grid, block, args):
            kernels[name](*args)
            if name == "suffix_add":
                previous[:] = [ref(buf) for buf in (args[0], args[-2], args[-1])]

        return launch

    monkeypatch.setattr(device, "zeros", record_alloc)
    monkeypatch.setattr(cuda._cuda, "kernel", kernel)
    null = device.asarray([[0.25, 0.75]])
    counts = np.zeros(2, dtype=np.int64)
    cuda.count_ge(null, np.array([0.25, 0.5]), np.array([0, 2]), counts, 56)
    assert allocations == [(), (), (False, False, False), (False, False, False)]
    np.testing.assert_array_equal(counts, [2, 1])


@pytest.fixture(params=["fake", pytest.param("gpu", marks=needs_gpu)])
def device(request, monkeypatch):
    """Use the GPU (None), or a fake one that runs the kernels in NumPy (needs CuPy)."""
    if request.param == "gpu":
        return None
    pytest.importorskip("cupy")
    kernels = {**_count_kernels(), "ap_nulls_f64": _numpy_ap_nulls}
    return fake_gpu(monkeypatch, kernels)


@pytest.mark.parametrize("budget", [56, 300, 2**30])
def test_cuda_counts_match_host(device, budget):
    """The GPU counts equal the NumPy counts, NaN samples and ties included.

    A small budget splits the scores into batches, and one configuration's
    scores into pieces, without changing the counts.
    """
    from copairs.nulls import cuda

    rng = np.random.default_rng(3)
    lengths = [0, 1, 37, 200, 3]
    null = rng.integers(0, 50, size=(len(lengths), 3000)) / 50
    null[1, :5] = np.nan
    pad = 4  # the segments start past the first thresholds
    ptr = pad + np.concatenate([[0], np.cumsum(lengths)])
    thr = rng.integers(0, 50, size=ptr[-1]) / 50
    for c in range(len(lengths)):
        thr[ptr[c] : ptr[c + 1]].sort()
    expected = np.zeros(len(thr), dtype=np.int64)
    pvalues._count_ge_host(null, thr, ptr, expected)
    counts = np.zeros(len(thr), dtype=np.int64)
    cuda.count_ge(cuda.cp.asarray(null), thr, ptr, counts, budget)
    np.testing.assert_array_equal(counts, expected)

    gptr, conf_ix, conf_cnt = (
        np.array([0, 2, 5]),
        np.array([0, 2, 1, 3, 4]),
        [3, 1, 2, 0, 5],
    )
    n_group = np.add.reduceat(conf_cnt, gptr[:-1])
    gthr = np.array([0.4, 0.55])
    expected = np.zeros(2, dtype=np.int64)
    pvalues._group_ge_host(null, gptr, conf_ix, conf_cnt, n_group, gthr, expected)
    counts = np.zeros(2, dtype=np.int64)
    groups = (gptr, conf_ix, conf_cnt, n_group, gthr, counts)
    with cuda.group_counts(*groups, null.shape[1]) as count:
        count(cuda.cp.asarray(null))
    np.testing.assert_array_equal(counts, expected)


@pytest.mark.parametrize("budget", [56, 300])
def test_cuda_pvalues_count_within_budget(device, budget):
    """AP p-values on the GPU hold at most budget_bytes of count temporaries.

    Thresholds, counts and histogram bins go to the GPU batch by batch
    instead of all at once; the p-values stay NumPy's.
    """
    rng = np.random.default_rng(4)
    confs = np.array([[2, 10], [3, 40], [5, 60]])
    conf_ix = rng.integers(len(confs), size=400)
    scores = rng.random(400)
    args = (scores, conf_ix, confs, 50, 9)
    expected = nulls.ap_pvalues(*args, backend="numpy", budget_bytes=budget)
    got = nulls.ap_pvalues(*args, backend="cuda", budget_bytes=budget)
    np.testing.assert_array_equal(got, expected)
    if device is None:
        return
    _, launches = device
    counted = [a for name, a in launches if name in ("exceed_hist", "suffix_add")]
    assert counted
    for args in counted:  # the arrays a count kernel sees, but the null chunk
        held = [a.nbytes for a in args if isinstance(a, np.ndarray) and a.ndim == 1]
        assert sum(held) <= max(budget, 56), held


def _map_groups(case, rng):
    """``(ptr, conf_ix, conf_cnt, confs)`` of mAP groups: a few small ones, or many and a large one."""
    n_conf = 20 if case == "few" else 200
    num_pos = rng.integers(1, 6, n_conf)
    confs = np.stack([num_pos, num_pos + rng.integers(5, 60, n_conf)], axis=1)
    sizes = [3, 5, 2, 6] if case == "few" else [1, 2, 3] * 25 + [60] + [1, 2, 3] * 25
    conf_ix = np.concatenate([rng.choice(n_conf, k, replace=False) for k in sizes])
    conf_cnt = rng.integers(1, 4, len(conf_ix))
    return np.concatenate([[0], np.cumsum(sizes)]), conf_ix, conf_cnt, confs


@pytest.mark.parametrize("case", ["few", "many"])
def test_cuda_map_pvalues_count_groups_within_budget(device, case):
    """On the GPU, mAP p-values keep the groups' arrays in the counts' share of the budget.

    The counts get the _GROUP_WORK_ROWS rows of the chunk that map_pvalues
    budgets for them, as on the CPU. Groups that fit go to the GPU once for
    every chunk, with their hit counts kept there; otherwise batches of
    groups go with each chunk, and a group too large alone sums its members
    in pieces. The p-values stay NumPy's.
    """
    rng = np.random.default_rng(5)
    ptr, conf_ix, conf_cnt, confs = _map_groups(case, rng)
    scores = rng.random(len(ptr) - 1) * 0.6
    args = (scores, ptr, conf_ix, conf_cnt, confs, 1000, 6)
    budget = 2**14
    expected = nulls.map_pvalues(*args, backend="numpy", budget_bytes=budget)
    got = nulls.map_pvalues(*args, backend="cuda", budget_bytes=budget)
    np.testing.assert_array_equal(got, expected)
    if device is None:
        return
    _, launches = device
    counted = [
        (name, a)
        for name, a in launches
        if name in ("group_ge", "member_sum", "mean_ge")
    ]
    chunk = max(int(a[1]) for _, a in counted)
    work = pvalues._GROUP_WORK_ROWS * 8 * chunk
    for name, a in counted:  # the arrays a group kernel sees, but the null chunk
        held = [x.nbytes for x in a if isinstance(x, np.ndarray) and x.ndim == 1]
        assert sum(held) <= work, (name, held, work)
    group = [a for name, a in counted if name == "group_ge"]
    n_chunks = len(range(0, 1000, chunk))
    if case == "few":
        assert len(group) == n_chunks > 1
        assert len({id(a[3]) for a in group}) == 1, "groups uploaded per chunk"
        assert len({id(a[-1]) for a in group}) == 1, "hit counts copied per chunk"
    else:
        assert len(group) > n_chunks
        assert any(name == "member_sum" for name, _ in counted)


@needs_gpu
def test_cuda_map_pvalues_match_brute_force():
    """CUDA mAP p-values equal the brute-force count over materialized nulls."""
    ptr, conf_ix, conf_cnt = [0, 2, 5], [0, 3, 1, 4, 8], [2, 1, 1, 3, 1]
    scores = np.array([0.31, 0.62])
    expected = brute_map_pvalues(scores, ptr, conf_ix, conf_cnt, CONFS, 3000, 4)
    got = nulls.map_pvalues(scores, ptr, conf_ix, conf_cnt, CONFS, 3000, 4, "cuda")
    np.testing.assert_array_equal(got, expected)


def _child_backend():
    # Samples on NumPy: Numba's GNU OpenMP layer, which earlier tests may have
    # started, terminates forked children that run parallel kernels.
    return nulls.available_backends(), nulls.ap_nulls(CONFS, 50, 4, backend="numpy")


@needs_gpu
@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(), reason="requires fork"
)
def test_forked_child_finds_no_gpu():
    """A process forked after CUDA was initialised does not list the GPU."""
    expected = nulls.ap_nulls(CONFS, 50, seed=4, backend="cuda")  # initialises CUDA
    with multiprocessing.get_context("fork").Pool(1) as pool:
        backends, null = pool.apply_async(_child_backend).get(timeout=300)
    assert "cuda" not in backends
    np.testing.assert_array_equal(null, expected)


@needs_cupy
def test_cuda_ap_chunks_within_budget_for_float64_host_sims(monkeypatch):
    """Host float64 similarities fit the same negative chunk budget as float32."""
    pytest.importorskip("numba")
    from copairs.fastap import cuda

    _, launches = fake_gpu(monkeypatch)
    rank_keys = cuda.rank_keys
    scratch_bytes = []

    def record_rank_keys(sims, xp):
        keys = rank_keys(sims, xp)
        scratch_bytes.append(sims.nbytes + keys.nbytes)
        return keys

    monkeypatch.setattr(cuda, "rank_keys", record_rank_keys)
    pos = np.array([[0, 1]])
    neg = np.array([[0, 2], [0, 3], [1, 2], [1, 3], [1, 4]])
    neg_sims = np.linspace(0, 1, len(neg), dtype=np.float64)
    budget = 32
    cuda.ap_from_pairs(pos, neg, [0.5], neg_sims, budget_bytes=budget)

    chunks = [args[:2] for name, args in launches if name == "negative_hist"]
    assert [len(pairs) for pairs, _ in chunks] == [2, 2, 1]
    held = [
        pairs.nbytes + nbytes
        for (pairs, _), nbytes in zip(chunks, scratch_bytes[1:], strict=True)
    ]
    assert max(held) <= budget, held
    np.testing.assert_array_equal(
        np.concatenate([keys for _, keys in chunks]), rank_keys(neg_sims)
    )
