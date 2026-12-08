"""Helper functions for testing."""

import os
import sys
import json
import shutil
import subprocess
import importlib.util
from typing import Dict
from pathlib import Path
from itertools import product, combinations

import numpy as np
import pandas as pd

from copairs import nulls
from copairs.matching import ColumnList

SEED = 0
PROJECT_ROOT = Path(__file__).parents[1]


def run_isolated(
    code: str, timeout: float | None = None
) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter on this checkout's sources.

    Keeps a crash in compiled code, or a module loaded by the code, out of
    the test process. Raises subprocess.TimeoutExpired after ``timeout``
    seconds, when given.
    """
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(PROJECT_ROOT / "src"), env.get("PYTHONPATH", "")]
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=timeout,
    )


def copy_copairs(root: Path) -> None:
    """Copy the copairs package under test, without bytecode, to ``root / "copairs"``."""
    shutil.copytree(
        Path(nulls.__file__).parents[1],
        root / "copairs",
        ignore=shutil.ignore_patterns("__pycache__"),
    )


def run_on_copy(root: Path, probe: str, *args: str, cache="numba_cache", **env) -> dict:
    """Run ``probe`` on the copy of copairs in ``root`` and return its JSON output.

    The probe runs in ``root``, so it imports the copy, with ``root`` as
    ``sys.argv[1]`` and ``args`` after it, Numba's cache in ``root / cache``
    and ``env`` added to the environment.
    """
    done = subprocess.run(
        [sys.executable, "-c", probe, str(root), *args],
        cwd=root,
        env={**os.environ, "NUMBA_CACHE_DIR": str(root / cache), **env},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


_WITHOUT_MODULES = """
import sys
import importlib.util
from importlib.abc import MetaPathFinder

BLOCKED = {names!r}


class Block(MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)


_find_spec = importlib.util.find_spec
importlib.util.find_spec = lambda name, *args: (
    None if name.split(".")[0] in BLOCKED else _find_spec(name, *args)
)
sys.meta_path.insert(0, Block())
"""


def without_modules(*names: str) -> str:
    """Code that makes ``names`` unimportable in a child, as if not installed.

    Their imports raise ModuleNotFoundError and ``importlib.util.find_spec``
    returns None for them.
    """
    return _WITHOUT_MODULES.format(names=names)


class DeviceArray(np.ndarray):
    """A NumPy array standing in for a CuPy one: ``get()`` copies it to the host."""

    def get(self, out=None):
        """Copy to a new host array, or into ``out``, as CuPy checks it."""
        host = np.array(self.view(np.ndarray))
        if out is None:
            return host
        assert isinstance(out, np.ndarray) and not isinstance(out, DeviceArray)
        assert out.dtype == self.dtype and out.shape == self.shape
        assert out.flags.c_contiguous or out.flags.f_contiguous
        out[...] = host
        return out


class FakeCuPy:
    """NumPy posing as CuPy: functions return DeviceArray and record its bytes."""

    ndarray = DeviceArray

    def __init__(self):
        self.allocated = []

    def __getattr__(self, name):
        """NumPy's ``name``, wrapped to return DeviceArray when it is a function."""
        func = getattr(np, name)
        if not callable(func) or isinstance(func, type):
            return func

        def wrapped(*args, **kwargs):
            result = func(*args, **kwargs)
            if isinstance(result, np.ndarray):
                result = result.view(DeviceArray)
                self.allocated.append(result.nbytes)
            return result

        return wrapped


def fake_gpu(monkeypatch, kernels=None):
    """Run copairs' CUDA host code on the CPU, with a usable fake GPU.

    CuPy is replaced by :class:`FakeCuPy`, and each kernel launch appends
    ``(name, args)`` to the returned list, then runs ``kernels[name](*args)``
    when given (kernels default to doing nothing). Needs CuPy installed, for
    the modules to import; no GPU.
    """
    from copairs import _cuda
    from copairs.nulls import cuda as nulls_cuda

    modules = [nulls_cuda]
    if importlib.util.find_spec("numba") is not None:
        from copairs.fastap import cuda as fastap_cuda

        modules.append(fastap_cuda)

    cp, launches = FakeCuPy(), []
    kernels = kernels or {}

    def kernel(source, name):
        def launch(grid, block, args, shared_mem=0):
            launches.append((name, args))
            if name in kernels:
                kernels[name](*args)

        return launch

    for name, value in (
        ("cp", cp),
        ("kernel", kernel),
        ("grid", lambda *args, **kwargs: (1,)),
        ("usable", lambda: True),
        ("require", lambda: None),
    ):
        monkeypatch.setattr(_cuda, name, value)
    for module in modules:
        monkeypatch.setattr(module, "cp", cp)
    return cp, launches


def simulate_plates(n_compounds, n_replicates, plate_size):
    """Round robin creation of platemaps."""
    total = n_compounds * n_replicates

    compounds = []
    plates = []
    wells = []
    for i in range(total):
        compound_id = i % n_compounds
        well_id = i % plate_size
        plate_id = i // plate_size
        compounds.append(f"c{compound_id}")
        plates.append(f"p{plate_id}")
        wells.append(f"w{well_id}")

    dframe = pd.DataFrame({"c": compounds, "p": plates, "w": wells})
    return dframe


def simulate_random_plates(
    n_compounds: int,
    n_replicates: int,
    plate_size: int,
    sameby=ColumnList,
    diffby=ColumnList,
):
    """Simulate random platemaps."""
    rng = np.random.default_rng(SEED)
    dframe = simulate_plates(n_compounds, n_replicates, plate_size)
    # Shuffle values
    for col in dframe.columns:
        rng.shuffle(dframe[col].values)
    sort_cols = list(diffby) + list(sameby)
    dframe = dframe.sort_values(sort_cols).reset_index(drop=True)
    return dframe


def simulate_random_dframe(
    length: int,
    vocab_size: Dict[str, int],
    sameby: ColumnList,
    diffby: ColumnList,
    rng: np.random.Generator,
):
    """Simulate random dataframe."""
    dframe = pd.DataFrame(columns=list(vocab_size.keys()), index=range(length))
    for col, size in vocab_size.items():
        dframe[col] = rng.integers(1, size + 1, size=length)
        dframe[col] = col + dframe[col].astype(str)

    sort_cols = list(diffby) + list(sameby)
    dframe = dframe.sort_values(sort_cols)
    dframe = dframe.drop_duplicates().reset_index(drop=True)
    return dframe


def create_dframe(n_options, n_rows):
    """Create a dataframe with predefined number of plates, wells, and compounds."""
    if isinstance(n_options, int):
        n_options = [n_options] * 3
    colc = list(f"c{i}" for i in range(n_options[0]))
    colp = list(f"p{i}" for i in range(n_options[1]))
    colw = list(f"w{i}" for i in range(n_options[2]))
    dframe = pd.DataFrame((product(colc, colp, colw)), columns=list("cpw"))
    dframe = dframe.sample(n_rows, random_state=SEED).reset_index(drop=True)
    return dframe


def exact_ap_null(num_pos, total):
    """Every AP value of a (num_pos, total) rank list, one per placement of positives."""
    ranks = np.array(list(combinations(range(1, total + 1), num_pos)))
    return (np.arange(1, num_pos + 1) / ranks).sum(axis=1) / num_pos


def brute_ap_pvalues(scores, conf_ix, confs, null_size, seed):
    """Count null values >= each score over the materialized nulls."""
    null = nulls.ap_nulls(confs, null_size, seed, dtype=np.float64)
    num = (null[conf_ix] >= nulls.tie_thresholds(scores)[:, None]).sum(axis=1)
    return (num + 1) / (null_size + 1)


def brute_group_nulls(ptr, conf_ix, conf_cnt, confs, null_size, seed):
    """Materialized mAP nulls: each group's mean of its members' AP nulls.

    Group ``g`` has ``conf_cnt[e]`` members with configuration
    ``confs[conf_ix[e]]`` for ``e`` in ``ptr[g]:ptr[g + 1]``; members sharing a
    configuration share null samples.
    """
    null = nulls.ap_nulls(confs, null_size, seed, dtype=np.float64)
    group_null = np.empty((len(ptr) - 1, null_size))
    for g in range(len(ptr) - 1):
        acc = np.zeros(null_size)
        for e in range(ptr[g], ptr[g + 1]):
            acc += conf_cnt[e] * null[conf_ix[e]]
        group_null[g] = acc / np.sum(conf_cnt[ptr[g] : ptr[g + 1]])
    return group_null


def brute_map_pvalues(map_scores, ptr, conf_ix, conf_cnt, confs, null_size, seed):
    """Count group null values >= each mAP over :func:`brute_group_nulls`."""
    group_null = brute_group_nulls(ptr, conf_ix, conf_cnt, confs, null_size, seed)
    num = (group_null >= nulls.tie_thresholds(map_scores)[:, None]).sum(axis=1)
    return (num + 1) / (null_size + 1)


def ap_frame(rows):
    """Build an ``ap_scores`` frame from (group, ap, n_pos_pairs, n_total_pairs) rows."""
    frame = pd.DataFrame(
        rows, columns=["g", "average_precision", "n_pos_pairs", "n_total_pairs"]
    )
    frame["normalized_average_precision"] = 0.0
    return frame


def query_meta(others: int = 0) -> pd.DataFrame:
    """Four replicates of group "query" among 30 one-profile controls.

    ``others`` profiles of group "other" follow the controls.
    """
    groups = ["query"] * 4 + [f"control{i}" for i in range(30)] + ["other"] * others
    return pd.DataFrame({"g": groups})


# Multilabel APs' usual rules: positives share a label, negatives share none.
ML_SPEC = dict(
    pos_sameby=["target"], pos_diffby=[], neg_sameby=[], neg_diffby=["target"]
)


def random_targets(has: np.ndarray) -> list[list[str]]:
    """Targets ``L<j>`` for each true ``has[i, j]`` of row ``i``, plus ``own<i>``.

    The label of its own makes no pairs; it keeps every profile labelled.
    """
    return [
        [f"L{j}" for j in np.flatnonzero(h)] + [f"own{i}"] for i, h in enumerate(has)
    ]


def shared_labels(ap: pd.DataFrame) -> pd.DataFrame:
    """Return the rows of ``ap`` for :func:`random_targets`' shared ``L`` labels."""
    return ap[ap["target"].str.startswith("L")]


def label_meta() -> pd.DataFrame:
    """Compounds with overlapping targets; c1 and c8 share two of them.

    Each compound also has a label of its own, so none is left without one
    when a label moves away; such labels make no pairs.
    """
    targets = [["A"], ["A", "B"], ["B"], ["A", "C"], ["C"], ["B", "C"], ["D"]]
    targets += [["D", "A"], ["A", "B"]]
    return pd.DataFrame({"target": [t + [f"own{i}"] for i, t in enumerate(targets)]})
