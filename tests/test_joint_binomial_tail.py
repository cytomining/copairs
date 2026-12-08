"""Regression tests for the joint null’s small-mean binomial sampler."""

import numpy as np
import pytest
from scipy.stats import binom

from copairs.nulls import joint
from copairs.nulls.philox import uniform53, philox4x32


@pytest.mark.parametrize(
    "n, p",
    [(19, 0.5), (100_000, 5e-5), (10_000_007, 1 - (1 - 1e-7)), (10**9, 1e-12)],
)
def test_binomial_inversion_upper_tail(n, p, monkeypatch):
    """Philox uniforms near one use the true upper tail of the binomial."""
    uniforms = 1.0 - 2.0 ** -np.arange(12, 54, dtype=np.float64)
    assert uniforms[-1] == uniform53(joint.M32, joint.M32)

    def uniform_pair(c0, *args):
        return uniforms[c0].copy(), uniforms[c0].copy()

    monkeypatch.setattr(joint, "uniform_pair", uniform_pair)
    _, scalar, _ = joint._make_sampler(
        lambda c0, *args: (c0,) * 4, lambda a, b: uniforms[a]
    )
    zero = np.uint64(0)
    counter = np.arange(len(uniforms), dtype=np.uint64)
    zeros = np.zeros_like(counter)
    # Check the scalar path before running vectorized inversion, so a regression
    # fails without waiting for the vector to traverse millions of terms.
    draws = [scalar(n, p, c, zero, zero, 0, zero, zero) for c in counter]
    k, block = np.asarray(draws).T
    assert (binom.sf(k, n, p) <= 1 - uniforms).all()
    assert (1 - uniforms < binom.sf(k - 1, n, p)).all()
    assert (block == 1).all()
    array_k, array_block = joint._binomial_np(
        np.full(len(uniforms), n),
        np.full(len(uniforms), p),
        counter,
        zeros,
        zeros,
        0,
        zero,
        zero,
    )
    np.testing.assert_array_equal(array_k, k)
    np.testing.assert_array_equal(array_block, block)


def test_binomial_inversion_ldexp_exponents_are_int32(monkeypatch):
    """Keep the half-probability shortcut compatible with 32-bit C long."""
    ldexp = np.ldexp

    def ldexp_int32(x, exponent):
        assert exponent.dtype == np.int32
        return ldexp(x, exponent)

    def uniform_pair(*_):
        return np.array([2.0**-5]), np.array([0.0])

    monkeypatch.setattr(joint.np, "ldexp", ldexp_int32)
    monkeypatch.setattr(joint, "uniform_pair", uniform_pair)

    zeros = np.zeros(1, dtype=np.uint64)
    zero = np.uint64(0)
    draws, blocks = joint._binomial_np([5], [0.5], zeros, zeros, zeros, 0, zero, zero)
    np.testing.assert_array_equal(draws, [0])
    np.testing.assert_array_equal(blocks, [1])


def test_numba_binomial_inversion_upper_tail():
    """The compiled binomial sampler uses the same quantile at Philox's endpoint."""
    numba = pytest.importorskip("numba")

    @numba.njit
    def largest_uniform(a, b):
        return 1.0 - 2.0**-53

    _, sampler, _ = joint._make_sampler(
        numba.njit(philox4x32), largest_uniform, jit=numba.njit
    )
    zero = np.uint64(0)
    n, p = 100_000, 5e-5
    k, block = sampler(n, p, zero, zero, zero, 0, zero, zero)
    assert binom.sf(k, n, p) <= 2.0**-53 < binom.sf(k - 1, n, p)
    assert block == 1
