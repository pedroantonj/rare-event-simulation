import numpy as np
import pytest
from scipy.optimize import minimize

from rareevent.drift import large_deviations_drift
from rareevent.estimators import is_asian, summarise
from rareevent.models import BlackScholes
from rareevent.variational import (asian_ld_drift, best_constant_drift,
                                   geometric_asian_ld_drift, log_payoff,
                                   verification_gap)

M = BlackScholes()


def maximise(log_f, start):
    """Generic optimiser, independent of the shooting method."""
    def loss(z):
        value = log_f(z) - z @ z / 2
        return -value if np.isfinite(value) else 1e10

    return minimize(loss, start, method="BFGS", options={"gtol": 1e-8}).x


def test_european_drift_is_constant():
    m, k = 10, 160
    start = np.full(m, 4.0 / np.sqrt(m))
    start += np.random.default_rng(0).normal(0, 0.1, m)

    def log_f(z):
        excess = M.paths(z)[-1] - k
        return np.log(excess) if excess > 0 else -np.inf

    theta = maximise(log_f, start)
    np.testing.assert_allclose(
        theta, large_deviations_drift(M, k) / np.sqrt(m), atol=1e-5)


@pytest.mark.parametrize("k", [100, 140])
def test_shooting_matches_generic_optimiser(k):
    theta, _ = asian_ld_drift(M, k, 20)
    other = maximise(lambda z: float(log_payoff(M, k, z)), theta + 0.05)
    np.testing.assert_allclose(other, theta, atol=1e-5)
    assert np.all(np.diff(theta) < 0)


def test_geometric_drift_matches_generic_optimiser():
    k, m = 130, 20
    theta = geometric_asian_ld_drift(M, k, m)

    def log_f(z):
        excess = np.exp(np.log(M.paths(z)).mean()) - k
        return np.log(excess) if excess > 0 else -np.inf

    np.testing.assert_allclose(maximise(log_f, theta + 0.05), theta, atol=1e-5)


def test_drift_converges_as_mesh_is_refined():
    def on_common_times(m):
        theta, _ = asian_ld_drift(M, 140, m)
        t = (np.arange(m) + 0.5) / m
        return np.interp(np.linspace(0.05, 0.95, 19), t, theta * np.sqrt(m))

    values = [on_common_times(m) for m in (25, 50, 100, 200, 400)]
    gaps = [np.abs(a - b).max() for a, b in zip(values, values[1:])]
    assert np.all(np.diff(gaps) < 0)


@pytest.mark.parametrize("k", [100, 160])
def test_verification_condition(k):
    theta, _ = asian_ld_drift(M, k, 50)
    gap, _ = verification_gap(M, k, theta)
    assert abs(gap) < 1e-6


def test_verification_detects_a_wrong_drift():
    theta, _ = asian_ld_drift(M, 140, 50)
    gap, _ = verification_gap(M, 140, 0.5 * theta)
    assert gap > 1e-2


@pytest.mark.parametrize("k", [100, 120])
def test_importance_sampling_agrees_with_plain_mc(k):
    plain = summarise(is_asian(M, k, np.zeros(20), 400_000,
                               np.random.default_rng(1)))
    for drift in (asian_ld_drift(M, k, 20)[0], best_constant_drift(M, k, 20)):
        est = summarise(is_asian(M, k, drift, 100_000,
                                 np.random.default_rng(2)))
        assert abs(est.mean - plain.mean) < 4 * np.hypot(est.std_error,
                                                         plain.std_error)
