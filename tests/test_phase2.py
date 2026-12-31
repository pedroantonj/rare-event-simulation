import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from rareevent.closed_form import (call_price, call_second_moment, d1_d2,
                                   is_call_relative_std,
                                   is_call_second_moment)
from rareevent.drift import large_deviations_drift, variance_optimal_drift
from rareevent.estimators import is_call, plain_mc_call, summarise
from rareevent.models import BlackScholes

M = BlackScholes()


def test_zero_drift_is_plain_mc():
    a = is_call(M, 120, 0.0, 1000, np.random.default_rng(0))
    b = plain_mc_call(M, 120, 1000, np.random.default_rng(0))
    np.testing.assert_allclose(a, b)
    assert is_call_second_moment(M, 120, 0.0) == pytest.approx(
        call_second_moment(M, 120))


@pytest.mark.parametrize("k,theta", [(100, 1.0), (200, 3.6), (200, 6.0)])
def test_second_moment_matches_quadrature(k, theta):
    def f(z):
        x = np.exp(-M.r * M.T) * (M.terminal(z) - k)
        return x**2 * np.exp(-theta * z + theta**2 / 2) * norm.pdf(z)

    value = quad(f, -d1_d2(M, k)[1], 40, epsabs=0, epsrel=1e-11, limit=200)[0]
    assert is_call_second_moment(M, k, theta) == pytest.approx(value, rel=1e-7)


@pytest.mark.parametrize("k", [100, 160, 200, 250])
def test_unbiased_with_ld_drift(k):
    theta = large_deviations_drift(M, k)
    est = summarise(is_call(M, k, theta, 200_000, np.random.default_rng(1)))
    assert abs(est.mean - call_price(M, k)) < 4 * est.std_error


def test_weights_average_one_for_moderate_drift():
    # Var(L) = exp(theta^2) - 1: this check is useless for large theta.
    theta = 1.0
    y = np.random.default_rng(2).standard_normal(1_000_000)
    est = summarise(np.exp(-theta * y - theta**2 / 2))
    assert abs(est.mean - 1) < 4 * est.std_error


@pytest.mark.parametrize("k", [100, 160, 200, 250])
def test_drifts(k):
    s = M.sigma * np.sqrt(M.T)
    ld = large_deviations_drift(M, k)
    st = M.terminal(ld)
    assert s * st / (st - k) == pytest.approx(ld, rel=1e-8)
    opt = variance_optimal_drift(M, k)
    best = is_call_second_moment(M, k, opt)
    for other in (opt - 0.01, opt + 0.01, ld):
        assert best <= is_call_second_moment(M, k, other)


def test_ld_variance_asymptotics():
    """E[(XL)^2] / price^2 -> sqrt(2 pi) a / 4 with a = -d2."""
    ratios = []
    for k in [200, 800, 3200]:
        a = -d1_d2(M, k)[1]
        rho = is_call_relative_std(M, k, large_deviations_drift(M, k))
        ratios.append((1 + rho**2) / (np.sqrt(2 * np.pi) * a / 4))
    gaps = np.abs(np.array(ratios) - 1)
    print(ratios)
    assert np.all(np.diff(gaps) < 0) and gaps[-1] < 0.05
