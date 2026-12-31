import numpy as np
import pytest

from rareevent import strangle
from rareevent.asian import (apply_control, asian_and_control,
                             control_coefficient)
from rareevent.barrier import (down_and_in_adaptive_samples,
                               down_and_in_drift, down_and_in_samples)
from rareevent.closed_form import (call_price, down_and_in_call_price,
                                   geometric_asian_call_price, put_price)
from rareevent.drift import large_deviations_drift
from rareevent.estimators import summarise
from rareevent.models import BlackScholes

M = BlackScholes()


def agrees(x, value, sigmas=4):
    est = summarise(x)
    return abs(est.mean - value) < sigmas * est.std_error


@pytest.mark.parametrize("k", [100, 120])
def test_geometric_closed_form(k):
    _, c = asian_and_control(M, k, np.zeros(20), 400_000,
                             np.random.default_rng(1))
    assert agrees(c, geometric_asian_call_price(M, k, 20))


def test_control_variate_is_consistent_and_helps():
    zero = np.zeros(20)
    x, c = asian_and_control(M, 100, zero, 200_000, np.random.default_rng(2))
    beta = control_coefficient(
        *asian_and_control(M, 100, zero, 10_000, np.random.default_rng(3)))
    y = apply_control(M, 100, 20, x, c, beta)
    ex, ey = summarise(x), summarise(y)
    assert abs(ex.mean - ey.mean) < 4 * np.hypot(ex.std_error, ey.std_error)
    assert y.var() < 0.05 * x.var()
    assert np.all(x >= c - 1e-12)   # arithmetic mean >= geometric mean


@pytest.mark.parametrize("m", [1, 10, 50])
def test_bridge_is_unbiased_for_continuous_monitoring(m):
    x = down_and_in_samples(M, 100, 80, np.zeros(m), 400_000,
                            np.random.default_rng(4))
    assert agrees(x, down_and_in_call_price(M, 100, 80))


def test_discrete_monitoring_knocks_in_less():
    x = down_and_in_samples(M, 100, 80, np.zeros(12), 400_000,
                            np.random.default_rng(5), bridge=False)
    est = summarise(x)
    assert est.ci_high < down_and_in_call_price(M, 100, 80)


@pytest.mark.parametrize("k", [110, 140])
def test_two_slope_drift(k):
    theta, tau = down_and_in_drift(M, k, 80, 50)
    assert 0 < tau < M.T and theta[0] < 0 < theta[-1]
    x = down_and_in_samples(M, k, 80, theta, 200_000, np.random.default_rng(6))
    assert agrees(x, down_and_in_call_price(M, k, 80))


def test_mixture_is_unbiased_and_matches_quadrature():
    price = call_price(M, 180) + put_price(M, 55)
    shifts = [large_deviations_drift(M, 180), strangle.put_drift(M, 55)]
    assert shifts[1] < 0 < shifts[0]
    x = strangle.samples(M, 55, 180, shifts, 400_000, np.random.default_rng(7))
    assert agrees(x, price)
    rho = strangle.relative_std(M, 55, 180, shifts, price)
    assert x.std() / price == pytest.approx(rho, rel=0.02)
    plain = strangle.relative_std(M, 55, 180, [0.0], price)
    one = strangle.relative_std(M, 55, 180, shifts[:1], price)
    assert rho < plain < one or rho < one


@pytest.mark.parametrize("k,m", [(100, 10), (110, 50), (140, 50)])
def test_adaptive_drift_is_unbiased(k, m):
    x = down_and_in_adaptive_samples(M, k, 80, m, 200_000,
                                     np.random.default_rng(8))
    assert agrees(x, down_and_in_call_price(M, k, 80))
