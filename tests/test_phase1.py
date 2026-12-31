import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from rareevent.closed_form import (call_price, call_relative_std,
                                   call_relative_std_asymptotic,
                                   call_second_moment, d1_d2)
from rareevent.estimators import plain_mc_call, summarise
from rareevent.models import BlackScholes

M = BlackScholes()


def quad_moment(k, p):
    """E[X^p] by numerical integration over the Gaussian."""
    f = lambda z: (np.exp(-M.r * M.T) * (M.terminal(z) - k)) ** p * norm.pdf(z)
    return quad(f, -d1_d2(M, k)[1], 40, epsabs=0, epsrel=1e-11, limit=200)[0]


@pytest.mark.parametrize("k", [80, 100, 160, 250])
def test_closed_forms_match_quadrature(k):
    assert call_price(M, k) == pytest.approx(quad_moment(k, 1), rel=1e-8)
    assert call_second_moment(M, k) == pytest.approx(quad_moment(k, 2), rel=1e-7)


@pytest.mark.parametrize("k", [100, 140])
def test_mc_agrees_with_black_scholes(k):
    est = summarise(plain_mc_call(M, k, 1_000_000, np.random.default_rng(1)))
    assert abs(est.mean - call_price(M, k)) < 4 * est.std_error


def test_coverage_is_nominal_at_the_money():
    rng = np.random.default_rng(2)
    reps = 1000
    hits = sum(summarise(plain_mc_call(M, 100, 10_000, rng))
               .covers(call_price(M, 100)) for _ in range(reps))
    assert 0.925 < hits / reps < 0.975


def test_relative_error_increases_with_strike():
    rho = call_relative_std(M, np.linspace(80, 300, 50))
    assert np.all(np.diff(rho) > 0)


def test_asymptotic_ratio_tends_to_one():
    ks = np.array([200, 400, 800, 1600])
    gap = np.abs(call_relative_std(M, ks) / call_relative_std_asymptotic(M, ks) - 1)
    assert np.all(np.diff(gap) < 0)


def test_same_seed_same_result():
    a = plain_mc_call(M, 120, 1000, np.random.default_rng(3))
    b = plain_mc_call(M, 120, 1000, np.random.default_rng(3))
    np.testing.assert_array_equal(a, b)
