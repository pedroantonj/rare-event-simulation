from dataclasses import replace

import numpy as np
import pytest

from rareevent import closed_form, heston
from rareevent.estimators import summarise
from rareevent.models import BlackScholes

H = heston.Heston()


def test_fourier_price_reduces_to_black_scholes():
    h = replace(H, xi=1e-3, rho=0.0)
    for k in (100, 140):
        assert heston.call_price(h, k) == pytest.approx(
            closed_form.call_price(BlackScholes(), k), rel=1e-4)


def test_euler_approaches_fourier_price():
    z = np.zeros(400)
    x = heston.samples(H, 100, 200_000, np.random.default_rng(1), z,
                       conditional=True)
    est = summarise(x)
    assert abs(est.mean - heston.call_price(H, 100)) < 4 * est.std_error + 0.03


def test_all_estimators_agree():
    k, m = 130, 20
    s1, s2, _ = heston.drift_full(H, k, m)
    c1, _ = heston.drift_conditional(H, k, m)
    zero = np.zeros(m)
    runs = [dict(shift1=zero), dict(shift1=s1, shift2=s2),
            dict(shift1=zero, conditional=True),
            dict(shift1=c1, conditional=True)]
    ests = [summarise(heston.samples(H, k, 400_000,
                                     np.random.default_rng(i), **kw))
            for i, kw in enumerate(runs)]
    for e in ests[1:]:
        assert abs(e.mean - ests[0].mean) < 4 * np.hypot(e.std_error,
                                                         ests[0].std_error)
