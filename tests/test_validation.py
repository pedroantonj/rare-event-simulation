import numpy as np
import pytest
from scipy.stats import genpareto, norm

from rareevent import diagnostics as dg
from rareevent.closed_form import geometric_asian_call_price
from rareevent.models import BlackScholes
from rareevent.probe import probe_problem, probe_z, support_test
from rareevent.problems import METHODS, build
from rareevent.seeds import label, stream

M = BlackScholes()
STRIKE = {"european": 130, "asian": 115, "barrier": 110, "strangle": 140,
          "two-asset": 130}


@pytest.mark.parametrize("product,method", [
    (p, m) for p, ms in METHODS.items() if p != "two-asset" for m in ms])
def test_every_estimator_is_unbiased(product, method):
    kwargs = dict(strike=STRIKE[product], k_put=70)
    p = build(product, method, **kwargs)
    p.fit_control(stream("test-pilot", p.key))
    raw, c, log_w = p.draw(300_000, stream("test", p.key))
    x = p.final(raw, c)
    exact = p.exact
    if not np.isfinite(exact):          # Asian: compare with independent IS
        ref = build(product, "is", **kwargs)
        r = ref.draw(300_000, stream("test-ref", p.key))[0]
        exact, extra = r.mean(), r.std() / np.sqrt(r.size)
    else:
        extra = 0.0
    assert abs(x.mean() - exact) < 4 * np.hypot(x.std() / np.sqrt(x.size), extra)
    assert log_w.shape == raw.shape


def test_mean_weight_is_one_for_small_shift():
    p = build("european", "is", strike=100, shifts=np.array([0.7]))
    w = np.exp(p.draw(500_000, stream("test", "w"))[2])
    assert abs(w.mean() - 1) < 4 * w.std() / np.sqrt(w.size)


def test_seed_streams_are_reproducible_and_distinct():
    a = stream("s", "c", 1).standard_normal(5)
    np.testing.assert_array_equal(a, stream("s", "c", 1).standard_normal(5))
    assert not np.allclose(a, stream("s", "c", 2).standard_normal(5))
    assert not np.allclose(a, stream("s", "d", 1).standard_normal(5))
    assert label("s", "c", 1) != label("s", "c", 2)


def test_ess_limits_and_lognormal_theory():
    assert dg.ess(np.ones(10)) == pytest.approx(10)
    assert dg.ess(np.r_[1.0, np.zeros(9)]) == pytest.approx(1)
    assert dg.ess(np.full(10, 1e-200)) == pytest.approx(10)
    y = np.random.default_rng(1).standard_normal(1_000_000)
    assert dg.ess_from_log(-y - 0.5) / y.size == pytest.approx(np.exp(-1), rel=0.02)


def test_hill_and_pareto_recover_a_power_law():
    x = np.random.default_rng(2).pareto(2.0, 400_000) + 1
    alpha, se = dg.hill(x, 0.1)
    assert alpha == pytest.approx(2.0, abs=4 * se)
    y = genpareto.rvs(0.5, size=400_000, random_state=3)
    assert dg.pareto_k(y) == pytest.approx(0.5, abs=0.1)


@pytest.mark.parametrize("theta", [1.0, 3.6])
def test_hill_on_lognormal_weights_only_reads_the_shift(theta):
    y = np.random.default_rng(4).standard_normal(1_000_000)
    z = norm.ppf(0.9)
    expected = 1 / (theta * (norm.pdf(z) / 0.1 - z))
    assert dg.hill(np.exp(-theta * y), 0.1)[0] == pytest.approx(expected, rel=0.02)


def test_probe_detects_missing_put_side_and_passes_healthy_call():
    for product, method, flagged in [("strangle", "one-drift", True),
                                     ("european", "is", False)]:
        p = build(product, method, strike=180)
        x = p.draw(100_000, stream("test", "probe-base" + p.key))[0]
        q = probe_problem(product, strike=180)
        r = q.draw(100_000, stream("test", "probe" + p.key))[0]
        z = probe_z(x.mean(), x.std() / np.sqrt(x.size), r)
        assert (abs(z) > 3) is flagged


def test_classification():
    assert [dg.classify(h) for h in (99, 100, 999, 1000)] == [
        "unreliable", "exploratory", "exploratory", "standard"]


def test_geometric_control_mean():
    p = build("asian", "cv", strike=100, steps=10)
    assert p.control_mean == geometric_asian_call_price(M, 100, 10)


@pytest.mark.parametrize("product", ["european", "asian", "barrier",
                                     "strangle", "two-asset"])
def test_payoff_of_normals_matches_the_sampler(product):
    method = "one-drift" if product == "two-asset" else "plain"
    p = build(product, method, strike=110)
    raw = p.draw(1000, np.random.default_rng(5))
    if product != "two-asset":
        z = np.random.default_rng(5).standard_normal((1000, p.dim))
        np.testing.assert_allclose(p.values(z), raw[0], rtol=1e-10, atol=1e-12)
    assert p.values(np.zeros((3, p.dim))).shape == (3,)


@pytest.mark.parametrize("product,method,flagged", [
    ("strangle", "one-drift", True), ("european", "is", False)])
def test_support_test(product, method, flagged):
    p = build(product, method, strike=180)
    x = p.draw(1000, stream("test", "support-base" + p.key))[0]
    theta = p.drift[None]
    shifts = np.array([p.drift, -p.drift, 0 * p.drift])
    _, _, flag = support_test(p, theta, 1000, x.mean(),
                              x.std() / np.sqrt(x.size), 1000,
                              stream("test", "support" + p.key), shifts)
    assert flag is flagged
