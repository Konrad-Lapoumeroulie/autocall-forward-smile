import numpy as np
import pytest

from autocall.curve import Curve
from autocall.surface import arbitrage_report
from autocall.svi import calibrate_svi


@pytest.fixture(scope="module")
def svi(quotes):
    return calibrate_svi(quotes)


def test_fit(quotes, svi):
    e = 100 * (svi.iv(quotes.k, quotes.maturity) - quotes.iv)
    assert np.sqrt(np.mean(e**2)) < 0.25


def test_no_arbitrage_even_in_the_wings(quotes, svi):
    r = arbitrage_report(svi, quotes.expiries[-1], k_lim=3.0)
    assert r["min_density_term"] > 0 and r["min_calendar_slope"] > 0


def test_analytic_derivatives(svi):
    k, t, h = np.linspace(-0.8, 0.8, 17), 1.3, 1e-4
    w, wk, wkk, wt = svi.derivs(k, t)
    f = svi.total_var
    assert np.allclose(wk, (f(k + h, t) - f(k - h, t)) / (2 * h), atol=1e-6)
    assert np.allclose(wkk, (f(k + h, t) - 2 * w + f(k - h, t)) / h**2, atol=1e-5)
    assert np.allclose(wt, (f(k, t + h) - f(k, t - h)) / (2 * h), atol=1e-6)


def test_curve():
    c = Curve.flat(0.03, 0.01)
    assert c.fwd(2.5) == pytest.approx(np.exp(0.05)) and c.df(0.5) == pytest.approx(np.exp(-0.015))
    assert c.bumped(0.01, 0.0).fwd(1.0) == pytest.approx(np.exp(0.03))
    bent = Curve(np.array([1.0, 2.0]), np.array([0.01, 0.05]), np.array([-0.03, -0.05]))
    assert bent.fwd(1.5) == pytest.approx(np.exp(0.03)) and bent.fwd(3.0) == pytest.approx(np.exp(0.09))
