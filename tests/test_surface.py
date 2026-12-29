import numpy as np
import pytest
from autocall.black import black, implied_vol
from autocall.curve import Curve
from autocall.data import QuoteSet, load_dax
from autocall.surface import Bumped, FixedStrike, Flat, NoSkew, arbitrage_report


def test_listed_strikes_recovered(quotes):
    """The published moneyness only maps to listed strikes (multiples of 50) with base 2728.47."""
    k = np.unique(quotes.strike)
    assert np.max(np.abs(k * 2728.47 / 50 - np.rint(k * 2728.47 / 50))) * 50 < 0.2
    assert np.max(np.abs(k * 2772.70 / 50 - np.rint(k * 2772.70 / 50))) * 50 > 20


def test_implied_vol_round_trip():
    k = np.linspace(-0.6, 0.6, 13)
    for call in (True, False):
        assert np.allclose(implied_vol(black(k, 0.25**2 * 2, call), k, 2.0, call), 0.25, atol=1e-9)


def test_fit_quality(quotes, surface):
    e = 100 * (surface.iv(quotes.k, quotes.maturity) - quotes.iv)
    assert np.sqrt(np.mean(e**2)) < 0.2 and np.abs(e).max() < 1.0


def test_no_static_arbitrage(surface, quotes):
    r = arbitrage_report(surface, quotes.expiries[-1])
    assert r["min_density_term"] > 0 and r["min_calendar_slope"] > 0


def test_prices_are_convex_and_increasing_in_time(surface):
    """Arbitrage check on option prices themselves, without the analytic derivatives."""
    K = np.linspace(0.3, 2.5, 400)
    prev = np.maximum(1 - K, 0)
    for t in np.linspace(0.05, 5.7, 60):
        c = black(np.log(K), surface.total_var(np.log(K), t))
        assert np.all(np.diff(c, 2) > -1e-12) and np.all(np.diff(c) < 0) and np.all(c >= prev - 1e-12)
        prev = c


@pytest.mark.parametrize("kind", ["base", "shift", "tilt", "strike", "noskew"])
def test_analytic_derivatives(surface, kind):
    s = dict(base=surface, shift=Bumped(surface, 0.01), tilt=Bumped(surface, 0, -0.05), noskew=NoSkew(surface),
             strike=FixedStrike(surface, 0.02, 0.01))[kind]
    k, t, h = np.linspace(-0.8, 0.8, 17), 1.3, 1e-4
    w, wk, wkk, wt = s.derivs(k, t)
    f = s.total_var
    assert np.allclose(wk, (f(k + h, t) - f(k - h, t)) / (2 * h), atol=1e-6)
    assert np.allclose(wkk, (f(k + h, t) - 2 * w + f(k - h, t)) / h**2, atol=1e-5)
    assert np.allclose(wt, (f(k, t + h) - f(k, t - h)) / (2 * h), atol=1e-6)


def test_bumped_surfaces_stay_arbitrage_free(surface):
    for b in (Bumped(surface, 0.005), Bumped(surface, -0.005), Bumped(surface, 0, 0.05), Bumped(surface, 0, -0.05)):
        r = arbitrage_report(b, 5.0)
        assert r["min_density_term"] > 0 and r["min_calendar_slope"] > 0


def test_flat_surface_has_flat_local_vol():
    assert np.allclose(Flat(0.2).local_var(np.linspace(-1, 1, 5), 2.0), 0.04)


def test_input_validation():
    with pytest.raises(ValueError):
        QuoteSet("x", np.array([1.0]), np.array([1.0]), np.array([25.0]), Curve.flat(0, 0))
    assert len(load_dax().iv) == 104
