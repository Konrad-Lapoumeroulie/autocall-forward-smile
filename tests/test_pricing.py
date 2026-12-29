"""Closed forms, cross-method agreement and limits."""
import numpy as np
import pytest
from scipy.stats import norm

from autocall import mc
from autocall.black import black, implied_vol
from autocall.curve import Curve
from autocall.greeks import pde_greeks
from autocall.pde import solve, solve_european
from autocall.products import Autocall, athena, cashflows, outcome, phoenix
from autocall.surface import Flat, NoSkew, calibrate

R, Q = 0.02, 0.035
CV = Curve.flat(R, Q)


def one_date_value(s, spot, T, c, cb, ki):
    """Static replication of a one-date note with digitals and a put, from the smile only."""
    F, D = spot * np.exp((R - Q) * T), np.exp(-R * T)

    def digital_above(K):                       # -dC/dK, skew included
        k, h = np.log(K / F), 1e-5
        C = lambda z: F * black(z, s.total_var(z, T))
        return -(C(k + h) - C(k - h)) / (F * np.exp(k) * 2 * np.sinh(h))

    def put(K):
        z = np.log(K / F)
        return F * black(z, s.total_var(z, T), call=False)

    # min(S,1) below ki = 1 - (ki - S)^+ - (1 - ki) 1{S < ki}
    red = 1 - put(ki) - (1 - ki) * (1 - digital_above(ki))
    return D * (red + c * digital_above(cb))


@pytest.mark.parametrize("spot", [0.55, 0.62, 0.8, 1.0])
@pytest.mark.parametrize("T", [0.25, 2.0])
@pytest.mark.parametrize("smile", [True, False])
def test_pde_matches_static_replication(surface, spot, T, smile):
    s = surface if smile else Flat(0.25)
    p = Autocall((T,), (np.inf,), 0.7, (1.0,), 0.6)
    got = solve(p, s, CV, spot, n_x=1601, steps_per_year=max(252, int(252 / T))).price(0.03)
    assert got == pytest.approx(one_date_value(s, spot, T, 0.03, 0.7, 0.6), abs=2.5e-4)


def test_local_vol_pde_reprices_vanillas(surface):
    for T in (0.5, 1.0, 3.0, 5.0):
        k = np.log([0.6, 0.8, 0.9, 1.0, 1.1, 1.3])
        put = solve_european(lambda m: np.maximum(np.exp(k)[:, None] - m, 0), T, surface)
        iv = implied_vol(put, k, T, call=False)
        assert np.max(np.abs(iv - surface.iv(k, T))) < 0.0005     # 0.05 vol point


def test_local_vol_mc_reprices_vanillas(surface):
    paths = mc.simulate_lv(surface, (1.0, 3.0), CV, n_paths=200_000, seed=3)
    for i, T in enumerate((1.0, 3.0)):
        m = paths.m_obs[:, i]
        for K in (0.7, 0.9, 1.0, 1.2):
            y = np.maximum(m - K, 0)
            y = 0.5 * (y[::2] + y[1::2])
            z = (y.mean() - black(np.log(K), surface.total_var(np.log(K), T))) / (y.std() / np.sqrt(len(y)))
            assert abs(z) < 4


@pytest.mark.parametrize("p", [phoenix(), phoenix(ki_style="daily"), athena()], ids=["phoenix", "daily", "athena"])
@pytest.mark.parametrize("model", ["flat", "term", "local"])
def test_pde_and_mc_agree(surface, p, model):
    s = dict(flat=Flat(0.25), term=NoSkew(surface), local=surface)[model]
    a = solve(p, s, CV)
    b = mc.value(p, mc.simulate_lv(s, p.obs_times, CV, 100_000, seed=5), CV)
    assert abs(a.price(0.1) - b.price(0.1)) < 4 * b.stderr(0.1)


def test_pde_grid_convergence(surface):
    a = solve(phoenix(), surface, CV).price(0.1)
    b = solve(phoenix(), surface, CV, n_x=2401, steps_per_year=504).price(0.1)
    assert abs(a - b) < 1e-4                                      # 0.01 point of notional


def test_two_date_flat_vol_against_quadrature():
    """Independent method: numerical integration over the first date, closed form after."""
    vol, c, p = 0.25, 0.08, Autocall((1.0, 2.0), (1.0, np.inf), 0.7, (1.0, 1.0), 0.6)
    z = np.linspace(-9, 9, 200_001)
    s1 = np.exp((R - Q - vol**2 / 2) + vol * z)
    d2 = lambda K: (np.log(s1 / K) + (R - Q - vol**2 / 2)) / vol
    F = s1 * np.exp(R - Q)
    low = F * norm.cdf(-d2(0.6) - vol)                            # E[S2; S2 < 0.6 | S1]
    cont = np.exp(-R) * (norm.cdf(d2(0.6)) + low + c * norm.cdf(d2(0.7)))
    v1 = np.where(s1 >= 1.0, 1 + c, cont + c * (s1 >= 0.7))
    want = np.exp(-R) * np.trapezoid(v1 * norm.pdf(z), z)
    assert solve(p, Flat(vol), CV).price(c) == pytest.approx(want, abs=1e-4)


def test_heston_formula_against_quantlib(hest):
    ql = pytest.importorskip("QuantLib")
    today = ql.Date(1, 3, 2010)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    ts = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, dc))
    pr = ql.HestonProcess(ts, ts, ql.QuoteHandle(ql.SimpleQuote(1.0)), *map(float, (
        hest.v0, hest.kappa, hest.theta, hest.sigma, hest.rho)))
    eng = ql.AnalyticHestonEngine(ql.HestonModel(pr), 192)
    for days in (182, 1825):
        for K in (0.6, 1.0, 1.4):
            o = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, K), ql.EuropeanExercise(today + days))
            o.setPricingEngine(eng)
            assert hest.call(np.log(K), days / 365)[0] == pytest.approx(o.NPV(), abs=1e-6)


def test_lsv_without_vol_of_vol_is_local_vol(surface, hest):
    p = phoenix(maturity=2.0)
    m = mc.calibrate_lsv(surface, hest.scaled(0.01), 2.0, n_particles=100_000)
    v = mc.value(p, m.simulate(p.obs_times, CV, 100_000), CV)
    assert abs(v.price(0.1) - solve(p, surface, CV).price(0.1)) < 4 * v.stderr(0.1)


def test_lsv_reprices_vanillas(surface, hest):
    m = mc.calibrate_lsv(surface, hest, 2.0, n_particles=200_000)
    x = m.simulate((1.0, 2.0), CV, 200_000, seed=77)
    for i, T in enumerate((1.0, 2.0)):
        assert abs(x.m_obs[:, i].mean() - 1) < 0.004
        for K in (0.7, 0.85, 1.0, 1.2):
            pay = np.maximum(K - x.m_obs[:, i], 0) if K < 1 else np.maximum(x.m_obs[:, i] - K, 0)
            iv = float(implied_vol(pay.mean(), np.log(K), T, call=K >= 1))
            assert abs(iv - float(surface.iv(np.log(K), T))) < 0.004


def test_monte_carlo_is_reproducible(surface):
    a, b = (mc.simulate_lv(surface, (0.5,), CV, n_paths=5000, seed=9).m_obs for _ in range(2))
    assert np.array_equal(a, b)


# ------------------------------------------------------------------ payoff, by hand
def test_cashflows_by_hand():
    p = phoenix(maturity=1.0, freq=4, first_call=0.5)             # calls at 0.5, 0.75
    s = np.array([[1.20, 1.01, 0.10, 0.10],                       # no call at 0.25, called at 0.5
                  [0.65, 0.75, 0.69, 0.60],                       # one coupon, barrier not breached
                  [0.65, 0.65, 0.65, 0.59],                       # knocked in
                  [0.90, 0.90, 0.90, 1.10]])
    b, c = cashflows(p, s, np.zeros(4, bool), np.ones(4))
    assert np.allclose(b, [1, 1, 0.59, 1]) and np.allclose(c, [0.5, 0.25, 0, 1.0])
    o = outcome(p, s, np.zeros(4, bool))
    assert o == dict(life=0.875, p_call=0.25, p_loss=0.25)
    mem = phoenix(maturity=1.0, freq=4, first_call=0.5, memory=True)
    assert np.allclose(cashflows(mem, s, np.zeros(4, bool), np.ones(4))[1], [0.5, 0.5, 0, 1.0])


def test_daily_knock_in_and_snowball_by_hand():
    s = np.array([[0.9, 0.8]])
    p = athena(maturity=2.0, ki_style="daily")
    assert np.allclose(cashflows(p, s, np.array([True]), np.ones(2))[0], 0.8)
    assert np.allclose(cashflows(p, s, np.array([False]), np.ones(2))[0], 1.0)
    assert np.allclose(cashflows(p, np.array([[0.9, 1.0]]), np.array([True]), np.ones(2))[1], 2.0)


def test_memory_needs_monte_carlo(surface):
    with pytest.raises(NotImplementedError):
        solve(phoenix(memory=True), surface, CV)


def test_delta_of_local_model_matches_mc_bump(surface):
    """Moving-surface delta: PDE re-solve against common-random-number Monte Carlo."""
    p = phoenix(maturity=2.0)
    g = pde_greeks(p, surface, 0.1, CV)
    x = mc.simulate_lv(surface, p.obs_times, CV, 400_000, seed=4)
    up, dn = mc.value(p, x, CV, 1.01), mc.value(p, x, CV, 0.99)
    y = 50 * (up._b - dn._b + 0.1 * (up._c - dn._c))
    y = 0.5 * (y[::2] + y[1::2])
    assert abs(y.mean() - g["delta_moving"]) < 4 * y.std() / np.sqrt(len(y))


def test_dividend_bump_matches_full_recalibration(quotes, surface):
    """FixedStrike must equal refitting the surface to the same quotes with another dividend."""
    p, dq = phoenix(), 0.0025
    v = [solve(p, calibrate(quotes.with_curve(CV.bumped(0.0, e))), CV.bumped(0.0, e)).price(0.1) for e in (dq, -dq)]
    refit = 100 * (v[0] - v[1]) * 0.001 / (2 * dq)
    assert pde_greeks(p, surface, 0.1, CV)["div"] == pytest.approx(refit, abs=0.01)


def test_deltas_coincide_without_skew(surface):
    g = pde_greeks(phoenix(maturity=2.0), NoSkew(surface), 0.1, CV)
    assert g["delta_strike"] == pytest.approx(g["delta_moving"], abs=1e-9)
    assert g["delta_local"] == pytest.approx(g["delta_moving"], abs=2e-3)


def test_lognormal_backbone_reprices_vanillas(surface, hest):
    """Same particle method, another variance process."""
    from autocall.heston import LogVol
    m = mc.calibrate_lsv(surface, LogVol(hest.v0, 1.0, hest.theta, 1.5, -0.7), 1.0, n_particles=100_000)
    x = m.simulate((1.0,), CV, 200_000, seed=78).m_obs[:, 0]
    assert abs(x.mean() - 1) < 0.004
    for K in (0.8, 1.0, 1.2):
        pay = np.maximum(K - x, 0) if K < 1 else np.maximum(x - K, 0)
        assert abs(float(implied_vol(pay.mean(), np.log(K), 1.0, call=K >= 1)) - float(surface.iv(np.log(K), 1.0))) < 0.004
