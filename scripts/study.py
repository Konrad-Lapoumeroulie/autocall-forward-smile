"""All experiments on the S&P 500 sample. Writes results/results.json (aggregates only).

A. One date, 38 models aimed at the same options: how far apart are the notes, and which
   forward-start quotes explain the distance?
   Then eight models of another family (lognormal variance), priced with the same rule.
B. Does the rule fitted in A hold on other dates, on models it has never seen?
C. Every week: model gap against the bid-ask uncertainty of the options.
D. Forecast test: which model's 3-month-ahead smile looks like the smile that came?
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

for _v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                     # one model per process, one thread each
import numpy as np  # noqa: E402

from autocall import heston, mc  # noqa: E402
from autocall.black import implied_vol  # noqa: E402
from autocall.pde import solve  # noqa: E402
from autocall.products import athena, outcome, phoenix  # noqa: E402
from autocall.spx import ChainError, list_dates, load_spx  # noqa: E402
from autocall.surface import arbitrage_report, calibrate  # noqa: E402
from autocall.svi import calibrate_svi  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data/private/us_options_sample_2022H2.zip"
T_NOTE, SPY = 4.0, 128                                 # note maturity, time steps per year
NOTES = dict(phoenix=phoenix(maturity=T_NOTE), athena=athena(maturity=T_NOTE))
OBS = NOTES["phoenix"].obs_times
TENOR = 1.0
KAPPAS, SIGMAS, RHOS = (0.2, 0.6, 2.0), (0.3, 0.6, 1.0), (0.0, -0.4, -0.7, -0.95)
_cache = {}


def market(day):
    if day not in _cache:
        _cache.clear()
        q = load_spx(ZIP, day)
        _cache[day] = q, calibrate_svi(q), heston.calibrate(q)
    return _cache[day]


def quote(y, k, t):
    """Black vol of an option on the ratio y, out of the money."""
    pay = np.maximum(k - y, 0) if k < 1 else np.maximum(y - k, 0)
    return 100 * float(implied_vol(pay.mean(), np.log(k), t, call=k >= 1))


def forward_quotes(paths, start, tenor=TENOR):
    a, b = (paths.m_obs[:, int(np.argmin(abs(paths.obs_times - t)))] for t in (start, start + tenor))
    v = {k: quote(b / a, k, tenor) for k in (.8, .9, 1.0, 1.1, 1.2)}
    return dict(atm=v[1.0], skew=v[.9] - v[1.1], conv=(v[.9] + v[1.1]) / 2 - v[1.0])


def smile(s, t):
    v = [100 * float(s.iv(np.log(k), t)) for k in (.9, 1.0, 1.1)]
    return dict(atm=v[1], skew=v[0] - v[2])


def heston_for(day, spec):
    """spec: 'lv', 'fit', or (kappa, sigma, rho) with the fitted v0 and theta kept,
    or ('log', kappa, sigma, rho) for lognormal variance with the same v0 and theta."""
    h = market(day)[2]
    if spec == "lv":
        return h.scaled(0.01)                          # no vol-of-vol: the local-vol model
    if spec[0] == "log":
        return heston.LogVol(h.v0, spec[1], h.theta, spec[2], spec[3])
    return h if spec == "fit" else replace(h, kappa=spec[0], sigma=spec[1], rho=spec[2])


def job_model(a):
    """Fit the leverage function, then price both notes and the forward-start options."""
    day, spec, coupons, n_part, n_paths = a
    q, s, _ = market(day)
    m = mc.calibrate_lsv(s, heston_for(day, spec), T_NOTE, n_particles=n_part, seed=3, steps_per_year=SPY)
    x = m.simulate(OBS, q.curve, n_paths, seed=5)
    out = dict(day=day, spec=spec if isinstance(spec, str) else list(spec))
    for n, note in NOTES.items():
        p = x.subset(note.obs_times)
        r = mc.value(note, p, q.curve)
        o = outcome(note, p.m_obs * q.curve.fwd(np.array(note.obs_times)), p.s_min < note.ki_barrier)
        out[n] = dict(price=100 * r.price(coupons[n]), se=100 * r.stderr(coupons[n]), **o)
    out["fwd"] = {str(t): forward_quotes(x, t) for t in (1.0, 2.0, 3.0)}
    out["vanilla_error"] = max(abs(quote(x.m_obs[:, int(4 * t) - 1], k, t) - 100 * float(s.iv(np.log(k), t)))
                               for t in (1.0, 2.0, 4.0) for k in (.6, .8, 1.0, 1.2))
    return out


def job_surface(day):
    """Fit quality, coupons and the bid-ask band of the local-vol price."""
    try:
        q, s, h = market(day)
        e = 100 * (s.iv(q.k, q.maturity) - q.iv)
        far = q.maturity > 0.4
        out = dict(day=day, n_quotes=len(q.iv), last_expiry=float(q.expiries[-1]),
                   rmse=float(np.sqrt((e**2).mean())), rmse_long=float(np.sqrt((e[far]**2).mean())),
                   half_spread_long=100 * float(np.median(q.half_width[q.maturity > 2])),
                   arbitrage=arbitrage_report(s, q.expiries[-1]), smile_1y=smile(s, 1.0),
                   fwd_4y=float(q.curve.fwd(4.0)), rate_1y=float(-np.log(q.curve.df(1.0))),
                   rate_4y=float(-np.log(q.curve.df(4.0)) / 4), heston={k: float(v) for k, v in h.__dict__.items()})
        lo, hi = (calibrate_svi(q, iv=q.iv + e * q.half_width) for e in (-1, 1))
        # worst case for the skew: puts at one side of the spread, calls at the other
        steep, flat = (calibrate_svi(q, iv=q.iv - e * np.sign(q.k) * q.half_width) for e in (1, -1))
        alt = calibrate(q)
        for n, note in NOTES.items():
            c = solve(note, s, q.curve).fair_coupon()
            out[n] = dict(coupon=c, band=[100 * solve(note, x, q.curve).price(c) for x in (lo, hi)],
                          tilt=[100 * solve(note, x, q.curve).price(c) for x in (steep, flat)],
                          other_surface=100 * solve(note, alt, q.curve).price(c))
        return out
    except ChainError as err:
        return dict(day=day, skipped=str(err))


def job_forecast(a):
    """Smile that each model expects in 13 weeks, against the smile seen that day."""
    d0, d1, n = a
    q, s, _ = market(d0)
    h = 0.25
    out = dict(start=d0, end=d1, today={str(t): smile(s, t) for t in (.25, .5, 1.0)}, model={})
    for spec in ("lv", "fit"):
        m = mc.calibrate_lsv(s, heston_for(d0, spec), h + 1.0, n_particles=n, seed=3, steps_per_year=SPY)
        x = m.simulate((h, h + .25, h + .5, h + 1.0), q.curve, n, seed=5)
        out["model"][spec] = {str(t): forward_quotes(x, h, t) for t in (.25, .5, 1.0)}
    s1 = market(d1)[1]
    out["seen"] = {str(t): smile(s1, t) for t in (.25, .5, 1.0)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    quick = ap.parse_args().quick
    n_part, n_paths = (20_000, 40_000) if quick else (100_000, 200_000)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)
    days = list_dates(ZIP)
    weeks = {}
    for d in days:
        weeks.setdefault(date.fromisoformat(d).isocalendar()[:2], []).append(d)
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        # first usable day of each week, plus the last day of the sample
        first = list(ex.map(job_surface, [w[0] for w in weeks.values()] + [days[-1]]))
        redo = [w[1] for w, x in zip(weeks.values(), first) if "skipped" in x and len(w) > 1]
        surf = sorted(first + list(ex.map(job_surface, redo)), key=lambda x: x["day"])
        ok = {x["day"]: x for x in surf if "skipped" not in x}
        weekly = sorted(ok)
        log(f"{len(ok)} surfaces fitted, {len(surf) - len(ok)} days skipped")
        head = max(ok)                                  # rule: the most recent day
        cp = lambda d: {n: ok[d][n]["coupon"] for n in NOTES}
        grid = [(k, v, r) for k in KAPPAS for v in SIGMAS for r in RHOS]
        A = list(ex.map(job_model, [(head, x, cp(head), n_part, n_paths) for x in ["lv", "fit"] + grid]))
        log(f"A. {len(A)} models on {head}")
        logs = [("log", k, v, r) for k in (0.5, 2.0) for v in (1.0, 2.0) for r in (-0.5, -0.9)]
        E = list(ex.map(job_model, [(head, x, cp(head), n_part, n_paths) for x in logs]))
        log("   and 8 lognormal models")
        months = sorted({d[:7]: d for d in reversed(sorted(ok))}.values())
        B = list(ex.map(job_model, [(d, x, cp(d), n_part, n_paths) for d in months for x in ["lv"] + grid[1::4] + grid[3::8]]))
        log(f"B. {len(B)} models on {len(months)} other days")
        C = list(ex.map(job_model, [(d, x, cp(d), n_part, n_paths) for d in weekly for x in ("lv", "fit")], chunksize=2))
        log(f"C. {len(weekly)} weeks")
        pairs = [(d, (date.fromisoformat(d) + timedelta(91)).isoformat()) for d in weekly]
        pairs = [(a, next((x for x in sorted(ok) if x >= b), None), n_paths) for a, b in pairs]
        D = list(ex.map(job_forecast, [x for x in pairs if x[1]]))
        log(f"D. {len(D)} forecasts")
    R = dict(quick=quick, headline_day=head, surfaces=surf, models=A, other_family=E, other_days=B, weekly=C, forecast=D)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/results.json").write_text(json.dumps(R, indent=1))
    log("results/results.json written")


if __name__ == "__main__":
    main()
