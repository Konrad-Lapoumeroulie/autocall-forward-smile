"""Arbitrage-free implied-volatility surface (eSSVI) and Dupire local variance.

Each expiry has three numbers (theta, psi, chi = rho * psi) and

    w(k) = 1/2 [ theta + chi k + sqrt(psi^2 k^2 + 2 chi theta k + theta^2) ]

which is the eSSVI slice of Hendriks & Martini (2019). Between expiries the three
numbers are interpolated linearly in time (Corbetta et al. 2019), so every
derivative needed by Dupire's formula is available in closed form.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .data import QuoteSet


def dupire(k, w, wk, wkk, wt):
    """Local variance and Durrleman's density term g from total-variance derivatives."""
    g = (1 - 0.5 * k * wk / w) ** 2 - 0.25 * wk**2 * (1 / w + 0.25) + 0.5 * wkk
    return wt / g, g


class Surface:
    """Interface: ``derivs(k, t) -> (w, w_k, w_kk, w_t)`` at fixed forward moneyness."""

    def derivs(self, k, t):
        raise NotImplementedError

    def total_var(self, k, t):
        return self.derivs(k, t)[0]

    def iv(self, k, t):
        return np.sqrt(self.total_var(k, t) / t)

    def local_var(self, k, t):
        return dupire(np.asarray(k, float), *self.derivs(k, t))[0]

    def density_term(self, k, t):
        return dupire(np.asarray(k, float), *self.derivs(k, t))[1]


@dataclass(frozen=True)
class ESSVI(Surface):
    expiry: np.ndarray
    theta: np.ndarray
    psi: np.ndarray
    chi: np.ndarray

    @property
    def rho(self):
        return self.chi / self.psi

    def _nodes(self, t):
        """Values and time-slopes of (theta, psi, chi). Linear from 0 at t = 0."""
        T = np.concatenate(([0.0], self.expiry))
        j = np.clip(np.searchsorted(T, t, side="left"), 1, len(T) - 1)
        out = []
        for p in (self.theta, self.psi, self.chi):
            p = np.concatenate(([0.0], p))
            slope = (p[j] - p[j - 1]) / (T[j] - T[j - 1])
            out.append((p[j - 1] + slope * (t - T[j - 1]), slope))
        return out

    def derivs(self, k, t):
        k, t = np.broadcast_arrays(np.asarray(k, float), np.asarray(t, float))
        if np.any(t > self.expiry[-1] * (1 + 1e-12)):
            raise ValueError("surface is not extrapolated beyond the last quoted expiry")
        (th, dth), (ps, dps), (ch, dch) = self._nodes(t)
        r = np.sqrt((ps * k) ** 2 + 2 * ch * th * k + th**2)
        n = ps**2 * k + ch * th
        w = 0.5 * (th + ch * k + r)
        wk = 0.5 * (ch + n / r)
        wkk = 0.5 * th**2 * (ps**2 - ch**2) / r**3
        wt = 0.5 * (dth + dch * k + (ps * dps * k**2 + k * (dch * th + ch * dth) + th * dth) / r)
        return w, wk, wkk, wt


@dataclass(frozen=True)
class Bumped(Surface):
    """Implied vol + shift + tilt * k, the tilt levelling off beyond |k| = 0.3 or so.

    The levelling keeps far wings free of arbitrage: a straight line would not.
    """

    base: Surface
    shift: float = 0.0
    tilt: float = 0.0  # change of vol per unit of log-moneyness, near the money

    def derivs(self, k, t):
        k, t = np.broadcast_arrays(np.asarray(k, float), np.asarray(t, float))
        w, wk, wkk, wt = self.base.derivs(k, t)
        # s = sqrt(w) + b(k) sqrt(t),  bumped total variance = s^2
        rt, rw = np.sqrt(t), np.sqrt(w)
        th = np.tanh(k / 0.3)
        b = self.shift + self.tilt * 0.3 * th
        db = self.tilt * (1 - th**2)
        dbb = -2 * self.tilt / 0.3 * th * (1 - th**2)
        s = rw + b * rt
        sk = 0.5 * wk / rw + db * rt
        skk = 0.5 * wkk / rw - 0.25 * wk**2 / rw**3 + dbb * rt
        st = 0.5 * wt / rw + 0.5 * b / rt
        return s**2, 2 * s * sk, 2 * (sk**2 + s * skk), 2 * s * st


@dataclass(frozen=True)
class FixedStrike(Surface):
    """``base`` seen from a new forward, each quoted vol staying with its strike.

    The new forward is F(t) exp(spot_shift + carry_shift * t), so log-moneyness k
    there is k + spot_shift + carry_shift * t on the original surface.
    """

    base: Surface
    spot_shift: float = 0.0
    carry_shift: float = 0.0

    def derivs(self, k, t):
        w, wk, wkk, wt = self.base.derivs(k + self.spot_shift + self.carry_shift * t, t)
        return w, wk, wkk, wt + self.carry_shift * wk


@dataclass(frozen=True)
class NoSkew(Surface):
    """At-the-money-forward term structure of ``base``, with the smile removed."""

    base: Surface

    def derivs(self, k, t):
        k, t = np.broadcast_arrays(np.asarray(k, float), np.asarray(t, float))
        w, _, _, wt = self.base.derivs(np.zeros_like(k), t)
        return w, np.zeros_like(k), np.zeros_like(k), wt


@dataclass(frozen=True)
class Flat(Surface):
    vol: float

    def derivs(self, k, t):
        k, t = np.broadcast_arrays(np.asarray(k, float), np.asarray(t, float))
        z = np.zeros_like(k)
        return self.vol**2 * t, z, z, np.full_like(k, self.vol**2)


# --------------------------------------------------------------- calibration
_EPS = 1e-6


def _unpack(p, n):
    """Map an unconstrained vector to nodes that satisfy the no-arbitrage conditions.

    Butterfly (Gatheral & Jacquier): psi (1+|rho|) < 4, psi^2 (1+|rho|) <= 4 theta.
    Calendar (Hendriks & Martini, sufficient): theta up, psi/theta down, and
    |rho2 psi2 - rho1 psi1| <= psi2 - psi1.
    """
    rho = 0.999 * np.tanh(p[:n])
    th, ps, gap = np.empty(n), np.empty(n), 0.0
    for i in range(n):
        lam = 1 / (1 + np.exp(-p[2 * n + i]))
        cap = 4 * (1 - _EPS) / (1 + abs(rho[i]))
        if i == 0:
            th[0] = np.exp(p[n])
            lo, hi = 0.0, min(cap, np.sqrt(cap * th[0]))
        else:
            a, b = rho[i - 1], rho[i]
            ratio = max((1 + a) / (1 + b), (1 - a) / (1 - b))
            th[i] = th[i - 1] * ratio + np.exp(p[n + i])
            lo = ps[i - 1] * ratio
            hi = min(cap, np.sqrt(cap * th[i]), ps[i - 1] * th[i] / th[i - 1])
        if hi < lo:                      # infeasible: penalised by the caller
            gap += lo - hi
            hi = lo
        ps[i] = lo + lam * (hi - lo)
    return th, ps, rho * ps, gap


def calibrate(q: QuoteSet, x0=None, return_x=False, weights=None):
    """Least squares in implied-vol points. All quotes weigh the same unless ``weights`` is given."""
    wt = 1.0 if weights is None else np.asarray(weights, float)
    T, n = q.expiries, len(q.expiries)
    idx = np.searchsorted(T, q.maturity)

    def resid(p):
        th, ps, ch, gap = _unpack(p, n)
        a, b, c = th[idx], ps[idx], ch[idx]
        w = 0.5 * (a + c * q.k + np.sqrt((b * q.k) ** 2 + 2 * c * a * q.k + a**2))
        return np.append(wt * (np.sqrt(w / q.maturity) - q.iv), 100 * gap)

    if x0 is None:
        atm = np.array([np.interp(0, q.k[idx == i][np.argsort(q.k[idx == i])],
                                  q.iv[idx == i][np.argsort(q.k[idx == i])]) for i in range(n)])
        th = np.maximum.accumulate(atm**2 * T)
        inc = np.maximum(np.diff(th, prepend=0), 1e-5)
        starts = [np.concatenate([np.full(n, r), np.log(inc), np.full(n, l)])
                  for r in (-0.5, -0.9) for l in (0.0, 1.5)]
    else:
        starts = [x0]
    fits = [least_squares(resid, s, x_scale="jac", max_nfev=400, xtol=1e-12, ftol=1e-12) for s in starts]
    best = min(fits, key=lambda f: f.cost)
    th, ps, ch, gap = _unpack(best.x, n)
    if gap > 0:
        raise RuntimeError("calibration ended in an infeasible region")
    s = ESSVI(T, th, ps, ch)
    return (s, best.x) if return_x else s


def arbitrage_report(s: Surface, t_max: float, k_lim=1.5, nk=601, nt=400) -> dict:
    """Brute-force check on a dense grid, independent of the analytic conditions."""
    k = np.linspace(-k_lim, k_lim, nk)
    t = np.linspace(t_max / nt, t_max, nt)[:, None]
    w, wk, wkk, wt = s.derivs(k, t)
    lv, g = dupire(k, w, wk, wkk, wt)
    return dict(min_density_term=float(g.min()), min_calendar_slope=float(wt.min()),
                min_local_vol=float(np.sqrt(lv.min())) if lv.min() > 0 else float("nan"),
                max_local_vol=float(np.sqrt(lv.max())))
