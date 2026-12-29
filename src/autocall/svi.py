"""SVI surface: five parameters per expiry, fitted from the shortest to the longest.

    w(k) = a + b [ rho (k - m) + sqrt((k - m)^2 + s^2) ]          (Gatheral 2004)

Butterfly and calendar arbitrage are penalised on a dense grid while fitting, then
checked again on the finished surface. Between expiries total variance is linear in
time at fixed forward moneyness, which cannot create calendar arbitrage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .data import QuoteSet
from .surface import Surface, dupire

_GRID = np.linspace(-3.6, 3.6, 289)          # wider than any pricing grid
_LO = np.array([-1.0, np.log(1e-4), -3.0, -1.0, np.log(5e-3)])
_HI = np.array([2.0, np.log(3.0), 3.0, 1.0, np.log(3.0)])


def _slice(p, k):
    a, b, rho, m, s = p
    y = k - m
    r = np.sqrt(y * y + s * s)
    return a + b * (rho * y + r), b * (rho + y / r), b * s * s / r**3


@dataclass(frozen=True)
class SVI(Surface):
    expiry: np.ndarray
    params: np.ndarray            # expiries x 5

    def derivs(self, k, t):
        k, t = np.broadcast_arrays(np.asarray(k, float), np.asarray(t, float))
        if np.any(t > self.expiry[-1] * (1 + 1e-12)):
            raise ValueError("surface is not extrapolated beyond the last quoted expiry")
        T = np.concatenate(([0.0], self.expiry))
        P = np.vstack([np.zeros(5), self.params])         # w = 0 at t = 0
        P[0, 4] = 1.0
        j = np.clip(np.searchsorted(T, t, side="left"), 1, len(T) - 1)
        lo = _slice(np.moveaxis(P[j - 1], -1, 0), k)
        hi = _slice(np.moveaxis(P[j], -1, 0), k)
        dt = T[j] - T[j - 1]
        u = (t - T[j - 1]) / dt
        w, wk, wkk = (x + u * (y - x) for x, y in zip(lo, hi))
        return w, wk, wkk, (hi[0] - lo[0]) / dt


def calibrate_svi(q: QuoteSet, iv=None, g_min=0.10, lv_min=0.05) -> SVI:
    """Least squares in vol, tight quotes weighing more. ``iv`` replaces the mid vols, for
    instance by bid or ask vols.

    ``g_min`` keeps Durrleman's density term, and ``lv_min`` the calendar slope, clear of
    zero: Dupire's formula divides one by the other.
    """
    iv = q.iv if iv is None else np.asarray(iv, float)
    prev, T0, out = np.zeros_like(_GRID), 0.0, []
    guess = None
    for T in q.expiries:
        m = q.maturity == T
        k, v = q.k[m], iv[m]
        atm = np.interp(0.0, *np.array(sorted(zip(k, v))).T) ** 2 * T
        floor = prev + lv_min**2 * (T - T0)
        wt = np.ones(len(k)) if q.half_width is None else 1 / (q.half_width[m] + 0.002)
        wt = wt / np.sqrt((wt**2).sum())

        def resid(x):
            p = np.array([x[0], np.exp(x[1]), np.tanh(x[2]), x[3], np.exp(x[4])])
            w = _slice(p, k)[0]
            wg, wk, wkk = _slice(p, _GRID)
            _, g = dupire(_GRID, np.maximum(wg, 1e-8), wk, wkk, 1.0)
            lee = max(0.0, p[1] * (1 + abs(p[2])) - 1.95)
            return np.concatenate([
                (np.sqrt(np.maximum(w, 1e-8) / T) - v) * wt,
                np.maximum(0, g_min - g), 3 * np.maximum(0, floor - wg) / T, [lee]])

        starts = [[0.5 * atm, np.log(0.4 * np.sqrt(atm) * c), np.arctanh(r), 0.0, np.log(0.6 * np.sqrt(atm))]
                  for c in (0.7, 1.5) for r in (-0.5, -0.8)]
        if guess is not None:
            starts.append(guess)
        x = min((least_squares(resid, np.clip(s, _LO + 1e-6, _HI - 1e-6), bounds=(_LO, _HI), max_nfev=300,
                               x_scale="jac") for s in starts), key=lambda f: f.cost).x
        guess = x
        p = np.array([x[0], np.exp(x[1]), np.tanh(x[2]), x[3], np.exp(x[4])])
        out.append(p)
        prev, T0 = _slice(p, _GRID)[0], T
    return SVI(q.expiries, np.array(out))
