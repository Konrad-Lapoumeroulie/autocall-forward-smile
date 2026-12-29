"""Heston model: semi-closed vanilla prices and calibration (backbone of the LSV model)."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares

from .black import black, vega


@dataclass(frozen=True)
class LogVol:
    """Lognormal variance: ln v mean-reverts to ln theta. A backbone unlike Heston's square root."""

    v0: float
    kappa: float
    theta: float
    sigma: float                  # vol of ln v
    rho: float


_U, _W = np.polynomial.legendre.leggauss(160)


@dataclass(frozen=True)
class Heston:
    v0: float
    kappa: float
    theta: float
    sigma: float
    rho: float

    def scaled(self, eta: float) -> "Heston":
        """Same model with vol-of-vol multiplied by eta (the LSV mixing knob)."""
        return replace(self, sigma=eta * self.sigma)

    def cf(self, u, t):
        """E[exp(iu ln M_t)], M the unit-forward martingale (stable 'little trap' form)."""
        k, s, r = self.kappa, self.sigma, self.rho
        b = k - 1j * r * s * u
        d = np.sqrt(b * b + s * s * (1j * u + u * u))
        g = (b - d) / (b + d)
        e = np.exp(-d * t)
        c = k * self.theta / s**2 * ((b - d) * t - 2 * np.log((1 - g * e) / (1 - g)))
        return np.exp(c + self.v0 * (b - d) / s**2 * (1 - e) / (1 - g * e))

    def call(self, k, t):
        """Undiscounted call on a unit forward for an array k and one maturity (Lewis 2001)."""
        k = np.atleast_1d(np.asarray(k, float))
        umax = 12.0 / np.sqrt(min(self.v0, self.theta) * t) + 20
        u = 0.5 * umax * (_U + 1)
        f = self.cf(u - 0.5j, t) / (u * u + 0.25)
        integ = np.real(np.exp(-1j * np.outer(k, u)) * f) @ (0.5 * umax * _W)
        return 1 - np.exp(0.5 * k) / np.pi * integ


def calibrate(quotes, t_min: float = 0.15) -> Heston:
    """Vega-weighted least squares. Expiries under t_min are left out: five parameters
    cannot fit both ends, and the note lives at the long end."""
    keep = quotes.maturity >= t_min
    T, k, iv = quotes.maturity[keep], quotes.k[keep], quotes.iv[keep]
    w = iv**2 * T
    target, vg = black(k, w), np.maximum(vega(k, w, T), 1e-3)
    groups = [(t, T == t) for t in np.unique(T)]

    def resid(p):
        m, out = Heston(*p), np.empty(len(k))
        for t, g in groups:
            out[g] = m.call(k[g], t)
        return (out - target) / vg

    lo, hi = [0.005, 0.05, 0.005, 0.05, -0.98], [0.5, 10, 0.5, 2.0, 0.0]
    fits = [least_squares(resid, x0, bounds=(lo, hi), x_scale=[0.05, 1, 0.05, 0.5, 0.5])
            for x0 in ([0.05, 1.0, 0.07, 0.5, -0.7], [0.05, 0.3, 0.12, 0.4, -0.7])]
    return Heston(*min(fits, key=lambda f: f.cost).x)
