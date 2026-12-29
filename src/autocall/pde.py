"""Finite-difference pricer for local volatility (backward equation in log-forward).

With x = ln(S / F(t)) the note value solves
    V_t + 1/2 sigma^2(x, t) (V_xx - V_x) = 0,
cash flows being discounted to today when they are paid.
Crank-Nicolson, with implicit damping steps after every observation date, and
cell averaging of each payoff jump so that a barrier may fall between nodes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np

from .curve import Curve
from .products import Autocall


@nb.njit(cache=True)
def _step(v, var, h, dt, theta):
    """One backward step for all rows of v. ``var`` is sigma^2 on the grid."""
    m, n = v.shape
    lo, di, up = np.zeros(n), np.zeros(n), np.zeros(n)
    for j in range(n):
        a = 0.5 * var[j]
        if 0 < j < n - 1:
            lo[j], up[j] = a / h**2 + 0.5 * a / h, a / h**2 - 0.5 * a / h
            di[j] = -2 * a / h**2            # the ends keep a value linear in S
    cp = np.empty(n)
    den = np.empty(n)
    for j in range(n):
        l, d, u = -theta * dt * lo[j], 1 - theta * dt * di[j], -theta * dt * up[j]
        den[j] = d - (l * cp[j - 1] if j else 0.0)
        cp[j] = u / den[j]
    e = (1 - theta) * dt
    rhs = np.empty(n)
    for i in range(m):
        for j in range(n):
            q = (1 + e * di[j]) * v[i, j]
            if 0 < j < n - 1:
                q += e * (lo[j] * v[i, j - 1] + up[j] * v[i, j + 1])
            rhs[j] = q
        for j in range(n):
            rhs[j] = (rhs[j] + (theta * dt * lo[j] * rhs[j - 1] if j else 0.0)) / den[j]
        v[i, n - 1] = rhs[n - 1]
        for j in range(n - 2, -1, -1):
            v[i, j] = rhs[j] - cp[j] * v[i, j + 1]


@dataclass(frozen=True)
class PDEResult:
    """Values at t = 0 on the spot grid, split so that price = base + c * per_coupon."""

    spot: np.ndarray
    base: np.ndarray
    per_coupon: np.ndarray
    i0: int
    h: float

    def price(self, c: float) -> float:
        return float(self.base[self.i0] + c * self.per_coupon[self.i0])

    def delta(self, c: float) -> float:
        """dV/dS with the local-volatility function held fixed (S in units of fixing)."""
        v, i = self.base + c * self.per_coupon, self.i0
        return float((v[i + 1] - v[i - 1]) / (2 * self.h) / self.spot[i])

    def fair_coupon(self, target: float = 1.0) -> float:
        return float((target - self.base[self.i0]) / self.per_coupon[self.i0])


def grid(var_table_sd: float, n_x: int):
    half = 6.0 * var_table_sd
    h = 2 * half / (n_x - 1)
    i0 = n_x // 2
    return (np.arange(n_x) - i0) * h, h, i0


def solve(p: Autocall, surface, curve: Curve, spot: float = 1.0,
          n_x: int = 1201, steps_per_year: int = 252) -> PDEResult:
    """Price ``p`` with today's spot at ``spot`` (fraction of the initial fixing).

    ``surface`` is centred on today's forward, so k = 0 is always at the money.
    """
    if p.memory:
        raise NotImplementedError("coupon memory needs one more state: use Monte Carlo")
    T = p.maturity
    x, h, i0 = grid(float(np.sqrt(surface.total_var(0.0, T))) + 0.02, n_x if n_x % 2 else n_x + 1)
    fwd = lambda t: spot * curve.fwd(t)
    above = lambda b, t: np.clip((x - np.log(b / fwd(t))) / h + 0.5, 0.0, 1.0) if np.isfinite(b) else 0 * x
    daily = p.ki_style == "daily"

    # rows: (redemption, unit coupon) for the not-knocked note, then for the knocked one
    v = np.zeros((4 if daily else 2, len(x)))
    n_obs = len(p.obs_times)
    for i in range(n_obs - 1, -1, -1):
        t1 = p.obs_times[i]
        t0 = p.obs_times[i - 1] if i else 0.0
        s, df = fwd(t1) * np.exp(x), curve.df(t1)
        if i == n_obs - 1:
            loss = np.minimum(s, 1.0)
            if daily:
                v[0], v[2] = df, df * loss
            else:
                a = above(p.ki_barrier, t1)
                v[0] = df * (a + (1 - a) * loss)
        else:
            a = above(p.call_barrier[i], t1)
            v[0::2] = df * a + (1 - a) * v[0::2]
            v[1::2] = (1 - a) * v[1::2]
        v[1::2] += df * p.coupon_weight[i] * above(p.coupon_barrier, t1)
        n = max(4, int(round((t1 - t0) * steps_per_year)))
        dt = (t1 - t0) / n
        for m in range(n):
            t = t1 - m * dt
            var = surface.local_var(x, t - 0.5 * dt)
            if daily:
                a = above(p.ki_barrier, t)
                v[:2] = a * v[:2] + (1 - a) * v[2:]
                _step(v, var, h, 0.5 * dt, 1.0)
                _step(v, var, h, 0.5 * dt, 1.0)
            elif m < 2:
                for _ in range(4):
                    _step(v, var, h, 0.25 * dt, 1.0)
            else:
                _step(v, var, h, dt, 0.5)
    return PDEResult(spot * np.exp(x), v[0].copy(), v[1].copy(), i0, h)


def solve_european(payoff, T: float, surface, n_x=1201, steps_per_year=252):
    """Undiscounted value of payoff(M_T) for the unit-forward martingale M (test helper)."""
    x, h, i0 = grid(float(np.sqrt(surface.total_var(0.0, T))) + 0.02, n_x)
    v = np.atleast_2d(payoff(np.exp(x))).astype(float).copy()
    n = max(20, int(round(T * steps_per_year)))
    dt = T / n
    for m in range(n):
        var = surface.local_var(x, T - (m + 0.5) * dt)
        if m < 2:
            for _ in range(4):
                _step(v, var, h, 0.25 * dt, 1.0)
        else:
            _step(v, var, h, dt, 0.5)
    return v[:, i0]
