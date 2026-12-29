"""Monte Carlo: local volatility, and local-stochastic volatility by the particle method.

All paths are simulated for x = ln(S / F(t)), daily steps, log-Euler. The result is
the spot on each observation date plus the lowest daily close, so one simulation
prices every note that shares those dates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np

from .curve import Curve
from .heston import Heston, LogVol
from .products import Autocall, cashflows

X_LO, X_HI, N_X = -3.0, 2.0, 1001


@dataclass(frozen=True)
class Paths:
    obs_times: np.ndarray
    m_obs: np.ndarray    # paths x dates, martingale S / F
    s_min: np.ndarray    # lowest daily S / S0

    def subset(self, obs_times) -> "Paths":
        """Same paths on fewer dates. The last date must stay, since s_min runs to it."""
        obs = np.asarray(obs_times, float)
        idx = np.abs(self.obs_times[None, :] - obs[:, None]).argmin(axis=1)
        if np.max(np.abs(self.obs_times[idx] - obs)) > 1e-9 or idx[-1] != len(self.obs_times) - 1:
            raise ValueError("dates must be a subset ending on the last simulated date")
        return Paths(obs, self.m_obs[:, idx], self.s_min)


@nb.njit(parallel=True, cache=True)
def _simulate(var, lev2, use_sv, logn, v0, kappa, theta, xi, rho, dt, fwd, obs_idx, n_pair, seed, h):
    """Antithetic pairs. ``var`` holds sigma_LV^2, ``lev2`` the squared leverage function."""
    n_t, n_x = var.shape
    n_obs = len(obs_idx)
    m = np.empty((2 * n_pair, n_obs))
    low = np.empty(2 * n_pair)
    chunk = 1000
    sq = np.sqrt(dt)
    rb = np.sqrt(1 - rho * rho)
    for c in nb.prange((n_pair + chunk - 1) // chunk):
        np.random.seed(seed + c)             # reproducible whatever the thread count
        z = np.empty((n_t, 2))
        for p in range(c * chunk, min(n_pair, (c + 1) * chunk)):
            for i in range(n_t):
                z[i, 0] = np.random.standard_normal()
                if use_sv:
                    z[i, 1] = np.random.standard_normal()
            for a in range(2):
                sg = 1.0 - 2.0 * a
                x, v, lo, o = 0.0, v0, 1.0, 0
                for i in range(n_t):
                    y = (x - X_LO) / h
                    y = min(max(y, 0.0), n_x - 1.000001)
                    j = int(y)
                    f = y - j
                    if use_sv:
                        vp = np.exp(v) if logn else max(v, 0.0)
                        s2 = ((1 - f) * lev2[i, j] + f * lev2[i, j + 1]) * vp
                        dw = sg * z[i, 0]
                        v += kappa * (theta - (v if logn else vp)) * dt + xi * (1.0 if logn else np.sqrt(vp)) * sq * (
                            rho * dw + rb * sg * z[i, 1])
                    else:
                        s2 = (1 - f) * var[i, j] + f * var[i, j + 1]
                        dw = sg * z[i, 0]
                    x += -0.5 * s2 * dt + np.sqrt(s2) * sq * dw
                    s = np.exp(x) * fwd[i]
                    if s < lo:
                        lo = s
                    if o < n_obs and i + 1 == obs_idx[o]:
                        m[2 * p + a, o] = np.exp(x)
                        o += 1
                low[2 * p + a] = lo
    return m, low


def _tables(surface, T, steps_per_year):
    n_t = int(round(T * steps_per_year))
    dt = T / n_t
    x = np.linspace(X_LO, X_HI, N_X)
    var = surface.local_var(x[None, :], ((np.arange(n_t) + 0.5) * dt)[:, None])
    return x, dt, np.ascontiguousarray(np.broadcast_to(var, (n_t, N_X)))


def _daily_forward(curve, n, dt):
    return np.asarray(curve.fwd((np.arange(n) + 1) * dt))


def _obs_index(obs, dt):
    idx = np.rint(np.asarray(obs) / dt).astype(np.int64)
    if np.max(np.abs(idx * dt - obs)) > 1e-9:
        raise ValueError("observation dates must fall on the time grid")
    return idx


def simulate_lv(surface, obs_times, curve: Curve, n_paths=200_000, seed=1, steps_per_year=252) -> Paths:
    obs = np.asarray(obs_times, float)
    x, dt, var = _tables(surface, obs[-1], steps_per_year)
    m, lo = _simulate(var, var[:1], False, False, 0., 0., 0., 0., 0., dt,
                      _daily_forward(curve, len(var), dt), _obs_index(obs, dt),
                      n_paths // 2, seed, x[1] - x[0])
    return Paths(obs, m, lo)


def _state(h):
    """(is lognormal, v0, kappa, theta, sigma, rho), in ln v for the lognormal model."""
    if isinstance(h, LogVol):
        return True, np.log(h.v0), h.kappa, np.log(h.theta), h.sigma, h.rho
    return False, h.v0, h.kappa, h.theta, h.sigma, h.rho


@dataclass(frozen=True)
class LSV:
    """dS/S = L(S,t) sqrt(v) dW, with v from Heston and L fitted to the local volatility."""

    heston: Heston | LogVol
    lev2: np.ndarray
    var: np.ndarray
    dt: float
    steps_per_year: int

    def simulate(self, obs_times, curve: Curve, n_paths=200_000, seed=1) -> Paths:
        obs = np.asarray(obs_times, float)
        idx = _obs_index(obs, self.dt)
        H, n = self.heston, idx[-1]
        m, lo = _simulate(self.var[:n], self.lev2[:n], True, *_state(H),
                          self.dt, _daily_forward(curve, n, self.dt), idx, n_paths // 2, seed, (X_HI - X_LO) / (N_X - 1))
        return Paths(obs, m, lo)


@nb.njit(cache=True)
def _cond_mean(x, v, n_bin, lo, hi):
    """Sums of v and of weights around each bin centre (linear binning): their ratio is E[v | x]."""
    s, w = np.zeros(n_bin), np.zeros(n_bin)
    h = (hi - lo) / (n_bin - 1)
    for i in range(len(x)):
        y = (x[i] - lo) / h
        if y < 0 or y >= n_bin - 1:
            continue
        j = int(y)
        f = y - j
        vp = v[i]
        s[j] += (1 - f) * vp
        w[j] += 1 - f
        s[j + 1] += f * vp
        w[j + 1] += f
    return s, w


@nb.njit(parallel=True, cache=True)
def _advance(x, v, lev2, z1, z2, logn, kappa, theta, xi, rho, dt, h):
    sq, rb, n_x = np.sqrt(dt), np.sqrt(1 - rho * rho), len(lev2)
    for i in nb.prange(len(x)):
        y = min(max((x[i] - X_LO) / h, 0.0), n_x - 1.000001)
        j = int(y)
        f = y - j
        vp = np.exp(v[i]) if logn else max(v[i], 0.0)
        s2 = ((1 - f) * lev2[j] + f * lev2[j + 1]) * vp
        x[i] += -0.5 * s2 * dt + np.sqrt(s2) * sq * z1[i]
        v[i] += kappa * (theta - (v[i] if logn else vp)) * dt + xi * (1.0 if logn else np.sqrt(vp)) * sq * (rho * z1[i] + rb * z2[i])


def calibrate_lsv(surface, heston: Heston | LogVol, T, n_particles=200_000, seed=7, steps_per_year=252,
                  n_bin=120) -> LSV:
    """Guyon & Henry-Labordere particle method: L^2(x,t) = sigma_LV^2(x,t) / E[v_t | x_t = x]."""
    x_g, dt, var = _tables(surface, T, steps_per_year)
    rng = np.random.default_rng(seed)
    half = n_particles // 2
    logn = isinstance(heston, LogVol)
    x, v = np.zeros(2 * half), np.full(2 * half, _state(heston)[1])
    lev2 = np.empty_like(var)
    for i in range(len(var)):
        if i == 0:
            cond = np.full(N_X, heston.v0)
        else:
            m, sd = x.mean(), x.std()
            lo, hi = m - 5 * sd, m + 5 * sd
            s, w = _cond_mean(x, np.exp(v) if logn else np.maximum(v, 0.0), n_bin, lo, hi)
            ok = w > 50                      # flat extrapolation where particles are rare
            c = np.linspace(lo, hi, n_bin)
            cond = np.interp(x_g, c[ok], s[ok] / w[ok])
        lev2[i] = var[i] / np.maximum(cond, 1e-6)
        z1, z2 = rng.standard_normal(half), rng.standard_normal(half)
        _advance(x, v, lev2[i], np.concatenate([z1, -z1]), np.concatenate([z2, -z2]),
                 logn, *_state(heston)[2:], dt, x_g[1] - x_g[0])
    return LSV(heston, lev2, var, dt, steps_per_year)


@dataclass(frozen=True)
class MCResult:
    base: float
    per_coupon: float
    _b: np.ndarray
    _c: np.ndarray

    def price(self, c):
        return self.base + c * self.per_coupon

    def stderr(self, c):
        """Standard error from antithetic-pair averages."""
        y = self._b + c * self._c
        y = 0.5 * (y[0::2] + y[1::2])
        return float(y.std(ddof=1) / np.sqrt(len(y)))

    def fair_coupon(self, target=1.0):
        return (target - self.base) / self.per_coupon


def value(p: Autocall, paths: Paths, curve: Curve, spot=1.0) -> MCResult:
    if len(p.obs_times) != len(paths.obs_times) or np.max(np.abs(p.obs_times - paths.obs_times)) > 1e-9:
        raise ValueError("paths were simulated on other observation dates")
    s = spot * paths.m_obs * curve.fwd(paths.obs_times)
    b, c = cashflows(p, s, spot * paths.s_min < p.ki_barrier, curve.df(paths.obs_times))
    return MCResult(float(b.mean()), float(c.mean()), b, c)
