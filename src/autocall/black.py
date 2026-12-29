"""Undiscounted Black formulas on a unit forward (strike = exp(k))."""
import numpy as np
from scipy.special import ndtr


def black(k, w, call=True):
    """Undiscounted Black price for log-moneyness k and total variance w (F = 1)."""
    k, w = np.broadcast_arrays(np.asarray(k, float), np.asarray(w, float))
    s = np.sqrt(np.maximum(w, 1e-300))
    d1 = -k / s + 0.5 * s
    c = ndtr(d1) - np.exp(k) * ndtr(d1 - s)
    return c if call else c - 1.0 + np.exp(k)


def vega(k, w, t):
    """d(price)/d(vol) on a unit forward."""
    s = np.sqrt(w)
    d1 = -np.asarray(k) / s + 0.5 * s
    return np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi) * np.sqrt(t)


def implied_vol(price, k, t, call=True):
    """Vectorised bisection. Exact to about 1e-12; returns nan outside no-arbitrage bounds."""
    price, k, t = (a.astype(float) for a in np.broadcast_arrays(price, k, t))
    if not call:
        price = price + 1.0 - np.exp(k)
    lo, hi = np.full(price.shape, 1e-8), np.full(price.shape, 25.0)  # total variance
    bad = (price <= np.maximum(1 - np.exp(k), 0)) | (price >= 1)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        up = black(k, mid) < price
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return np.where(bad, np.nan, np.sqrt(0.5 * (lo + hi) / t))
