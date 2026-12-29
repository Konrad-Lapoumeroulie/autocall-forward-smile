"""Forward and discount curves. For listed options both come from put-call parity."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Curve:
    """ln(F(t)/S0) and ln D(t), linear between pillars, last slope kept beyond."""

    t: np.ndarray
    log_fwd: np.ndarray
    log_df: np.ndarray

    @staticmethod
    def flat(rate: float, div: float) -> "Curve":
        t = np.array([1.0, 2.0])
        return Curve(t, (rate - div) * t, -rate * t)

    def _at(self, t, y):
        x, y = np.append(0.0, self.t), np.append(0.0, y)
        t = np.asarray(t, float)
        j = np.clip(np.searchsorted(x, t), 1, len(x) - 1)
        return y[j - 1] + (y[j] - y[j - 1]) / (x[j] - x[j - 1]) * (t - x[j - 1])

    def fwd(self, t):
        """F(t) / S0."""
        return np.exp(self._at(t, self.log_fwd))

    def df(self, t):
        return np.exp(self._at(t, self.log_df))

    def bumped(self, d_rate=0.0, d_div=0.0) -> "Curve":
        return Curve(self.t, self.log_fwd + (d_rate - d_div) * self.t, self.log_df - d_rate * self.t)
