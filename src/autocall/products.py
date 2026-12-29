"""Autocallable note terms. All levels are fractions of the initial fixing."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Autocall:
    """One-underlying autocallable note, notional 1, fixing date observations.

    * On every observation date with S >= coupon_barrier a coupon
      ``coupon * coupon_weight[i]`` is paid.
    * On every callable date with S >= call_barrier the note redeems at par.
    * At maturity, if not called: par, unless knocked in, then min(S, 1).

    ``ki_style`` is "european" (level at maturity) or "daily" (daily closes).
    ``memory`` pays missed coupons later. It is supported by Monte Carlo only.
    """

    obs_times: tuple
    call_barrier: tuple            # np.inf = not callable on that date
    coupon_barrier: float
    coupon_weight: tuple
    ki_barrier: float
    coupon: float = 0.0            # per annum
    ki_style: str = "european"
    memory: bool = False

    def __post_init__(self):
        n = len(self.obs_times)
        if not (len(self.call_barrier) == len(self.coupon_weight) == n):
            raise ValueError("one call barrier and one coupon weight per observation date")
        if np.any(np.diff((0.0,) + tuple(self.obs_times)) <= 0):
            raise ValueError("observation dates must be increasing and positive")
        if self.ki_style not in ("european", "daily"):
            raise ValueError("ki_style must be 'european' or 'daily'")

    @property
    def maturity(self) -> float:
        return self.obs_times[-1]

    def with_coupon(self, coupon: float) -> "Autocall":
        return replace(self, coupon=float(coupon))


def phoenix(maturity=5.0, freq=4, call=1.0, coupon_barrier=0.70, ki=0.60,
            first_call=1.0, **kw) -> Autocall:
    """Contingent-income autocallable: small coupon each period above a low barrier."""
    n = round(maturity * freq)
    t = tuple((i + 1) / freq for i in range(n))
    return Autocall(t, tuple(call if u >= first_call - 1e-9 else np.inf for u in t),
                    coupon_barrier, (1.0 / freq,) * n, ki, **kw)


def athena(maturity=5.0, freq=1, call=1.0, ki=0.60, **kw) -> Autocall:
    """Snowball: one coupon of (years elapsed x coupon), paid only when called.

    The coupon barrier equals the call barrier, so a coupon always comes with
    redemption and its weight is simply the elapsed time.
    """
    n = round(maturity * freq)
    t = tuple((i + 1) / freq for i in range(n))
    return Autocall(t, (call,) * n, call, t, ki, **kw)


def cashflows(p: Autocall, s_obs: np.ndarray, knocked: np.ndarray, disc: np.ndarray):
    """Discounted (redemption leg, coupon leg per unit of annual coupon) per path.

    s_obs   paths x dates, spot on observation dates
    knocked bool per path, used only when ki_style == "daily"
    disc    discount factor per observation date
    """
    n_path, n_obs = s_obs.shape
    alive = np.ones(n_path, bool)
    base, cpn, owed = np.zeros(n_path), np.zeros(n_path), np.zeros(n_path)
    for i in range(n_obs):
        s = s_obs[:, i]
        pays = alive & (s >= p.coupon_barrier)
        cpn += disc[i] * pays * (p.coupon_weight[i] + owed)
        if p.memory:
            owed = np.where(pays, 0.0, owed + p.coupon_weight[i])
        if i < n_obs - 1:
            called = alive & (s >= p.call_barrier[i])
            base += disc[i] * called
            alive &= ~called
        else:
            ki = knocked if p.ki_style == "daily" else s < p.ki_barrier
            base += disc[i] * alive * np.where(ki, np.minimum(s, 1.0), 1.0)
    return base, cpn


def outcome(p: Autocall, s_obs: np.ndarray, knocked: np.ndarray) -> dict:
    """Risk-neutral statistics: mean life in years, probability of an early call and of a capital loss."""
    called = s_obs[:, :-1] >= np.asarray(p.call_barrier[:-1])
    early = called.any(axis=1)
    t = np.asarray(p.obs_times)
    life = np.where(early, t[called.argmax(axis=1)] if called.shape[1] else t[-1], t[-1])
    last = s_obs[:, -1]
    ki = knocked if p.ki_style == "daily" else last < p.ki_barrier
    return dict(life=float(life.mean()), p_call=float(early.mean()),
                p_loss=float((~early & ki & (last < 1.0)).mean()))
