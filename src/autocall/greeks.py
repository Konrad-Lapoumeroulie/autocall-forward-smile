"""Bump-and-reprice sensitivities on the PDE (no Monte Carlo noise)."""
from __future__ import annotations

import numpy as np

from .pde import solve
from .surface import Bumped, FixedStrike


def pde_greeks(p, surface, coupon, curve, spot=1.0, **num) -> dict:
    """Price and sensitivities in points of notional (1 point = 1% of notional).

    delta_strike  per +1% spot, each implied vol stays with its strike
    delta_local   per +1% spot, local-volatility function fixed (the model's own delta)
    delta_moving  per +1% spot, the smile moves with spot (sticky moneyness)
    vega          per +1 vol point, parallel move of the implied surface
    skew          smile steepened by about +1 vol point at 90% and -1 at 110% moneyness
    rho, div      per +10 bp in the rate or dividend yield, each vol stays with its strike
    div_moving    same as div, vols fixed in forward moneyness

    With no skew the three deltas are the same number.
    """
    f = lambda sf=surface, s=spot, cv=curve: 100 * solve(p, sf, cv, s, **num).price(coupon)
    r0 = solve(p, surface, curve, spot, **num)
    dv, dq = 0.005, 0.0025
    up, dn = np.log(1.01), np.log(0.99)
    per10bp = 0.001 / (2 * dq)
    hi, lo = FixedStrike(surface, carry_shift=dq), FixedStrike(surface, carry_shift=-dq)
    return dict(
        price=100 * r0.price(coupon),
        delta_strike=(f(FixedStrike(surface, up), spot * 1.01) - f(FixedStrike(surface, dn), spot * 0.99)) / 2,
        delta_local=r0.delta(coupon) * spot,
        delta_moving=(f(s=spot * 1.01) - f(s=spot * 0.99)) / 2,
        vega=(f(Bumped(surface, dv)) - f(Bumped(surface, -dv))) / (200 * dv),
        skew=f(Bumped(surface, 0.0, -0.05)) - f(Bumped(surface, 0.0, 0.05)),
        rho=(f(hi, cv=curve.bumped(dq)) - f(lo, cv=curve.bumped(-dq))) * per10bp,
        div=(f(lo, cv=curve.bumped(0.0, dq)) - f(hi, cv=curve.bumped(0.0, -dq))) * per10bp,
        div_moving=(f(cv=curve.bumped(0.0, dq)) - f(cv=curve.bumped(0.0, -dq))) * per10bp,
    )
