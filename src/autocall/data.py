"""Quote container, and two small public surfaces used only by the tests.

The study itself runs on S&P 500 chains, read by ``autocall.spx``.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .curve import Curve

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True)
class QuoteSet:
    """Implied vols for one underlying on one date.

    ``strike`` is K / S0. ``curve`` turns it into forward moneyness k = ln(K / F(T)).
    ``half_width`` is half the bid-ask spread in vol, when the source has one.
    """

    name: str
    maturity: np.ndarray  # years
    strike: np.ndarray    # K / S0
    iv: np.ndarray        # decimal Black vol
    curve: Curve
    half_width: np.ndarray | None = None

    def __post_init__(self):
        if not (len(self.maturity) == len(self.strike) == len(self.iv)):
            raise ValueError("maturity, strike and iv must have the same length")
        if np.any(self.maturity <= 0) or np.any(self.strike <= 0):
            raise ValueError("maturities and strikes must be positive")
        if np.any(self.iv < 0.01) or np.any(self.iv > 3.0):
            raise ValueError("implied vols must be decimals (0.25, not 25)")

    @property
    def k(self) -> np.ndarray:
        return np.log(self.strike / self.curve.fwd(self.maturity))

    @property
    def expiries(self) -> np.ndarray:
        return np.unique(self.maturity)

    def with_curve(self, curve: Curve) -> "QuoteSet":
        return replace(self, curve=curve)

    def with_iv(self, iv: np.ndarray) -> "QuoteSet":
        return replace(self, iv=np.asarray(iv, float))


def load_quotes(path, rate: float, div: float, name: str | None = None) -> QuoteSet:
    """Read a CSV with columns maturity_years, strike_over_spot, implied_vol."""
    path = Path(path)
    with path.open(newline="") as fh:
        rows = [r for r in csv.DictReader(ln for ln in fh if not ln.startswith("#"))]
    col = lambda c: np.array([float(r[c]) for r in rows])
    return QuoteSet(name or path.stem, col("maturity_years"), col("strike_over_spot"),
                    col("implied_vol"), Curve.flat(rate, div))


# Carry is NOT in the source file for the Euro Stoxx 50: both numbers are
# assumptions (round, chosen before any pricing run). See DECISIONS.md.
SX5E_RATE, SX5E_DIV = 0.02, 0.035


def load_sx5e(rate: float = SX5E_RATE, div: float = SX5E_DIV) -> QuoteSet:
    """Euro Stoxx 50 listed options, 1 March 2010 (Andreasen & Huge)."""
    return load_quotes(DATA_DIR / "sx5e_2010-03-01.csv", rate, div, "SX5E 2010-03-01")


def load_dax() -> QuoteSet:
    """DAX options, 5 July 2002 (Sepp). Total-return index, so div = 0.

    The source gives one rate per expiry (3.41% to 4.01%); 3.9% is close to the
    two-year end, the horizon used in the robustness test.
    """
    return load_quotes(DATA_DIR / "dax_2002-07-05.csv", 0.039, 0.0, "DAX 2002-07-05")
