"""S&P 500 option chains from the HistoricalData.net archive format (free sample: 2022 H2).

The data files stay on your disk: the licence allows research and published results, with
credit, but forbids redistributing the files. See data/SOURCES.md.

For each expiry the forward and the discount factor come from put-call parity on the
bid-ask mids, so no rate or dividend has to be assumed. Vols are then recomputed from
out-of-the-money prices, at the bid, the mid and the ask.
"""
from __future__ import annotations

import csv
import io
import re
import zipfile
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from .black import implied_vol
from .curve import Curve
from .data import QuoteSet

# Target expiries in years. The listed expiry closest to each one is kept.
LADDER = (1 / 12, 2 / 12, .25, .375, .5, .75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5)
AM_SHIFT = 0.28 / 365          # morning settlement: 4:15 pm to 9:30 am is 0.28 day short
ROOTS = ("SPX", "SPXW")


class ChainError(ValueError):
    """The file for that day cannot give a usable surface."""


def list_dates(path) -> list[str]:
    """Trading days in the zip, from the CSV names (YYYY-MM-DD or YYYYMMDD)."""
    with zipfile.ZipFile(path) as z:
        return sorted(_members(z))


def _members(z) -> dict:
    out = {}
    for n in z.namelist():
        m = re.search(r"(20\d\d)-?(\d\d)-?(\d\d)", Path(n).name)
        if m and n.lower().endswith(".csv"):
            out["-".join(m.groups())] = n
    return out


def read_chain(path, day: str):
    """{(expiry, settlement): {strike: {type: (bid, ask)}}} and the index close."""
    chains, closes = defaultdict(lambda: defaultdict(dict)), set()
    with zipfile.ZipFile(path) as z:
        names = _members(z)
        if day not in names:
            raise ChainError(f"{day} is not in {Path(path).name}")
        with z.open(names[day]) as fh:
            for r in csv.DictReader(io.TextIOWrapper(fh, "utf-8")):
                if r["underlying"] not in ROOTS or not r["bid"] or not r["ask"]:
                    continue
                if r["quote_date"][:10] != day:
                    raise ChainError(f"{names[day]} holds quotes of {r['quote_date']}")
                bid, ask = float(r["bid"]), float(r["ask"])
                if r["underlying_close"]:
                    closes.add(float(r["underlying_close"]))
                if 0 < bid < ask:
                    key = (r["expiration"][:10], r["settlement_time"] or ("AM" if r["underlying"] == "SPX" else "PM"))
                    chains[key][float(r["strike"])][r["type"][0].lower()] = (bid, ask)
    if len(closes) != 1:
        raise ChainError(f"{day}: {len(closes)} different index closes")
    return chains, closes.pop()


def parity(strikes, call_mid, put_mid, spread, spot):
    """Weighted line C - P = D (F - K), refitted once without outliers. Returns F, D and the pair count."""
    y, w = call_mid - put_mid, 1 / spread
    keep = abs(strikes / spot - 1) < 0.35
    for _ in range(2):
        if keep.sum() < 5:
            return np.nan, np.nan, int(keep.sum())
        b, a = np.polyfit(strikes[keep] - spot, y[keep], 1, w=w[keep])
        e = abs(y - a - b * (strikes - spot))
        keep = keep & (e <= 4 * np.median(e[keep]) + 1e-9)
    return spot - a / b, -b, int(keep.sum())


def load_spx(path, day: str, ladder=LADDER, n_strikes=25, min_df_t=0.4) -> QuoteSet:
    chains, spot = read_chain(path, day)
    d0 = date.fromisoformat(day)
    pillars = []
    for (exp, settle), ch in chains.items():
        t = (date.fromisoformat(exp) - d0).days / 365 - (AM_SHIFT if settle == "AM" else 0)
        both = sorted(k for k, v in ch.items() if len(v) == 2)
        if t < 10 / 365 or len(both) < 8:
            continue
        k = np.array(both)
        c, p = (np.array([ch[x][s] for x in both]) for s in "cp")
        spread = (c[:, 1] - c[:, 0]) + (p[:, 1] - p[:, 0])
        f, df, n = parity(k, c.mean(axis=1), p.mean(axis=1), spread, spot)
        if n >= 8 and 0.5 < df < 1.03 and abs(f / spot - 1) < 0.3:
            pillars.append(dict(t=t, f=f, df=df, chain=ch, k=k, diff=c.mean(axis=1) - p.mean(axis=1), spread=spread))
    if not pillars:
        raise ChainError(f"{day}: no expiry passes put-call parity")
    pillars.sort(key=lambda x: x["t"])
    t_all = np.array([x["t"] for x in pillars])
    chosen = [pillars[i] for i in sorted({int(abs(t_all - x).argmin()) for x in ladder})]

    # The parity slope is too noisy to give a rate at short dates: use the first solid one.
    far = [x for x in chosen if x["t"] >= min_df_t]
    if not far:
        raise ChainError(f"{day}: no expiry beyond {min_df_t} year")
    r0 = -np.log(far[0]["df"]) / far[0]["t"]
    T, K, IV, HW, lf, ld, tt = [], [], [], [], [], [], []
    for x in chosen:
        t = x["t"]
        df = x["df"] if t >= min_df_t else np.exp(-r0 * t)
        near = abs(x["k"] / x["f"] - 1) < 0.1
        near = near if near.sum() >= 4 else np.ones(len(near), bool)
        f = np.average((x["k"] + x["diff"] / df)[near], weights=1 / x["spread"][near])
        rows = []
        for strike, v in x["chain"].items():
            call = strike >= f
            if ("c" if call else "p") not in v:
                continue
            z = np.log(strike / f)
            bid, ask = v["c" if call else "p"]
            iv = implied_vol(np.array([bid, 0.5 * (bid + ask), ask]) / (df * f), z, t, call=call)
            if np.all(np.isfinite(iv)):
                rows.append((strike, z, *iv))
        q = np.array(sorted(rows))
        if len(q) < 6:
            continue
        atm = np.interp(0, q[:, 1], q[:, 3])
        u = q[:, 1] / (atm * np.sqrt(t))
        moneyness = q[:, 0] / spot
        q = q[(u > -3.5) & (u < 2.2) & (moneyness > 0.4) & (moneyness < 1.6) & (q[:, 4] - q[:, 2] < 0.25 * q[:, 3])]
        if len(q) < 6:
            continue
        idx = sorted({int(abs(q[:, 1] - z).argmin()) for z in np.linspace(q[0, 1], q[-1, 1], n_strikes)})
        for strike, _, b, m, a in q[idx]:
            T.append(t), K.append(strike / spot), IV.append(m), HW.append((a - b) / 2)
        tt.append(t), lf.append(np.log(f / spot)), ld.append(np.log(df))
    return QuoteSet(f"SPX {day}", np.array(T), np.array(K), np.array(IV),
                    Curve(np.array(tt), np.array(lf), np.array(ld)), np.array(HW))
