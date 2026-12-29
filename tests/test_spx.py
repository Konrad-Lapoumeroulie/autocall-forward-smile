"""The reader is tested on a SYNTHETIC file in the archive's 34-column layout: known vols in, same vols out."""
import csv
import io
import zipfile
from datetime import date, timedelta

import numpy as np
import pytest

from autocall.black import black
from autocall.spx import ChainError, list_dates, load_spx
from autocall.surface import calibrate

COLS = ("contract,underlying,expiration,type,strike,style,quote_date,bid,bid_size,ask,ask_size,iv_surface,volume,"
        "open_interest,open,high,low,close,trade_vwap,transactions,multileg_volume,active_minutes,last_trade_date,"
        "underlying_close,settlement_time,iv_bid,iv_ask,iv,iv_flag,delta,gamma,theta,vega,rho").split(",")
SPOT, RATE, DIV, DAY = 4000.0, 0.035, 0.016, date(2022, 9, 1)


def rows_for(surface, closes=(SPOT,)):
    out = []
    for i, days in enumerate((15, 30, 61, 92, 183, 365, 548, 730, 1096, 1461, 1826)):
        t = days / 365 - 0.28 / 365
        F, D = SPOT * np.exp((RATE - DIV) * t), np.exp(-RATE * t)
        for K in np.arange(1600, 6001, 50.0):
            z = np.log(K / F)
            for ty in ("call", "put"):
                mid = D * F * float(black(z, surface.total_var(z, t), ty == "call"))
                r = dict.fromkeys(COLS, "")
                r.update(underlying="SPX", expiration=str(DAY + timedelta(days)), type=ty, strike=K, style="E",
                         quote_date=str(DAY), bid=mid * .995 - .02, ask=mid * 1.005 + .02,
                         underlying_close=closes[i % len(closes)], settlement_time="AM")
                out.append(r)
    out.append(dict.fromkeys(COLS, "") | dict(underlying="TSLA", quote_date=str(DAY), bid=1, ask=2, strike=5,
                                              type="call", expiration="2022-10-21", underlying_close=270))
    return out


def write(path, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, COLS)
    w.writeheader()
    w.writerows(rows)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("sample/options_2022-09-01.csv", buf.getvalue())
    return path


def test_round_trip(tmp_path, surface):
    q = load_spx(write(tmp_path / "a.zip", rows_for(surface)), "2022-09-01")
    assert list_dates(tmp_path / "a.zip") == ["2022-09-01"]
    assert np.allclose(q.curve.fwd(q.expiries), np.exp((RATE - DIV) * q.expiries), atol=2e-4)
    assert np.allclose(q.curve.df(q.expiries), np.exp(-RATE * q.expiries), atol=1e-3)
    assert np.max(abs(q.iv - surface.iv(q.k, q.maturity))) < 5e-4
    assert q.expiries[-1] == pytest.approx(5, abs=.01) and np.all(q.half_width > 0)
    s = calibrate(q)
    assert abs(float(s.iv(np.log(.6), 4.9) - surface.iv(np.log(.6), 4.9))) < 2e-3


def test_conflicting_closes_are_refused(tmp_path, surface):
    with pytest.raises(ChainError):
        load_spx(write(tmp_path / "b.zip", rows_for(surface, (SPOT, SPOT + 9))), "2022-09-01")


def test_missing_day(tmp_path, surface):
    with pytest.raises(ChainError):
        load_spx(write(tmp_path / "c.zip", rows_for(surface)), "2022-09-02")
