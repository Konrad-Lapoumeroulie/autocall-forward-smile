"""Rebuild data/*.csv from the QuantLib test-suite (modified BSD licence).

    python scripts/fetch_public_surfaces.py           # download and compare
    python scripts/fetch_public_surfaces.py --write   # download and overwrite

Only the standard library is used. The numbers are parsed from the C++ source,
never retyped.
"""
import argparse
import re
import sys
import urllib.request
from pathlib import Path

TAG = "v1.40"
BASE = f"https://raw.githubusercontent.com/lballabio/QuantLib/{TAG}/test-suite/"
DATA = Path(__file__).resolve().parents[1] / "data"
HEADER = "maturity_years,strike_over_spot,implied_vol\n"
NUM = r"[-+]?\d*\.?\d+"


def get(name: str) -> str:
    with urllib.request.urlopen(BASE + name, timeout=60) as r:
        return r.read().decode("utf-8")


def block(src: str, start: str) -> list[float]:
    """Numbers inside the brace block that follows ``start``."""
    i = src.index(start)
    i = src.index("=", i)
    return [float(x) for x in re.findall(NUM, src[i:src.index("};", i)])]


def sx5e() -> str:
    src = get("andreasenhugevolatilityinterpl.cpp")
    src = src[src.index("AndreasenHugeExampleData()"):]
    mats = block(src, "const Time maturityTimes[]")
    raw = block(src, "const Real raw[][13]")
    assert len(mats) == 12 and len(raw) % 13 == 0
    out = ["# Euro Stoxx 50 options, 1 March 2010. Andreasen & Huge (2010), 'Volatility Interpolation',\n",
           f"# as reproduced in QuantLib {TAG} test-suite/andreasenhugevolatilityinterpl.cpp\n", HEADER]
    for row in (raw[i:i + 13] for i in range(0, len(raw), 13)):
        out += [f"{t:g},{row[0]:g},{v:g}\n" for t, v in zip(mats, row[1:]) if v > 0]
    return "".join(out)


def dax() -> str:
    src = get("hestonmodel.cpp")
    src = src[src.index("getDAXCalibrationMarketData()"):]
    days, vols, strikes = (block(src, s) for s in ("Integer t[]", "Volatility v[]", "Real strike[]"))
    spot = float(re.search(r"SimpleQuote>\((" + NUM + r")\)", src).group(1))
    assert len(days) == 8 and len(strikes) == 13 and len(vols) == 104
    out = ["# DAX options, 5 July 2002, spot 4468.17. A. Sepp, 'Pricing European-Style Options under Jump\n",
           f"# Diffusion Processes', as reproduced in QuantLib {TAG} test-suite/hestonmodel.cpp\n", HEADER]
    for i, k in enumerate(strikes):
        out += [f"{d / 365:.6f},{k / spot:.6f},{vols[i * 8 + j]:g}\n" for j, d in enumerate(days)]
    return "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    write = ap.parse_args().write
    ok = True
    for name, build in (("sx5e_2010-03-01.csv", sx5e), ("dax_2002-07-05.csv", dax)):
        text, path = build(), DATA / name
        if write:
            path.write_text(text)
            print(f"{name}: written, {text.count(chr(10)) - 3} quotes")
        else:
            same = path.exists() and path.read_text() == text
            ok &= same
            print(f"{name}: {'identical to source' if same else 'DIFFERS from source'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
