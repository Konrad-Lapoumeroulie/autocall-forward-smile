"""Download the free S&P 500 options sample (250 MB) into data/private/, which git ignores.

Source: HistoricalData.net, https://historicaldata.net/samples.html
Licence: research and published results are allowed with credit. Do not share the file.
The address is read from the public samples page, where the terms are linked.
"""
import hashlib
import re
import sys
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urljoin

PAGE = "https://historicaldata.net/samples.html"
NAME = "us_options_sample_2022H2.zip"
SHA256 = "8b502cce5d47ab28168547d1b0a750a075204bda7d233bb2c4ddfff58c3f9ac5"      # file behind the README, 29 Dec 2026
DEST = Path(__file__).resolve().parents[1] / "data/private" / NAME


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=60)


def sample_url() -> str:
    with get(PAGE) as r:
        links = re.findall(r'href="([^"]+)"', r.read().decode("utf-8"))
    for x in links:
        if x.split("?")[0].endswith(NAME):
            return urljoin(PAGE, x)
    raise SystemExit(f"{NAME} is no longer listed on {PAGE}")


def check() -> None:
    """The vendor revises the sample: say so when it is not the file behind the published numbers."""
    h = hashlib.sha256()
    with DEST.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    print("same file as the published results" if h.hexdigest() == SHA256
          else "WARNING: the vendor's file has changed, results may differ slightly from the README")


def main() -> int:
    if DEST.exists():
        print(f"already there: {DEST}")
        check()
        return 0
    DEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = DEST.with_suffix(".part")
    print("downloading 250 MB from historicaldata.net ...")
    with get(sample_url()) as r, tmp.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if not zipfile.is_zipfile(tmp):
        print("the server did not return a zip file", file=sys.stderr)
        return 1
    tmp.replace(DEST)
    print(f"saved {DEST}")
    check()
    return 0


if __name__ == "__main__":
    sys.exit(main())
