"""Tests, data download, study, figures and README tables, in one command:  python run_all.py

    --skip-tests   study only
    --quick        smaller Monte Carlo (numbers are then not the README's)
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    if not a.skip_tests:
        rc = subprocess.call([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT, env=env)
        if rc:
            return rc
    if subprocess.call([sys.executable, "scripts/get_data.py"], cwd=ROOT, env=env):
        return 1
    cmd = [sys.executable, "-W", "ignore::RuntimeWarning", "scripts/study.py"] + (["--quick"] if a.quick else [])
    rc = subprocess.call(cmd, cwd=ROOT, env=env)
    return rc or subprocess.call([sys.executable, "scripts/report.py"], cwd=ROOT, env=env)


if __name__ == "__main__":
    sys.exit(main())
