import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autocall import heston  # noqa: E402
from autocall.data import load_sx5e  # noqa: E402
from autocall.surface import calibrate  # noqa: E402


@pytest.fixture(scope="session")
def quotes():
    return load_sx5e()


@pytest.fixture(scope="session")
def surface(quotes):
    return calibrate(quotes)


@pytest.fixture(scope="session")
def hest(quotes):
    return heston.calibrate(quotes)
