import pytest

from ranplan.campus import load_campus
from ranplan.generate import build_scenario


@pytest.fixture(scope="session")
def campus():
    return load_campus()


@pytest.fixture(scope="session")
def scenario():
    """A held-out scenario that carries both kinds of client restriction."""
    for seed in range(50):
        candidate = build_scenario("heldout", seed)
        if candidate.forbidden_sites and candidate.power_caps:
            return candidate
    raise AssertionError("no restricted scenario among the first 50 held-out seeds")
