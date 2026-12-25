import pytest

from cube2 import BFSSolver


@pytest.fixture(scope="session")
def solver() -> BFSSolver:
    return BFSSolver()
