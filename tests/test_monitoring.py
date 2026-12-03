import numpy as np

from helpers import psi


def test_psi_is_zero_for_the_same_data():
    x = np.random.default_rng(42).random(5000)
    assert psi(x, x) == 0


def test_psi_is_large_after_a_shift():
    rng = np.random.default_rng(42)
    x = rng.random(5000)
    assert psi(x, rng.random(5000)) < 0.1 < 0.25 < psi(x, x + 0.3)
