"""Vérifie la table d'équité contre des valeurs préflop bien connues."""
import numpy as np
import pytest

from equity import CLASSES, load_table

E, N = load_table()


def eq(a, b):
    return E[CLASSES.index(a), CLASSES.index(b)]


@pytest.mark.parametrize("a, b, expected", [
    ("AA", "KK", 0.82),    # la paire supérieure gagne environ 82 %
    ("AKs", "QQ", 0.46),   # « coin flip » défavorable à AK
    ("22", "AKo", 0.525),  # la petite paire est légère favorite
    ("72o", "AA", 0.12),
])
def test_known_equities(a, b, expected):
    assert eq(a, b) == pytest.approx(expected, abs=0.015)


def test_symmetry():
    assert np.allclose(E + E.T, 1.0, atol=1e-9)


def test_combo_counts():
    # 1326 combinaisons au total ; AA contre KK : 6 x 6 = 36 paires compatibles
    combos = np.array([6 if len(c) == 2 else 4 if c[2] == "s" else 12 for c in CLASSES])
    assert combos.sum() == 1326
    assert N[CLASSES.index("AA"), CLASSES.index("KK")] == 36
    assert N[CLASSES.index("AA"), CLASSES.index("AA")] == 6  # AsAh contre AdAc, etc.
