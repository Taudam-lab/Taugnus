"""Vérifie l'équilibre tapis ou fold en tête-à-tête."""
import pytest

from equity import CLASSES, load_table
from nash_hu import exploitability, range_share, solve

E, N = load_table()


@pytest.mark.parametrize("stack", [2, 5, 10, 15, 20])
def test_close_to_equilibrium(stack):
    p, q = solve(stack, E, N)
    assert exploitability(p, q, stack, E, N) < 0.01  # moins d'un centième de grosse blinde par main


def test_very_short_stack_pushes_almost_everything():
    p, _ = solve(1.0, E, N)
    assert range_share(p, N) > 0.95


def test_ranges_tighten_with_stack():
    p5, q5 = solve(5, E, N)
    p15, q15 = solve(15, E, N)
    assert range_share(p15, N) < range_share(p5, N)
    assert range_share(q15, N) < range_share(q5, N)


def test_premium_hands_always_played():
    for stack in (5, 15, 25):
        p, q = solve(stack, E, N)
        for hand in ("AA", "KK", "AKs"):
            assert p[CLASSES.index(hand)] > 0.99
            assert q[CLASSES.index(hand)] > 0.99
