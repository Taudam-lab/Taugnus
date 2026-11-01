"""Vérifie l'équilibre tapis ou fold à trois joueurs (nécessite `python nash_3max.py --build`)."""
import pytest

from equity import CLASSES
from nash_3max import CELLS_PATH, NODES, Game, load_cells, range_share, solve

pytestmark = pytest.mark.skipif(not CELLS_PATH.exists(), reason="données absentes : lancer nash_3max.py --build")


@pytest.fixture(scope="module")
def cells():
    return load_cells()


def test_close_to_equilibrium(cells):
    game = Game(*cells, 10)
    strat = solve(game, 800)
    assert game.exploitability(strat) < 0.01


def test_premium_hands_and_ordering(cells):
    game = Game(*cells, 10)
    strat = solve(game, 500)
    for hand in ("AA", "KK", "AKs"):
        for node in NODES:
            assert strat[node][CLASSES.index(hand)] > 0.99
    # plus on parle tard, plus on joue large ; plus il reste de joueurs à parler, plus on paie serré
    assert range_share(strat["a"]) < range_share(strat["s1"])
    assert range_share(strat["g3"]) < range_share(strat["g2"]) < range_share(strat["g1"])
