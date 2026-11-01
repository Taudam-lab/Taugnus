"""Table d'équité préflop entre les 169 types de mains (tapis préflop, tête-à-tête).

E[i, j] = équité moyenne de la classe i contre la classe j (victoire + moitié des égalités),
en moyenne sur les combinaisons de cartes compatibles.
N[i, j] = nombre de paires de combinaisons compatibles (sans carte en commun), utilisé pour
pondérer les ranges en tenant compte des cartes bloquées.

Usage : python equity.py [--samples 25000] [--workers 8]
"""
import argparse
import itertools
import multiprocessing as mp
import random
import time
from pathlib import Path

import eval7
import numpy as np

RANKS = "AKQJT98765432"
SUITS = "shdc"
TABLE_PATH = Path(__file__).parent / "data" / "equity_169.npz"


def class_name(i, j):
    """Grille 13x13 : diagonale = paires, au-dessus = assorties, en dessous = dépareillées."""
    if i == j:
        return RANKS[i] * 2
    if i < j:
        return RANKS[i] + RANKS[j] + "s"
    return RANKS[j] + RANKS[i] + "o"


CLASSES = [class_name(i, j) for i in range(13) for j in range(13)]


def class_combos(name):
    r1, r2 = name[0], name[1]
    if len(name) == 2:
        return [(r1 + a, r1 + b) for a, b in itertools.combinations(SUITS, 2)]
    if name[2] == "s":
        return [(r1 + s, r2 + s) for s in SUITS]
    return [(r1 + a, r2 + b) for a in SUITS for b in SUITS if a != b]


def compatible_counts():
    combos = [class_combos(c) for c in CLASSES]
    n = np.zeros((169, 169))
    for i, ci in enumerate(combos):
        for j, cj in enumerate(combos):
            n[i, j] = sum(1 for a in ci for b in cj if not set(a) & set(b))
    return n


def _pair_equity(args):
    i, j, samples, seed = args
    rng = random.Random(seed)
    deck = [r + s for r in RANKS for s in SUITS]
    card = {c: eval7.Card(c) for c in deck}
    pairs = []
    for a in class_combos(CLASSES[i]):
        for b in class_combos(CLASSES[j]):
            if set(a) & set(b):
                continue
            used = set(a) | set(b)
            pairs.append(([card[c] for c in a], [card[c] for c in b], [card[c] for c in deck if c not in used]))
    wins = 0.0
    for _ in range(samples):
        a, b, rest = pairs[rng.randrange(len(pairs))]
        board = rng.sample(rest, 5)
        va, vb = eval7.evaluate(a + board), eval7.evaluate(b + board)
        wins += 1.0 if va > vb else 0.5 if va == vb else 0.0
    return i, j, wins / samples


def build_table(samples=25000, workers=None, seed=2026):
    tasks = [(i, j, samples, seed * 100000 + i * 169 + j) for i in range(169) for j in range(i, 169)]
    e = np.full((169, 169), np.nan)
    start = time.time()
    with mp.Pool(workers) as pool:
        for k, (i, j, eq) in enumerate(pool.imap_unordered(_pair_equity, tasks, chunksize=40), 1):
            e[i, j], e[j, i] = eq, 1.0 - eq
            if k % 1000 == 0:
                print(f"{k}/{len(tasks)} paires ({time.time() - start:.0f} s)", flush=True)
    for i in range(169):  # contre la même classe, l'équité vaut 0,5 par symétrie
        e[i, i] = 0.5
    return e


def load_table(path=TABLE_PATH):
    d = np.load(path)
    return d["E"], d["N"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=25000, help="tirages par paire de classes")
    parser.add_argument("--workers", type=int, default=None, help="processus (défaut : tous les cœurs)")
    args = parser.parse_args()
    start = time.time()
    e = build_table(args.samples, args.workers)
    n = compatible_counts()
    TABLE_PATH.parent.mkdir(exist_ok=True)
    np.savez_compressed(TABLE_PATH, E=e, N=n, classes=np.array(CLASSES), samples=args.samples)
    print(f"Table enregistrée dans {TABLE_PATH} ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
