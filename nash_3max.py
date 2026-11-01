"""Équilibre de Nash tapis ou fold à trois joueurs (en jetons, sans ICM).

Dans un Spin & Go le gagnant prend tout : la valeur d'un coup est donc le nombre de jetons gagnés,
ce qui justifie de ne pas modéliser l'ICM.

Modèle : bouton B (0), petite blinde S (0,5), grosse blinde G (1), stacks égaux de `stack` grosses blindes.
Chacun ne peut que pousser (tapis) ou se coucher ; face à un tapis, on paie ou on se couche.
Ordre de parole : B, puis S, puis G. Six décisions, chacune avec une fréquence par classe de main :

    a   B pousse
    s1  S pousse (B s'est couché)
    g1  G paie le tapis de S (B s'est couché)
    s2  S paie le tapis de B
    g2  G paie le tapis de B (S s'est couché)
    g3  G paie (B a poussé, S a payé : coup à trois)

Les gains dépendent des trois mains et du tableau. On tire pour chaque triplet de classes (b, s, g)
quelques coups complets, ce qui donne les équités moyennes de la cellule (à deux et à trois).
Le poids exact de chaque cellule (combinaisons de cartes compatibles) est calculé, pas tiré.

Usage :
    python nash_3max.py --build [--samples 2]    # une fois, quelques minutes (écrit data/cells_3max.npz)
    python nash_3max.py 10                       # ranges à 10 grosses blindes
"""
import argparse
import multiprocessing as mp
import random
import time
from pathlib import Path

import eval7
import numpy as np

from equity import CLASSES, RANKS, SUITS, class_combos

CELLS_PATH = Path(__file__).parent / "data" / "cells_3max.npz"
N = 169
DECK = [r + s for r in RANKS for s in SUITS]
CARD_INDEX = {c: i for i, c in enumerate(DECK)}
ALL_COMBOS = [(a, b) for i, a in enumerate(DECK) for b in DECK[i + 1:]]
COMBOS = np.array([6 if len(c) == 2 else 4 if c[2] == "s" else 12 for c in CLASSES])


def _mask(combo):
    return (1 << CARD_INDEX[combo[0]]) | (1 << CARD_INDEX[combo[1]])


# ---------------------------------------------------------------- poids exacts des cellules

def cell_weights():
    """Probabilité de chaque triplet de classes (b, s, g) : combinaisons compatibles / total."""
    masks = np.array([_mask(c) for c in ALL_COMBOS], dtype=np.int64)
    disjoint = ((masks[:, None] & masks[None, :]) == 0).astype(np.float32)
    class_of = {}
    for k, name in enumerate(CLASSES):
        for combo in class_combos(name):
            class_of[frozenset(combo)] = k
    member = np.zeros((len(ALL_COMBOS), N), dtype=np.float32)
    first = {}
    for idx, combo in enumerate(ALL_COMBOS):
        k = class_of[frozenset(combo)]
        member[idx, k] = 1.0
        first.setdefault(k, idx)
    w = np.zeros((N, N, N), dtype=np.float64)
    for b in range(N):
        row = disjoint[first[b]]                      # combos compatibles avec une main de la classe b
        a = disjoint * row[:, None] * row[None, :]    # (y, z) compatibles entre eux et avec x
        w[b] = COMBOS[b] * (member.T @ (a @ member))  # par symétrie des couleurs, toute main de b donne pareil
    return w / w.sum()


# ---------------------------------------------------------------- équités par cellule (Monte Carlo)

def _cell_worker(args):
    b, samples, seed = args
    rng = random.Random(seed)
    cards = [eval7.Card(c) for c in DECK]
    combos = [[(_mask(c), [cards[CARD_INDEX[c[0]]], cards[CARD_INDEX[c[1]]]], (CARD_INDEX[c[0]], CARD_INDEX[c[1]]))
               for c in class_combos(name)] for name in CLASSES]
    out = np.zeros((5, N, N))  # eBS, eBG, eSG, tB, tS  (sommes sur les tirages)
    for s in range(N):
        for g in range(N):
            done = 0
            for _ in range(400):
                if done == samples:
                    break
                mb, hb, ib = rng.choice(combos[b])
                ms, hs, is_ = rng.choice(combos[s])
                if mb & ms:
                    continue
                mg, hg, ig = rng.choice(combos[g])
                if (mb | ms) & mg or ms & mg:
                    continue
                used = mb | ms | mg
                board = []
                while len(board) < 5:
                    c = rng.randrange(52)
                    if not (used >> c) & 1:
                        used |= 1 << c
                        board.append(cards[c])
                vb, vs, vg = eval7.evaluate(hb + board), eval7.evaluate(hs + board), eval7.evaluate(hg + board)
                out[0, s, g] += 1.0 if vb > vs else 0.5 if vb == vs else 0.0
                out[1, s, g] += 1.0 if vb > vg else 0.5 if vb == vg else 0.0
                out[2, s, g] += 1.0 if vs > vg else 0.5 if vs == vg else 0.0
                best = max(vb, vs, vg)
                k = (vb == best) + (vs == best) + (vg == best)
                out[3, s, g] += (vb == best) / k
                out[4, s, g] += (vs == best) / k
                done += 1
            if done:
                out[:, s, g] /= done
    return b, out


def build_cells(samples=2, workers=None, seed=2026):
    start = time.time()
    w = cell_weights()
    print(f"Poids exacts calculés ({time.time() - start:.0f} s)", flush=True)
    eq = np.zeros((5, N, N, N), dtype=np.float32)
    tasks = [(b, samples, seed * 1000 + b) for b in range(N)]
    with mp.Pool(workers) as pool:
        for k, (b, out) in enumerate(pool.imap_unordered(_cell_worker, tasks), 1):
            eq[:, b] = out
            if k % 10 == 0:
                print(f"{k}/{N} classes du bouton ({time.time() - start:.0f} s)", flush=True)
    CELLS_PATH.parent.mkdir(exist_ok=True)
    np.savez_compressed(CELLS_PATH, W=w.astype(np.float32), eq=eq, samples=samples)
    print(f"Enregistré dans {CELLS_PATH} ({time.time() - start:.0f} s)")


def load_cells(path=CELLS_PATH):
    d = np.load(path)
    return d["W"], d["eq"]


# ---------------------------------------------------------------- solveur

class Game:
    """Tenseurs des cellules rangés selon la place du joueur qui décide (axe de sortie en premier)."""

    def __init__(self, w, eq, stack):
        self.stack = st = float(stack)
        e_bs, e_bg, e_sg, t_b, t_s = (eq[i] for i in range(5))
        base = {"W": lambda: w, "BS": lambda: w * e_bs, "BG": lambda: w * e_bg, "SG": lambda: w * e_sg,
                "tB": lambda: w * t_b, "tS": lambda: w * t_s, "tG": lambda: w * (1.0 - t_b - t_s)}
        f = np.float32

        def lay(name, order):
            return np.ascontiguousarray(base[name]().transpose(order))

        bsg, sbg, gbs = (0, 1, 2), (1, 0, 2), (2, 0, 1)
        W = {o: lay("W", o) for o in (bsg, sbg, gbs)}
        # chaque terme : (tenseur, vecteur de l'axe du milieu, vecteur de l'axe du fond)
        # les vecteurs sont désignés par une clé ; (clé, "1-") pour le complément
        self.terms = {
            "a": [
                (f(1.5) * W[bsg], ("s2", True), ("g2", True)),
                (f(0.5 + 2 * st) * lay("BG", bsg) - f(st) * W[bsg], ("s2", True), ("g2", False)),
                (f(2 * st + 1) * lay("BS", bsg) - f(st) * W[bsg], ("s2", False), ("g3", True)),
                (f(3 * st) * lay("tB", bsg) - f(st) * W[bsg], ("s2", False), ("g3", False)),
            ],
            "s1": [
                (W[sbg], ("a", True), ("g1", True)),
                (f(st) * (2 * lay("SG", sbg) - W[sbg]), ("a", True), ("g1", False)),
            ],
            "s2": [
                (f(2 * st + 1) * (W[sbg] - lay("BS", sbg)) - f(st) * W[sbg], ("a", False), ("g3", True)),
                (f(3 * st) * lay("tS", sbg) - f(st) * W[sbg], ("a", False), ("g3", False)),
            ],
            "g1": [(f(st) * (W[gbs] - 2 * lay("SG", gbs)), ("a", True), ("s1", False))],
            "g2": [(f(st + 0.5) * W[gbs] - f(2 * st + 0.5) * lay("BG", gbs), ("a", False), ("s2", True))],
            "g3": [(f(3 * st) * lay("tG", gbs) - f(st) * W[gbs], ("a", False), ("s2", False))],
        }
        # valeur du coup couché : -(mise perdue) x poids d'atteinte
        self.fold_cost = {"a": 0.0, "s1": 0.5, "s2": 0.5, "g1": 1.0, "g2": 1.0, "g3": 1.0}
        self.fold_terms = {
            "s1": (W[sbg], ("a", True), None),
            "s2": (W[sbg], ("a", False), None),
            "g1": (W[gbs], ("a", True), ("s1", False)),
            "g2": (W[gbs], ("a", False), ("s2", True)),
            "g3": (W[gbs], ("a", False), ("s2", False)),
        }

    @staticmethod
    def _vec(strat, spec):
        if spec is None:
            return np.ones(N, dtype=np.float32)
        key, complement = spec
        return (1.0 - strat[key]) if complement else strat[key]

    def _con(self, tensor, mid, last, strat):
        v_last = self._vec(strat, last)
        v_mid = self._vec(strat, mid)
        return (tensor.reshape(N * N, N) @ v_last).reshape(N, N) @ v_mid

    def values(self, strat, node):
        """(valeur du tapis/call, valeur du fold) par classe, pondérées par la probabilité d'atteinte."""
        push = sum(self._con(t, m, l, strat) for t, m, l in self.terms[node])
        if node == "a":
            return push, np.zeros(N, dtype=np.float32)
        t, m, l = self.fold_terms[node]
        return push, -self.fold_cost[node] * self._con(t, m, l, strat)

    def exploitability(self, strat):
        """Gain total, en grosses blindes par coup, que les trois joueurs obtiendraient en déviant au mieux."""
        total = 0.0
        for node in self.terms:
            push, fold = self.values(strat, node)
            p = strat[node]
            total += float((np.maximum(push, fold) - (p * push + (1 - p) * fold)).sum())
        return total


NODES = ("a", "s1", "s2", "g1", "g2", "g3")


def solve(game, iterations=3000, rng_seed=0):
    """Jeu fictif : chaque décision répond au mieux aux moyennes des autres.

    Renvoie un dict {décision: fréquence par classe}.
    """
    strat = {k: np.full(N, 0.5, dtype=np.float32) for k in NODES}
    for t in range(1, iterations + 1):
        best = {}
        for k in NODES:
            push, fold = game.values(strat, k)
            best[k] = (push > fold).astype(np.float32)
        for k in NODES:
            strat[k] += (best[k] - strat[k]) / (t + 1)
    return strat


def range_share(freq):
    return float((freq * COMBOS).sum() / 1326)


def format_grid(freq):
    rows = []
    for i in range(13):
        rows.append(" ".join(f"{CLASSES[i * 13 + j]:>4}{int(round(freq[i * 13 + j] * 100)):>4}" for j in range(13)))
    return "\n".join(rows)


TITLES = {
    "a": "Bouton : tapis",
    "s1": "Petite blinde : tapis (bouton couché)",
    "s2": "Petite blinde : call du tapis du bouton",
    "g1": "Grosse blinde : call du tapis de la petite blinde (bouton couché)",
    "g2": "Grosse blinde : call du tapis du bouton (petite blinde couchée)",
    "g3": "Grosse blinde : call du tapis du bouton avec la petite blinde qui a payé",
}


def main():
    parser = argparse.ArgumentParser(description="Ranges de Nash tapis ou fold à trois joueurs")
    parser.add_argument("stack", type=float, nargs="?", help="stack effectif en grosses blindes")
    parser.add_argument("--build", action="store_true", help="calcule les équités par cellule (une fois)")
    parser.add_argument("--samples", type=int, default=2, help="tirages par cellule (avec --build)")
    parser.add_argument("--iterations", type=int, default=3000)
    args = parser.parse_args()
    if args.build:
        build_cells(args.samples)
        return
    w, eq = load_cells()
    game = Game(w, eq, args.stack)
    strat = solve(game, args.iterations)
    print(f"Stack effectif : {args.stack} grosses blindes")
    print(f"Écart à l'équilibre : {game.exploitability(strat):.4f} grosse blinde par coup\n")
    for k in NODES:
        print(f"{TITLES[k]} ({range_share(strat[k]):.0%} des mains) :")
        print(format_grid(strat[k]))
        print()


if __name__ == "__main__":
    main()
