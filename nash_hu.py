"""Équilibre de Nash tapis ou fold en tête-à-tête (en jetons, sans ICM).

Modèle : petite blinde (bouton) 0,5 grosse blinde, grosse blinde 1, stack effectif S grosses blindes.
La petite blinde pousse tapis ou se couche ; face au tapis, la grosse blinde paie ou se couche.
Gains nets de la petite blinde : fold -0,5 ; tapis non payé +1 ; tapis payé (2e - 1) x S.
Jeu à somme nulle : la grosse blinde gagne l'opposé.

Usage : python nash_hu.py 10      (affiche les ranges à 10 grosses blindes)
"""
import argparse

import numpy as np

from equity import CLASSES, load_table


def _sb_push_ev(q, stack, e, cond):
    """Espérance du tapis pour chaque classe de la petite blinde, face à la stratégie de call q."""
    return (cond * ((1 - q)[None, :] + q[None, :] * (2 * e - 1) * stack)).sum(axis=1)


def _bb_call_ev(p, stack, e, n):
    """Espérance du call pour chaque classe de la grosse blinde, face à la stratégie de tapis p."""
    w = n * p[:, None]
    total = w.sum(axis=0)
    ev = (w * (1 - 2 * e) * stack).sum(axis=0)
    return np.where(total > 0, ev / np.maximum(total, 1e-12), -np.inf)


def solve(stack, e, n, iterations=4000):
    """Jeu fictif (fictitious play) : converge vers l'équilibre dans un jeu à deux joueurs et somme nulle.

    Renvoie p (fréquence de tapis par classe) et q (fréquence de call par classe).
    """
    cond = n / n.sum(axis=1, keepdims=True)  # P(main de la grosse blinde | main de la petite blinde)
    p, q = np.ones(169), np.ones(169)
    for t in range(1, iterations + 1):
        br_p = (_sb_push_ev(q, stack, e, cond) > -0.5).astype(float)
        br_q = (_bb_call_ev(p, stack, e, n) > -1.0).astype(float)
        p += (br_p - p) / (t + 1)
        q += (br_q - q) / (t + 1)
    return p, q


def exploitability(p, q, stack, e, n):
    """Gain total, en grosses blindes par main, que chaque joueur obtiendrait en déviant au mieux.

    Vaut 0 à l'équilibre exact.
    """
    joint = n / n.sum()
    push_payoff = (1 - q)[None, :] + q[None, :] * (2 * e - 1) * stack       # gain de la petite blinde si tapis
    sb_push = (joint * push_payoff).sum(axis=1)                             # par classe de la petite blinde
    sb_fold = -0.5 * joint.sum(axis=1)
    value = (p * sb_push + (1 - p) * sb_fold).sum()
    sb_best = np.maximum(sb_push, sb_fold).sum()
    # côté grosse blinde : seules les mains où la petite blinde pousse comptent pour son choix
    pushed = joint * p[:, None]
    bb_call = -(pushed * (2 * e - 1) * stack).sum(axis=0)
    bb_fold = -(pushed * 1.0).sum(axis=0)
    bb_rest = (joint * (1 - p)[:, None] * 0.5).sum()                         # la petite blinde s'est couchée
    bb_value = (q * bb_call + (1 - q) * bb_fold).sum() + bb_rest
    bb_best = np.maximum(bb_call, bb_fold).sum() + bb_rest
    return (sb_best - value) + (bb_best - bb_value)


COMBOS = np.array([6 if len(c) == 2 else 4 if c[2] == "s" else 12 for c in CLASSES])


def range_share(freq, n=None):
    """Part des 1326 combinaisons jouées, selon les fréquences par classe."""
    return float((freq * COMBOS).sum() / 1326)


def format_grid(freq):
    lines = []
    for i in range(13):
        cells = []
        for j in range(13):
            k = i * 13 + j
            cells.append(f"{CLASSES[k]:>4}{int(round(freq[k] * 100)):>4}")
        lines.append(" ".join(cells))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Ranges de Nash tapis ou fold en tête-à-tête")
    parser.add_argument("stack", type=float, help="stack effectif en grosses blindes")
    parser.add_argument("--iterations", type=int, default=4000)
    args = parser.parse_args()
    e, n = load_table()
    p, q = solve(args.stack, e, n, args.iterations)
    print(f"Stack effectif : {args.stack} grosses blindes")
    print(f"Écart à l'équilibre : {exploitability(p, q, args.stack, e, n):.4f} grosse blinde par main\n")
    print(f"Petite blinde, % de tapis ({range_share(p, n):.0%} des mains) :")
    print(format_grid(p))
    print(f"\nGrosse blinde, % de call face au tapis ({range_share(q, n):.0%} des mains) :")
    print(format_grid(q))


if __name__ == "__main__":
    main()
