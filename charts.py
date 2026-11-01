"""Tableaux de seuils tapis ou fold en tête-à-tête, comme les tableaux de Nash du commerce.

Chaque case donne le stack maximal (en grosses blindes) jusqu'auquel la main pousse (ou paie).
« 25+ » : la main pousse encore à 25 grosses blindes ; « - » : jamais dans la plage testée.

Usage : python charts.py [--max 25] [--step 0.5]
Écrit output/hu_push.csv, output/hu_call.csv et output/hu_charts.txt.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from equity import CLASSES, load_table
from nash_hu import exploitability, solve

OUT = Path(__file__).parent / "output"


def thresholds(stacks, freqs):
    """Plus grand stack où la main est jouée au moins une fois sur deux."""
    played = freqs >= 0.5                      # (nb_stacks, 169)
    out = np.full(169, np.nan)
    for k in range(169):
        idx = np.nonzero(played[:, k])[0]
        if len(idx):
            out[k] = stacks[idx.max()]
    return out


def gapped_hands(stacks, freqs):
    """Mains dont les stacks joués ne forment pas une seule plage partant du plus petit stack.

    Renvoie {classe: [(début, fin), ...]}. Ces « trous » existent dans l'équilibre tapis ou fold
    (une main peut être rentable contre la range de call serrée d'un stack plus grand),
    mais peuvent aussi venir du bruit de la table d'équité sur des mains presque indifférentes.
    """
    played = freqs >= 0.5
    out = {}
    for k in range(169):
        runs, start = [], None
        for i, on in enumerate(played[:, k]):
            if on and start is None:
                start = i
            if not on and start is not None:
                runs.append((stacks[start], stacks[i - 1]))
                start = None
        if start is not None:
            runs.append((stacks[start], stacks[-1]))
        if len(runs) > 1 or (runs and runs[0][0] != stacks[0]):
            out[CLASSES[k]] = runs
    return out


def format_thresholds(values, top, gapped=()):
    lines = []
    for i in range(13):
        cells = []
        for j in range(13):
            v = values[i * 13 + j]
            label = "-" if np.isnan(v) else (f"{top:g}+" if v >= top else f"{v:g}")
            if CLASSES[i * 13 + j] in gapped:
                label += "*"
            cells.append(f"{CLASSES[i * 13 + j]:>4} {label:>6}")
        lines.append(" ".join(cells))
    if gapped:
        lines.append("* plages réelles (en grosses blindes) : " + " ; ".join(
            f"{c} " + ", ".join(f"{a:g}-{b:g}" if a != b else f"{a:g}" for a, b in runs)
            for c, runs in gapped.items()))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max", type=float, default=25.0)
    parser.add_argument("--step", type=float, default=0.5)
    args = parser.parse_args()
    e, n = load_table()
    stacks = np.round(np.arange(1.0, args.max + 1e-9, args.step), 2)
    push, call, gaps = [], [], []
    for s in stacks:
        p, q = solve(s, e, n)
        push.append(p)
        call.append(q)
        gaps.append(exploitability(p, q, s, e, n))
        print(f"{s:>5} grosses blindes : écart à l'équilibre {gaps[-1]:.4f}", flush=True)
    push, call = np.array(push), np.array(call)
    push_t, call_t = thresholds(stacks, push), thresholds(stacks, call)
    push_gaps, call_gaps = gapped_hands(stacks, push), gapped_hands(stacks, call)

    OUT.mkdir(exist_ok=True)
    for name, values in (("hu_push", push_t), ("hu_call", call_t)):
        with open(OUT / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["main", "stack_max"])
            for c, v in zip(CLASSES, values):
                w.writerow([c, "" if np.isnan(v) else v])
    text = (f"Tapis de la petite blinde (stack max, en grosses blindes) :\n"
            f"{format_thresholds(push_t, args.max, push_gaps)}\n\n"
            f"Call de la grosse blinde face au tapis (stack max) :\n"
            f"{format_thresholds(call_t, args.max, call_gaps)}\n\n"
            f"Écart à l'équilibre maximal sur la plage : {max(gaps):.4f} grosse blinde par main\n")
    (OUT / "hu_charts.txt").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
