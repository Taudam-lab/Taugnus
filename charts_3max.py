"""Tables de ranges tapis ou fold à trois joueurs, pour plusieurs stacks.

Usage : python charts_3max.py [--stacks 3 5 8 10 12 15 20] [--iterations 2000]
Écrit output/3max_<décision>.csv (fréquence de jeu en % par main et par stack)
et output/3max_summary.txt (part des mains jouées, écart à l'équilibre, grilles 13x13).
"""
import argparse
import csv
from pathlib import Path

from equity import CLASSES
from nash_3max import NODES, TITLES, Game, format_grid, load_cells, range_share, solve

OUT = Path(__file__).parent / "output"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stacks", type=float, nargs="+", default=[3, 5, 8, 10, 12, 15, 20])
    parser.add_argument("--iterations", type=int, default=2000)
    args = parser.parse_args()
    w, eq = load_cells()
    results, gaps = {}, {}
    for s in args.stacks:
        game = Game(w, eq, s)
        results[s] = solve(game, args.iterations)
        gaps[s] = game.exploitability(results[s])
        print(f"{s:>5} grosses blindes : écart {gaps[s]:.4f}", flush=True)
        del game
    OUT.mkdir(exist_ok=True)
    for node in NODES:
        with open(OUT / f"3max_{node}.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["main"] + [f"{s:g}bb" for s in args.stacks])
            for k, c in enumerate(CLASSES):
                wr.writerow([c] + [int(round(results[s][node][k] * 100)) for s in args.stacks])
    lines = ["Part des mains jouées (en %) par décision et par stack :", ""]
    lines.append(f"{'décision':<62}" + "".join(f"{s:>7g}" for s in args.stacks))
    for node in NODES:
        lines.append(f"{TITLES[node]:<62}" + "".join(f"{range_share(results[s][node]) * 100:>7.0f}" for s in args.stacks))
    lines.append(f"{'écart à l équilibre (grosse blinde par coup)':<62}" + "".join(f"{gaps[s]:>7.4f}" for s in args.stacks))
    for s in args.stacks:
        for node in NODES:
            lines += ["", f"=== {s:g} grosses blindes - {TITLES[node]} (% de fréquence) ===", format_grid(results[s][node])]
    (OUT / "3max_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
