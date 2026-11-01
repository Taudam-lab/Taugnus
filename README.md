# Taugnus

Calcul de ranges préflop de Nash **tapis ou fold** pour le Spin & Go, en jetons (sans ICM).

Étape 1 (actuelle) : tête-à-tête. La petite blinde pousse ou se couche, la grosse blinde paie ou se couche.

## Installation

```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Utilisation

```
# 1. Table d'équité entre les 169 types de mains (une seule fois, quelques minutes)
.venv\Scripts\python equity.py

# 2. Ranges à un stack donné (en grosses blindes)
.venv\Scripts\python nash_hu.py 10

# 3. Tableaux de seuils de 1 à 25 grosses blindes (output/)
.venv\Scripts\python charts.py

# 4. Trois joueurs (bouton, petite blinde, grosse blinde)
.venv\Scripts\python nash_3max.py --build   # une fois, environ 1 minute
.venv\Scripts\python nash_3max.py 10 --iterations 8000

# Tests
.venv\Scripts\python -m pytest
```

## Limites

- Seulement deux actions : tapis ou fold, puis call ou fold. Pas de limp ni de petite relance :
  fiable sous 10-12 grosses blindes, une base seulement au-delà.
- `nash_3max.py` (étape 2, essai) : trois joueurs, stacks égaux, jetons. Dans un Spin & Go le gagnant
  prend tout, donc les jetons suffisent. Équités par triplet de classes avec 2 tirages Monte Carlo par cellule.
- Équilibre, pas exploitation : la stratégie résiste à un adversaire parfait mais ne profite pas de ses erreurs.
- Équité par type de main (Monte Carlo, 25 000 tirages par paire, environ 0,3 % d'erreur), moyennée sur les couleurs.
- Pas d'antes.
