# distgraph

Combiner des distributions de probabilité (maximum, k-ième élément, somme, conditions…),
en reliant des blocs dans le navigateur ou en Python.

## Installer et lancer

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -e ".[dev]"
distgraph mon_projet.json
```

L'interface s'ouvre dans le navigateur. Le projet est enregistré dans le fichier à chaque
modification ; un nouveau projet démarre avec un exemple. Le serveur n'écoute que sur ta machine.

- Clic sur un bloc à gauche : l'ajouter. Tirer d'un rond à un bloc : relier. Clic sur un fil : débrancher.
- Molette : zoom. Glisser le fond : se déplacer. Suppr : supprimer. Ctrl+Z : annuler.

## En Python

```python
from distgraph import Graph, die, kth_largest, maximum, normal, prob

x, y = die(6), die(6)
z = x + maximum(x, y)            # le même x aux deux endroits
z.mean(), z.std(), z.quantile(0.95), z.exact
prob(z >= 10)

kth_largest(4, *[normal(0, 1) for _ in range(6)])   # 4e plus grand de 6
die(6).repeat(4, "sum_top", 3)                      # 4 dés, garder les 3 meilleurs

Graph.load("mon_projet.json")["Victoire"].mean()    # un bloc fait dans l'interface
```

`from_scipy(...)` accepte toute loi de `scipy.stats` ; `discrete({valeur: poids})` toute table.
Le bouton « Code Python » de l'interface écrit le script équivalent au graphe.

## Gaussiennes complexes et tirages

```python
from distgraph import complex_normal, sample

z = complex_normal(0, 1)              # CN(0, 1) : E|z|² = 1, soit 1/2 par partie
z.abs2().repeat(8, "kth_largest", 4)  # 4e plus grand |z|² parmi 8, calcul exact
z.sample(1000)                        # tableau numpy complexe
pts, gains = sample(1000, z, z.abs2(), seed=0)   # mêmes tirages pour les deux
```

`var` est la variance **totale** ; pour un écart-type s sur chaque partie, prends `var = 2 * s**2`.
Les complexes n'étant pas ordonnés, maximum et k-ième élément demandent d'abord `abs(z)`,
`z.abs2()`, `z.real()`, `z.imag()` ou `z.phase()` (bloc « Fonction »).
Dans l'interface, « Tirer des points » télécharge un CSV, pour un bloc ou pour tous à la fois.

## Tirage partagé ou nouveau tirage

- Un bloc branché à deux endroits garde **le même tirage** : `x - x` vaut toujours 0.
- « Nouveau tirage » (`x.fresh()`) en fait une copie indépendante, en retirant tout l'amont.
- « Répéter n fois » (`x.repeat(n, …)`) fait n nouveaux tirages, indépendants aussi de `x` lui-même.

## Exact ou simulé

Chaque résultat indique sa méthode (`.exact` en Python).

| Cas | Méthode |
|---|---|
| Lois discrètes, y compris avec tirages partagés | exact, par énumération |
| Max, min, k-ième élément de lois continues indépendantes | exact, par la répartition |
| Sommes de normales ; discrète + continue ; a·X + b ; exp, log, racine, carré, \|x\| | exact |
| Gaussienne complexe : sommes, module, module carré, parties ; phase si centrée | exact |
| Sommes de gamma ou d'exponentielles de même échelle, donc de \|z\|² centrés | exact |
| Autres sommes ou produits de continues, tirage continu partagé, `max(X, 0)` avec X continue | simulé, 200 000 tirages |
| Calcul discret trop gros | simulé |

« Exact » veut dire sans simulation, à la précision numérique près. Un moment qui n'existe pas
ou n'est pas fiable (queue très lourde) s'affiche « — » ; en simulation, ce cas n'est pas détecté.

## Organisation

- `engine.py` : variables aléatoires, calcul exact, simulation
- `laws.py` : représentation d'une loi, statistiques, données des graphiques
- `blocks.py` : catalogue des blocs ; une entrée ajoutée ici apparaît dans l'interface et l'export
- `graph.py` : fichier de projet, export Python
- `server.py`, `static/` : serveur local et interface, sans étape de compilation

Tests : `pytest`
