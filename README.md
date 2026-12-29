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

- Clic sur un bloc à gauche : l'ajouter au centre. Le glisser vers le graphe : le poser où tu veux.
- Toutes les lois sont dans le bloc « Variable aléatoire » : choisis-la dans la liste en haut du bloc. En changer garde les fils.
- Tirer d'un rond à un bloc : relier. Clic sur un fil : débrancher.
- Molette : zoom. Glisser le fond : se déplacer. Suppr, ou clic molette sur un bloc : supprimer. Ctrl+Z : annuler.
- Plusieurs blocs à la fois : Maj + glisser sur le fond trace un rectangle (ou bouton « Sélectionner », aussi sur téléphone). Glisser
  l'un des blocs choisis les déplace tous ; le bandeau les réunit, les duplique ou les supprime. Ctrl+A : tout choisir. Échap : terminer.
- Ruban (grand écran) : quatre thèmes, des groupes d'icônes, et un menu ▾ par groupe avec tous ses blocs. Cliquer ajoute le bloc, glisser le
  pose où tu veux. Un double-clic sur le fond ouvre une petite fenêtre avec tous les blocs, et une recherche.
- Clic molette sur un onglet : le fermer (« Le rouvrir » reste proposé).
- Clic sur une entrée ou une sortie, puis sur un bloc du ruban : le nouveau bloc se pose à côté, déjà relié.
- Exercices (Apprendre) : « Premiers pas » guide geste par geste ; puis des questions du collège à l'expert, un onglet vide pour chacune, une réponse vérifiée. Voir `METHODE_TEST.md`.
- Titre d'un bloc : tirer pour le déplacer, double-clic pour le renommer (au doigt : toucher le titre du bloc déjà choisi).
- Un événement (« Comparer », « Et, ou »…) affiche sa probabilité : 8,3 %, ou 8,3 × 10⁻³ en dessous de 1 %.
- Onglets : chaque onglet est un cas à part, avec ses blocs, ses variables et son propre « Annuler ». Cliquer sur l'onglet affiché le renomme.
  « Copier » puis « Coller » marche d'un onglet à l'autre ; une variable du même nom garde la valeur de l'onglet où l'on colle.
- Sur téléphone : touche deux fois le fond, ou « + Bloc », pour ouvrir les blocs. Touche un bloc : « + » de chaque côté en ajoute un déjà relié, « Résultat » ouvre son détail. Le reste est derrière ☰.
- « Concis » (en bas sur téléphone, dans le ruban sur ordinateur) ne laisse sur chaque bloc que son nom, son type (réel ou complexe) et l'essentiel : la formule quand elle existe, et le chiffre pour une probabilité ou un seuil. Il est allumé d'office sur téléphone. Touche un bloc pour l'ouvrir en entier ; le choix est gardé.
- Au doigt : pincer pour zoomer ; toucher une sortie, puis
  une entrée, pour relier.
- Ctrl+C puis Ctrl+V : dupliquer le bloc sélectionné, avec ses réglages mais sans ses fils.

## Version site web

Le même outil existe sans installation : Python y tourne dans le navigateur (Pyodide), aucun calcul
ni projet n'est envoyé à un serveur. La première visite télécharge environ 30 Mo.
Le projet est gardé dans le navigateur ; « Télécharger » et « Ouvrir » l'échangent avec la version locale.

Pour publier : **Settings > Pages > Source > GitHub Actions**, puis **Actions > Tests et site web >
Run workflow**. Ensuite, chaque modification de `main` met le site à jour si les tests passent.
Pour l'essayer sur ta machine : `python tools/build_site.py && python -m http.server -d _site`.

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
Le bouton « Exporter », puis « Code Python », écrit le script équivalent au graphe.

## Lois de probabilité

### Lire un bloc

Chaque bloc indique ce qu'il représente, le nom et le type de ses entrées et sorties, et la formule
analytique quand le calcul est exact (détail à droite ; `x.formula()` la rend en LaTeX).
L'espérance est donnée avec sa formule et sa valeur (`x.mean()`, `x.mean_formula()`) ; en simulation,
seule la valeur est connue, avec son erreur type.
Couleurs des ports et des fils, comme dans GNU Radio : complexe en bleu, réel en orange.
La forme du port dit la nature de la loi : **carré**, discrète (des valeurs séparées : dé, Poisson, un nombre fixe) ; **rond**,
continue ; à moitié arrondi, **mixte** : une part continue et des valeurs précises de probabilité non nulle, comme max(X, 0).

### Gaussiennes complexes et tirages

```python
from distgraph import complex_normal, sample

z = complex_normal(0, 1)              # CN(0, 1) : E|z|² = 1, soit 1/2 par partie
z.abs2().repeat(8, "kth_largest", 4)  # 4e plus grand |z|² parmi 8, calcul exact
z.sample(1000)                        # tableau numpy complexe
pts, gains = sample(1000, z, z.abs2(), seed=0)   # mêmes tirages pour les deux
```

`var` est la variance **totale** ; pour un écart-type s sur chaque partie, prends `var = 2 * s**2`.
Les complexes n'étant pas ordonnés, maximum et k-ième élément demandent d'abord `abs(z)`,
`z.abs2()`, `z.real()`, `z.imag()` ou `z.phase()` (bloc « Fonction d'une variable f(X) »).
Dans l'interface, « Tirer des points » télécharge un CSV, pour un bloc ou pour tous à la fois.

### Module constant

```python
from distgraph import constant_modulus

s = constant_modulus(2)                  # 2·exp(iθ), θ uniforme sur le cercle
q = constant_modulus(1, phases=4)        # QPSK : 4 phases équiprobables, 2πk/4
v = constant_modulus(1, dim=64)          # 64 composantes de phases indépendantes
```

Dans l'interface : bloc « Variable aléatoire », loi « Module constant ». Multiplié par une gaussienne complexe centrée
indépendante, le résultat est exact : c'est encore une gaussienne complexe.

### Lois à queues épaisses et lois radar

Le bloc « Variable aléatoire » (et Python : `student`, `weibull`, `rayleigh`, `rice`, `nakagami`, `k_law`) propose aussi :

- **Student** : des valeurs extrêmes plus fréquentes que la gaussienne. Variance infinie jusqu'à 2 degrés, moyenne non définie jusqu'à 1.
- **Weibull** : durées de vie, vent, fouillis de mer.
- **Rayleigh** et **Rice** : module d'un bruit gaussien complexe, seul ou avec un signal d'amplitude fixe.
- **Nakagami** : amplitude reçue après évanouissements.
- **Loi K** : amplitude d'un fouillis dont la puissance fluctue.

Les lois **géométrique** (essais jusqu'au premier succès), **hypergéométrique** (tirage sans remise) et **khi-deux** sont aussi
des blocs. En Python : `from_scipy(stats.geom(p))`, `from_scipy(stats.hypergeom(lot, bons, tirages))` et `gamma(k / 2, 2)`.

Rayleigh, Rice, Nakagami et K sont des amplitudes : pour une puissance, ajoute « module carré ». L'import de mesures essaie aussi Student, Weibull et Rayleigh.

### Vecteurs de composantes indépendantes

```python
x = exponential(2).vector(64)            # 64 tirages indépendants, sans matrice
x.reduce("kth_largest", 4)               # 4e plus grand : exact
```

Dans l'interface : bouton « vecteur », puis réglage « dim », du bloc « Variable aléatoire », pour toute loi. Les opérations composante
par composante entre de tels vecteurs, comme signal + bruit, gardent des résumés exacts.

### Vecteurs corrélés

```python
import numpy as np
from distgraph import complex_normal_vector, load_matrix, normal_vector

C = load_matrix("covariance.csv")        # ou .npy, ou directement un tableau numpy
z = complex_normal_vector(0, C)          # C = E[(z - μ)(z - μ)ᴴ]
z.abs2().reduce("kth_largest", 4)        # 4e plus grande puissance parmi les composantes
z[0] - 2 * z[1]                          # combinaison linéaire : exacte
z.sample(1000)                           # tableau (1000, nombre de composantes)
```

Dans l'interface, un vecteur passe sur **un seul fil** (épais), jusqu'à 256 composantes. Les
opérations s'appliquent à chaque composante ; « Statistique d'un vecteur » les combine, ou
en extrait un avec le choix « élément i » (numéroté à partir de 1, contre 0 en Python).
Le bloc « Vecteur aléatoire » réunit plusieurs lois, différentes ou non, en un vecteur : un élément par fil (`vector_of(x, y, z)` en Python).
La covariance se saisit à la main (jusqu'à 12 × 12) ou s'importe en CSV ou `.npy`. Fichiers CSV :
virgule, point-virgule, tabulation ou espaces ; complexes écrits `0.5+0.2i` ou `0.5+0.2j`.
Pendant les modifications, un brouillon à 20 000 tirages s'affiche avant le calcul complet.

## Opérations sur les variables

### Tirage partagé ou nouveau tirage

- Un bloc branché à deux endroits garde **le même tirage** : `x - x` vaut toujours 0.
- « Copie indépendante de X » (`x.fresh()`) en fait une copie indépendante, en retirant tout l'amont.
- « Échantillon de n tirages » (`x.repeat(n, …)`) fait n nouveaux tirages, indépendants aussi de `x` lui-même.

### Variables littérales

```python
from distgraph import complex_normal, variable

sigma = variable("sigma", 2)
y = complex_normal(0, sigma**2).abs2()
y.mean()                 # 4.0 : les calculs utilisent la valeur
y.literal_formula()      # E[X] = σ², en LaTeX
```

Dans l'interface, « Variables » (en haut à gauche) les définit ; tout paramètre numérique accepte
alors une expression, `sigma^2` ou `2*n+1`. La formule littérale existe pour les gaussiennes, le module
constant avec ou sans bruit, les modules et modules carrés, leurs sommes et le k-ième parmi n ; ailleurs,
seule la formule chiffrée s'affiche. Elle est recoupée avec le calcul numérique avant d'être montrée.

### Comment un bloc est fait

Un 🧩 marque les blocs qui ne sont pas des briques de base. Le toucher ouvre un onglet avec le bloc, le même calcul refait avec des blocs
plus simples, et un Scope qui superpose les deux. Quand aucun petit montage n'existe (file d'attente, copule…), une phrase dit ce que le
bloc calcule. Les constructions sont dans `recipes.py` ; un test vérifie que chacune redonne la même loi.

### Espérance en fonction des variables

Quand un réglage utilise une variable, l'espérance s'écrit avec elle : `𝔼 = a² + b`, puis sa valeur du moment. C'est possible
même pour un bloc simulé : une somme ou un produit indépendant n'a pas besoin de la loi du résultat. Chaque formule est
comparée au calcul numérique avant d'être montrée. Sans forme simple, le panneau de droite le dit. Voir `expected.py`.

## Conditionnement et dépendance

### Probabilités conditionnelles

```python
from distgraph import given

given(x, x > 2)                  # loi de x sachant x > 2
given(cible, alarme).mean()      # P(cible | alarme)
given(x, (x + y).eq(3))          # gaussiennes : x sachant x + y = 3
```

Le bloc « Loi conditionnelle à un seuil » pose la condition lui-même : X (ou Y, si tu le branches) supérieur, inférieur ou égal à un
seuil. Sa deuxième sortie est la condition, à brancher sur « Valeur selon un événement » : c'est le même tirage.

Bloc « Loi conditionnelle X | C » : la condition vient d'un autre bloc. Si elle n'a aucun lien avec X, le bloc le dit. Le résultat est un **nouveau tirage**, indépendant de `x`. Pour « et », multiplie les
conditions ; pour « ou », prends leur maximum. Exact si `x` est discrète, si la condition ne porte que sur `x`,
pour une égalité entre gaussiennes, ou si `x` et la condition ne partagent qu'une variable continue (`x > y`, `x + y > 2`) ; sinon simulé, en ne gardant que les tirages où la condition est vraie.
« Valeur selon un événement » fait l'inverse : il construit Y à partir de sa loi sachant X.

### Deux variables ensemble

Le bloc « Loi jointe de X et Y » (`dependence(x, y)` en Python) regarde X et Y sur les mêmes tirages : nuage des couples,
Y moyen selon X, corrélation, corrélation des rangs, et part de Y expliquée par X, qui voit aussi les liens qui ne sont pas des
droites (X et X² : corrélation nulle, mais Y entièrement expliqué). Les mesures sont exactes pour deux variables
sans tirage commun et pour des combinaisons de gaussiennes ; sinon elles sont simulées. D'une entrée complexe, on regarde le module
ou une des deux parties.

## Comparaison de lois, tests et décision

### Comparer deux lois

Cinq blocs prennent deux entrées A et B, et ne regardent que leurs lois. Chacun sort un nombre, réutilisable ailleurs.

| Bloc | En Python | Ce qu'il donne |
|---|---|---|
| Écart entre lois | `law_distance(a, b, "ks")` | Kolmogorov (`ks`), variation totale (`tv`), Wasserstein (`w1`) ou Kullback-Leibler (`kl`, en nats) |
| Séparabilité (ROC) | `roc_area(a, b)` | aire sous la courbe ROC, meilleur seuil |
| Quantiles contre quantiles | `quantile_match(a, b)` | corrélation des quantiles, pente, décalage |
| Rapport de vraisemblance (Bayes) | `likely_first(a, b, x)` | probabilité que x vienne de A |
| Test sur échantillons | `test_power(a, b, n)` | puissance du test, nombre de mesures nécessaire |

A et B peuvent être **complexes** toutes les deux. L'écart de Kolmogorov et de Wasserstein se mesure alors dans la direction
du plan où elles diffèrent le plus, la courbe ROC est celle de la meilleure règle possible, les quantiles sont ceux des
modules (ou d'une des deux parties), et Student devient le test de Hotelling. Le calcul reste exact entre gaussiennes
complexes, et entre lois invariantes par rotation (bruit, signal de module constant) ; sinon il est simulé.

Le calcul est exact quand les deux lois le sont. `method="simulation"` (réglage « Calcul ») force les tirages, pour vérifier.
Le test sur échantillons n'a de forme exacte qu'avec Student entre deux normales de même écart-type ; sinon il est simulé.

### Apprentissage sur des données

Onglet « Données » : colle un tableau ou importe un fichier (CSV, Excel) dans « Tableau de données », puis branche-le.
Chaque bloc donne une loi, qui se branche ensuite sur « Comparer A et B » ou une formule.

| Bloc | En Python | Ce qu'il donne |
|---|---|---|
| Tableau de données | `t = data_table(texte)` | une ligne au hasard, un élément par colonne |
| Régression linéaire | `linear_fit(t, "Prix", "Surface", [90])` | loi de Student d'une nouvelle valeur (`give="mean"` : de la moyenne) |
| Régression logistique | `logistic_fit(t, "Vendu vite", "Surface", [40])` | 0 ou 1, avec la probabilité prévue |
| Classement bayésien naïf | `bayes_class(t, "Vendu vite", "Surface", [40])` | 0 ou 1, selon les indices supposés indépendants |
| Groupes cachés | `hidden_groups(t, "Prix")` | mélange de lois normales (EM, nombre de groupes choisi par le BIC) |
| Marge d'erreur (bootstrap) | `bootstrap(t, "Prix", "median")` | loi de la moyenne, de la médiane, de l'écart-type ou de la corrélation ; simulée |
| Qualité d'un modèle | `model_quality(t, "Prix")` | erreur sur des lignes jamais vues (5 groupes), courbe ROC, justesse des probabilités |

Au plus 5 000 lignes et 30 colonnes. Une ligne avec une case vide est ignorée, et le bloc le dit.

### Limites

| Quoi | Au plus |
|---|---|
| Tirages d'une simulation | 200 000 au départ, réglable de 10 000 à 2 millions ; réduit si le projet est lourd (200 millions de tirages élémentaires, 25 millions de valeurs gardées) |
| « Tirer des points » | 5 millions de valeurs dans le fichier |
| Échantillon de n tirages | n = 100 000 |
| Dimension d'un vecteur | 256 ; 1 024 pour un vecteur réuni à partir de plusieurs lois ; matrice saisie à la main : 12 × 12 |
| Loi discrète | 50 000 valeurs possibles pour rester exacte |
| Tableau de données | 5 000 lignes, 30 colonnes, 12 mots différents par colonne |
| Mesures importées pour trouver une loi | 200 000 par colonne |
| Blocs d'un projet, blocs composés dépliés | 2 000 |
| « D'où vient-elle ? », planning | 60 sources, 60 tâches |
| Marche, chaîne de Markov | 256 pas ; 30 états |
| Test sur échantillons, impulsions radar, quantification | 2 000 mesures, 256 impulsions, 16 bits |

### Seuil calculé

```python
from distgraph import threshold, prob

t = normal(0, 1).repeat(16, "max")      # n'importe quelle statistique
s = threshold(t, 1e-3)                  # P(t > s) = 0,001
prob(normal(2, 1) > s)                  # probabilité de dépasser ce seuil
threshold(t, 0.05, "below")             # P(t < s) = 0,05
```

Bloc « Quantile (calculer un seuil) » : `s` est un nombre, à brancher où tu veux, en général sur « Comparer A et B ». Avec des variables,
la formule de `s` s'affiche pour les lois gaussiennes, gamma, Rayleigh, Rice, uniformes, log-normales et
en dB, ainsi que pour le maximum, le minimum et le k-ième de n tirages de ces lois. Le seuil est simulé quand la
loi de X l'est. Si X est discrète, la probabilité obtenue peut être plus petite que celle demandée.

### Test de détection à fausse alarme fixée

```python
from distgraph import constant_modulus, detect

bruit = complex_normal(0, sigma**2)
recu = constant_modulus(variable("A", 5)) + bruit
d = detect(bruit.abs2(), recu.abs2(), pfa=1e-3)     # H0, H1
d.mean()                 # probabilité de détection
```

Le seuil est réglé sur la loi de H0, puis appliqué à H1. Le bloc « Test de détection (Pfa, Pd) » affiche Pd, le
seuil et la courbe COR ; l'exemple « Détecter un signal dans le bruit » charge un montage complet. Pour cumuler
K observations, place « Échantillon de n tirages » (somme) devant chaque entrée. Avec un H0 simulé, la fausse
alarme ne peut pas descendre sous 1e-4 pour 200 000 tirages.

### Trouver une variable, par exemple le SNR

```python
g = Graph.load("projet.json")
g.solve("Détection", "snr", 0.9)        # valeur de snr pour laquelle Pd = 0,9
```

Dans l'interface : « Trouver un réglage », dans le détail d'un bloc. Toute variable convient (SNR, amplitude,
nombre d'éléments…), et la cible est l'espérance du bloc, donc Pd pour un test. La recherche part de la valeur
actuelle et rend la solution la plus proche ; la formule s'affiche quand l'équation a une forme close.
Pour un SNR en dB, crée `snr` et écris l'amplitude `sigma*10^(snr/20)`.

## Signal et transmission

### Saturation et quantification

Le bloc du même nom, ou `x.convert(A, bits)` en Python, fait ce que fait un convertisseur analogique-numérique : bloquer la valeur
entre −A et A, puis l'arrondir au milieu d'une des 2^bits tranches. Sans `bits`, il sature seulement. Un complexe est converti partie
par partie. La loi quantifiée d'une loi réelle exacte est exacte. Le panneau donne la part saturée, l'erreur efficace, le rapport
signal sur erreur et la pleine échelle qui le rend le meilleur.

### Décibels

`x.db()` vaut 10·log₁₀(x), pour une puissance ; `x.db("amplitude")` vaut 20·log₁₀|x| et accepte un complexe
(bloc « Décibels »). La moyenne des dB n'est pas la moyenne convertie en dB : pour une puissance
exponentielle, elle est 2,51 dB plus bas. Pour convertir une moyenne, écris `constant(x.mean()).db()`.

## Calcul exact et simulation

### Exact ou simulé

Chaque résultat indique sa méthode (`.exact` en Python).

| Cas | Méthode |
|---|---|
| Lois discrètes, y compris avec tirages partagés | exact, par énumération |
| Max, min, k-ième élément de lois continues indépendantes | exact, par la répartition |
| Toute combinaison linéaire de gaussiennes, même corrélées ou à tirage partagé | exact |
| Composante d'un vecteur gaussien, ou fonction de cette composante | exact |
| Max, k-ième élément d'un vecteur : composantes indépendantes / corrélées | exact / simulé |
| Sommes de normales ; discrète + continue ; a·X + b ; exp, log, racine, carré, \|x\| | exact |
| Gaussienne complexe : sommes, module, module carré, parties ; phase si centrée | exact |
| Module constant + bruit gaussien complexe centré : module, module carré, sommes de modules carrés | exact |
| Sommes de gamma ou d'exponentielles de même échelle, donc de \|z\|² centrés | exact |
| Sommes et différences d'uniformes, d'exponentielles et de gamma de forme 1 à 3, comparaison de deux d'entre elles ; produits d'uniformes positives | exact, par une règle apprise (voir plus bas), sinon par une intégrale |
| Somme, produit ou quotient de deux lois continues indépendantes ; `given` quand X et la condition ne partagent qu'une variable continue | exact, par une intégrale calculée numériquement (`pivot.py`) ; simulé si elle n'est pas assez précise |
| Tirage continu partagé hors combinaison de gaussiennes, `max(X, 0)` avec X continue | simulé, 200 000 tirages (moins pour les grands vecteurs) |
| Calcul discret trop gros | simulé |

« Exact » veut dire sans simulation, à la précision numérique près. Un moment qui n'existe pas
ou n'est pas fiable (queue très lourde) s'affiche « — » ; en simulation, ce cas n'est pas détecté.

### SymPy : calcul développé et règles apprises

Le bouton **Développer le calcul** d'un bloc (`.derivation()` en Python) montre les étapes : lois de
départ, convolution, changement de variable, intégrales, densité, espérance et variance. Le résultat
est comparé à celui du moteur ; en cas de désaccord, rien n'est affiché.

Quand un bloc additionne ou multiplie des lois sans formule connue, SymPy cherche la
répartition **avec des lettres à la place des nombres**. La formule est comparée à une simulation,
puis gardée avec ses conditions de validité (l'ordre des paramètres). Le moteur la réutilise ensuite
sans SymPy, seulement pour des entrées indépendantes. `regles.json` contient les formes courantes ;
lancée depuis ce dépôt git, l'application y ajoute les nouvelles (sinon dans `~/.distgraph/regles.json`).
Pour les retrouver sur le site, il suffit de les pousser sur `main` :

```
git add src/distgraph/regles.json
git commit -m "Ajoute des règles apprises"
git pull --rebase
git push
```

Les tests vérifient chaque règle avant la mise en ligne. Sur le site web, un bouton lance la recherche
et la règle dure le temps de la visite.

Au plus 4 paramètres par règle. Sans forme simple (produit d'exponentielles, par exemple), le bloc garde son intégrale.

## Utiliser l'interface

### Blocs de métier

Chacun affiche, sous son résultat, un petit rapport : chiffres clés, courbe, tableau et une phrase pour les lire.

Dans la colonne de gauche, les blocs sont rangés par chapitres d'un cours de probabilités et statistiques :

| Chapitre | Blocs de métier |
|---|---|
| Opérations sur les variables | **Formule libre** (`A*B/(R*T)`, avec les lettres des fils et tes variables), **Fonction donnée par points** (ton calcul, point par point) |
| Événements et conditionnement | **Union, intersection (et, ou)** : toutes, au moins une, aucune, ou au moins k conditions vraies |
| Dépendance et corrélation | **Copule** : lois quelconques tirées ensemble (copules gaussienne, de Student, de Clayton et de Gumbel) |
| Tests et décision | **Test séquentiel**, **Quantité optimale à prévoir** et **Décision à coût minimal**, quand se tromper coûte plus cher dans un sens |
| Estimation et inférence | **Inférence bayésienne**, **Intervalle de confiance**, **Région de confiance**, **Calibration des prévisions** |
| Processus stochastiques | **Marche aléatoire ou AR(1)**, **Chaîne de Markov**, **File d'attente** |
| Valeurs extrêmes | **Probabilité d'événement rare**, **Période de retour** |
| Fiabilité et risque | **Capabilité** (Cp, Cpk), **Résistance et contrainte** (β), **Fiabilité d'un système**, **Disponibilité**, **Essais accélérés**, **Somme aléatoire**, **Moyenne des pires cas**, **Planning d'un projet** |
| Signal et transmission | **Écho radar** (Swerling 0 à 4, impulsions cumulées), **Détection CFAR**, **Taux d'erreur symbole** |

Trois lois de plus dans « Variable aléatoire » : **Valeurs extrêmes** (GEV), **Avis d'expert** (trois valeurs) et **Densité dessinée** au doigt.

Hypothèses à connaître :

- File d'attente : arrivées et services indépendants, premier arrivé premier servi, régime établi. Simulée.
- Pannes et réparations : machines indépendantes, autant de réparateurs que de pannes.
- Événement très rare : simulation par paliers puis tirages concentrés sur l'événement ; la précision affichée est mesurée.
- CFAR : bruit gaussien identique dans toutes les cases, sans autre cible.
- Essais accélérés : même loi de Weibull à tous les niveaux, loi d'Arrhenius ou puissance inverse.
- Planning : durées PERT indépendantes ; « après » donne les noms des tâches à finir avant.

En Python, `with_function(x, f)` applique ta propre fonction à une variable, et `interpolate(x, points)` une table de résultats.

Les simulations répartissent leurs tirages par tranches (échantillonnage stratifié) : pour une somme ou une formule régulière, l'erreur
est souvent dix fois plus petite qu'avec le même nombre de tirages libres. L'erreur affichée est mesurée, pas supposée.

### Un exemple pour chaque bloc

Choisis un bloc : le « ? » de son en-tête ouvre, dans un nouvel onglet, un exemple qui l'utilise. Ton projet ne change pas. « Voir le code Python » donne le même calcul en Python. Un test vérifie que chaque bloc a son exemple.

### Assistant : créer des blocs en parlant

Le bouton **Assistant** ouvre une conversation, à la voix ou au clavier : « lance 4 dés, garde les 3 meilleurs, et
regarde si ça dépasse 12 ». Un petit modèle d'IA (Qwen3.5, par WebLLM) crée, règle et relie les blocs ;
« Annuler » défait toute son action.

- Le modèle tourne **dans la page**, sur la carte graphique : pas de serveur, pas de clé, rien à payer. Deux
  tailles au choix, téléchargées une fois sur demande puis gardées par le navigateur : 2B (1,1 Go) ou 4B (2,4 Go).
- Il faut un navigateur avec WebGPU (Chrome ou Edge récents) et assez de mémoire graphique :
  environ 2,5 Go pour le 2B, 4 à 5 Go pour le 4B.
- Il ne calcule rien : il propose des actions, limitées au catalogue par une grammaire, vérifiées par `assistant.js`,
  puis appliquées toutes ensemble ou pas du tout. Il peut mal comprendre : le résumé dit ce qui a été fait.
- La **dictée** tourne aussi dans la page (`static/voice.js`) : ni le son ni le texte ne sont envoyés. Le bouton
  « Parler » télécharge une fois un modèle de français de 71 Mo, puis s'arrête seul à la fin de la phrase.
  Modèle : [Kroko ASR](https://huggingface.co/Banafo/Kroko-ASR) de Banafo, licence CC-BY-SA, converti par sherpa-onnx.
- La lecture à voix haute, éteinte au départ, n'utilise que les voix installées sur l'appareil.
- La touche micro du *clavier* d'un téléphone est une autre dictée, celle du clavier : utilise le bouton « Parler ».

### Blocs composés : fabriquer ses propres blocs

Dans « Mes blocs », **Créer un bloc** : choisis les blocs (rectangle, ou un par un), puis « Réunir en un bloc ». Ce qui entrait
dans ces blocs devient ses **entrées**, ce qui en sortait ses **sorties**, et les variables utilisées ses **réglages**.
Les résultats ne changent pas : avant le calcul, le bloc est remplacé par son contenu, donc le calcul exact, les
formules, la recherche de variable et le script Python marchent aussi à travers lui.

- « Partir d'un bloc vide » ouvre un bloc avec une entrée et une sortie, à remplir.
- « Voir et modifier l'intérieur » change tous les exemplaires du bloc dans le projet. La loi d'essai d'une entrée ne
  sert qu'à voir des résultats pendant la construction.
- Un bloc composé peut en contenir d'autres, mais pas lui-même.
- La **librairie** garde tes blocs pour tous tes projets, dans ce navigateur seulement. Un projet enregistré ou
  partagé emporte les blocs qu'il utilise.

### Curseurs, Scope, partage et mesures

- **Curseurs** : un bloc, dans la section « Variables ». Choisis les variables à y mettre ; chacune a son curseur, et
  tous les résultats suivent le mouvement (simulation réduite pendant le geste, complète au relâchement). « log » rend le curseur logarithmique, de 0,01 à 1 000 par exemple.
- **Scope** : un bloc qui superpose jusqu'à 8 distributions, réelles, complexes ou vecteurs, ou les cumuls des réelles. Branche-lui les sorties à comparer ;
  chaque fil garde sa couleur. Une loi discrète est en bâtons, une loi continue en courbe. Ensemble, les probabilités sont divisées par l'écart
  entre deux valeurs, pour partager l'échelle des densités.
  Les lois complexes se superposent en nuages de points, dans un second graphique. D'un **vecteur**,
  chaque élément a son tracé (au plus 12 ; les éléments de même loi n'en font qu'un). Un **seuil** est une barre
  verticale : branche un bloc « Quantile (calculer un seuil) », une constante, un « Test de détection (Pfa, Pd) », ou un « Comparer A et B » à valeur fixe.
  Dans le plan complexe, c'est un **module** : un cercle autour de zéro. Une constante donne directement le module ; le
  seuil d'un test sur |z|² est converti. Les cases de la légende choisissent ce qui s'affiche,
  élément par élément pour un vecteur.
- **Courbe de réponse** : un bloc qui trace un résultat selon une variable, par exemple Pd selon le SNR. Une deuxième variable donne
  une courbe par valeur. Traits pleins : calcul exact ; tirets et bande : simulation et sa marge d'erreur. Touche le graphique
  à une hauteur pour lire la valeur de la variable qui y mène. L'exemple « Détecter un signal dans le bruit » en contient une ;
- **Scope d'une loi** : tout sur une seule distribution. Densité, répartition, queue en échelle log, quantiles, taux de risque, puis
  moyenne, écart-type, mode, asymétrie, kurtosis et entropie. Pour un complexe, choisis le module, la phase ou une des parties ;
- **Photo** enregistre une image de tout le projet ; « Enregistrer l'image », sous chaque graphique du panneau, celle du graphique ;
- **Apprendre**, dans la palette : « Quelle loi choisir ? » pose quelques questions et propose une loi, « Fiches des lois » montre
  un exemple courant et l'effet de chaque réglage, « Lexique » explique les mots. Les mots soulignés en pointillés du panneau l'ouvrent aussi ;
- **Usages par métier**, dans la palette : pour dix-neuf domaines, une question typique, des projets prêts à ouvrir et ce qui manque encore ;
- **Exemples** : des projets tout prêts, du lancer de dés à la détection radar, avec ce qu'il faut y regarder ;
- Ces deux blocs montrent sans calculer : ils n'apparaissent ni dans le script Python ni dans les tirages.
- **Partager** : l'onglet affiché est dans le lien, rien n'est envoyé à un serveur. Celui qui l'ouvre reçoit une copie
  dans un nouvel onglet ; son propre projet ne change pas.
- **Mesures (CSV)** : choisis une colonne ; les lois du catalogue sont ajustées (maximum de vraisemblance) et classées
  (critère d'Akaike). « Compatible » veut dire que l'écart maximal entre les cumuls reste sous 1,36/√n. C'est un repère
  indulgent, puisque la loi a été ajustée sur ces mêmes mesures : il écarte les mauvaises lois, il ne prouve pas la bonne.

Dans un fichier de durées, « 120+ » veut dire « marchait encore à 120 » : la loi en tient compte (exponentielle, Weibull, log-normale, gamma).
Au-delà de 300 valeurs différentes, « Garder les mesures » en retient 1 000 quantiles : c'est aussi la façon d'utiliser les résultats d'un autre logiciel.

### Étudier un projet

Dans le détail d'un résultat :

- **Trouver un réglage** : le calcul à l'envers. Choisis le chiffre voulu (moyenne, écart-type, quantile, probabilité d'être sous ou
  au-dessus d'un seuil), sa valeur, et le réglage à changer : une variable, ou un nombre écrit dans un bloc. « Essayer chacun »
  donne la réponse pour tous les réglages, un à la fois.
- **D'où vient-elle ?** : la part de la variation due à chaque source, seule puis combinée aux autres (indices de Sobol), et le budget
  d'incertitude du GUM : sensibilité, apport, intervalle à 95 %, comparé à la simulation.
- **Hasard ou ignorance ?** : coche les sources que tu connais mal, ou donne un ± à une variable. La courbe montre le hasard, et la
  bande autour ce qu'on ignore.

Le bouton **Étudier** ouvre trois pages :

- **Scénarios** : jusqu'à 8 jeux de valeurs, et leurs résultats côte à côte.
- **Meilleur réglage** : de 1 à 3 réglages, un coût (formule ou résultat d'un bloc), et une limite à respecter. Tous les réglages sont
  comparés avec les mêmes tirages, donc leurs différences ne sont pas brouillées par le hasard.
- **Preuve du calcul** : versions, graine, nombre de tirages, empreinte du projet, et pour chaque bloc si la simulation a assez tourné.

Le bloc **Surface de réponse** colore un résultat selon deux variables, et trace la frontière d'une valeur voulue.

```python
from distgraph import Graph
from distgraph.analysis import influence, ignorance, proof
from distgraph.optimize import optimize

g = Graph.load("projet.json")
g.solve("Diamètre", "reglage", 20.06, stat="quantile", level=0.99)
influence(g, "n3")                       # n3 : identifiant du bloc
optimize(g, [{"name": "finesse", "from": 0.001, "to": 0.1}], {"text": "1/finesse", "sense": "min"},
         {"node": "n4", "stat": "mean", "op": "<=", "value": 0.01})
```

### Unités

Écris `5 mV`, `3 km`, `50 ohm` ou `36 km/h` dans un réglage ou une variable : la valeur est ramenée aux unités de base, et l'unité suit
le calcul (`A^2/R` d'une tension et d'une résistance sort en watts). Ajouter ou comparer des volts et des mètres est refusé, comme
l'exponentielle d'une valeur en volts. Un nombre écrit sans unité reste accepté partout. Les températures s'écrivent en kelvins, et
les unités ne sont pas suivies à l'intérieur d'un bloc composé.

### Exporter

Le bouton **Exporter** donne :

- le **code Python** équivalent ;
- les **chiffres** de tous les blocs, en CSV ou en dictionnaire Python ;
- un **classeur Excel** : résultats, quantiles, 2 000 tirages conjoints, et chaque loi avec un tirage qui change à chaque recalcul ;
- un **document LaTeX** : chaque bloc, ses réglages, ses formules, son calcul étape par étape et sa courbe. À compiler avec pdfLaTeX
  (`pgfplots`, `babel` français), par exemple sur Overleaf.

« Ajuster une loi à des mesures (CSV, Excel)… » lit aussi un classeur : des mesures, un tableau de lois (colonnes Nom, Loi, puis les réglages), ou des
quantiles (première colonne « Probabilité », puis une loi par colonne, reproduite à peu près).

## Organisation

- `units.py`, `static/units.js` ; `export.py` (CSV, Python, Excel), `document.py` (LaTeX)

- `analysis.py` (origine de l'incertitude, ignorance, preuve), `optimize.py`, `solve.py`, `sweep.py`, `knobs.py` ; `static/study.js` : la fenêtre « Étudier »
- `metrics.py`, `reports.py`, `static/report.js` : blocs qui rendent un nombre, et rapports de tous les blocs de métier
- `expression.py` (formule libre), `processes.py` (évolution, files, liens, Bayes), `radar.py`, `rare.py`, `planning.py`, `trials.py` (essais)

- `engine.py` : variables aléatoires, calcul exact, simulation
- `laws.py` : représentation d'une loi, statistiques, données des graphiques
- `blocks.py` : catalogue des blocs ; une entrée ajoutée ici apparaît dans l'interface et l'export (une source va aussi dans `LAWS`)
- `variables.py`, `literal.py` : variables et formules littérales (sympy)
- `formulas.py` : formules analytiques ; `matrices.py` : lecture et contrôle des covariances
- `derivation.py` : calcul développé (sympy) ; `rules.py`, `regles.json` : règles apprises, régénérées par `tools/learn_rules.py`
- `graph.py` : fichier de projet, export Python
- `composite.py`, `static/composite.js` : blocs composés (calcul ; création, librairie et lien) ; `fit.py` : lois ajustées à des mesures
- `api.py` : réponses à l'interface, communes au serveur local et au site web
- `static/assistant.js` : consignes du modèle, contrôle de ses actions ; `static/llm.js`, `static/llm.worker.js` : modèle dans le navigateur
- `static/ribbon.js`, `static/icons.js` : le ruban et ses icônes ; un nouveau bloc a besoin d'une icône
- `server.py`, `static/` : serveur local et interface, sans étape de compilation

Tests : `pytest`
