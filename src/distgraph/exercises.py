"""Les exercices du site : un énoncé, une réponse vérifiée, un indice et un montage qui la donne.

L'énoncé ne nomme jamais le bloc à utiliser. `answer` est calculée hors de distgraph dans tests/test_exercises.py ;
le montage doit la retrouver. `traps` : les erreurs courantes et ce qu'il faut en dire. `read` dit où la lire sur le bloc `select` : sa moyenne (donc sa probabilité) ou son écart-type.
"""
from __future__ import annotations

from math import e, pi

from .examples import _graph

LEVELS = {"college": "Collège", "lycee": "Lycée", "licence": "Licence", "master": "Master", "expert": "Expert"}
LAWS, OPERATIONS, EVENTS = "Lois de probabilité", "Opérations sur les variables", "Événements et conditionnement"


def _exo(id, level, chapter, title, text, answer, hint, why, nodes, wires, select, kind="chance", read="mean", unit="", traps=(), guided=False, **variables):
    return {"id": id, "level": level, "chapter": chapter, "title": title, "text": text, "answer": answer, "hint": hint, "why": why,
            "kind": kind, "guided": guided, "traps": [list(t) for t in traps], "read": read, "unit": unit, "select": select, "graph": _graph(nodes, wires, **variables)}


EXERCISES = [
    _exo("premiers-pas", "college", LAWS, "Premiers pas", "On lance un dé. Quelle est la chance de dépasser 2 ? Suis les étapes.", 2 / 3,
         "La réponse est écrite en bas du bloc « Comparer », après « P = ».", "Quatre faces sur six dépassent 2 : 3, 4, 5 et 6. Tu sais tout faire : poser, relier, régler, lire.",
         [("d", "die", "Dé", 0, 0, {}), ("c", "compare", "Dépasse 2", 320, 0, {"value": 2})], "d>c", "c", guided=True,
         traps=[(5 / 6, "C'est la chance d'atteindre 2. « Dépasser 2 » ne compte pas le 2 : prends « > ».")]),
    _exo("cinq-ou-six", "college", LAWS, "Un bon lancer", "On lance un dé à six faces. Quelle est la chance de faire 5 ou 6 ?", 1 / 3,
         "Pose un dé, puis demande si sa valeur atteint 5.", "Deux faces sur six conviennent : 2/6, soit 1/3.",
         [("d", "die", "Dé", 0, 0, {}), ("c", "compare", "5 ou 6", 320, 0, {"op": ">=", "value": 5})], "d>c", "c", traps=[(1 / 6, "C'est la chance du 6 seul. Le 5 compte aussi : prends « ≥ », pas « > ».")]),
    _exo("trois-des", "college", OPERATIONS, "Trois dés", "On lance trois dés et on additionne. Quelle est la chance de dépasser 14 ?", 20 / 216,
         "Il faut trois dés différents, reliés au même bloc qui additionne.", "Sur 216 lancers possibles, 20 donnent 15, 16, 17 ou 18.",
         [("a", "die", "Dé 1", 0, 0, {}), ("b", "die", "Dé 2", 0, 400, {}), ("d", "die", "Dé 3", 0, 800, {}), ("s", "add", "Total", 320, 300, {}), ("c", "compare", "Plus de 14", 640, 300, {"value": 14})], "a>s b>s d>s s>c", "c", traps=[(35 / 216, "C'est la chance d'atteindre 14. « Dépasser 14 » ne compte pas le 14 : prends « > », pas « ≥ ».")]),
    _exo("produit", "college", OPERATIONS, "Multiplier deux dés", "On lance deux dés et on multiplie leurs valeurs. Combien obtient-on en moyenne ?", 12.25,
         "Un bloc multiplie ce qu'on lui branche. Regarde ensuite sa moyenne.", "Les deux dés ne s'influencent pas : la moyenne du produit est 3,5 × 3,5.",
         [("a", "die", "Dé 1", 0, 0, {}), ("b", "die", "Dé 2", 0, 400, {}), ("p", "mul", "Produit", 320, 150, {})], "a>p b>p", "p", kind="number"),
    _exo("ecart-des", "college", OPERATIONS, "Le rouge et le bleu", "On lance un dé rouge et un dé bleu. Quelle est la chance que le rouge dépasse le bleu d'au moins 3 points ?", 1 / 6,
         "Commence par calculer rouge moins bleu.", "Six couples conviennent sur 36 : (4,1), (5,1), (5,2), (6,1), (6,2) et (6,3).",
         [("r", "die", "Rouge", 0, 0, {}), ("b", "die", "Bleu", 0, 400, {}), ("d", "sub", "Rouge moins bleu", 320, 150, {}), ("c", "compare", "Au moins 3 d'avance", 640, 150, {"op": ">=", "value": 3})], "r>d:0 b>d:1 d>c", "c", traps=[(1 / 12, "C'est plus de 3 points. « Au moins 3 » compte aussi 3 : prends « ≥ ».")]),

    _exo("pieces", "lycee", LAWS, "Douze pièces", "On lance douze fois une pièce : pile et face ont la même chance. Quelle est la chance d'avoir au moins 9 fois pile ?", 299 / 4096,
         "Dans le menu « Lois de probabilité », un bloc compte les succès parmi plusieurs essais. Ici, un succès est un pile.", "On additionne les chances de 9, 10, 11 et 12 piles : (220 + 66 + 12 + 1) / 4096.",
         [("n", "binomial", "Nombre de piles", 0, 0, {"n": 12, "p": 0.5}), ("c", "compare", "Au moins 9", 320, 0, {"op": ">=", "value": 9})], "n>c", "c", traps=[(79 / 4096, "C'est la chance de dépasser 9. « Au moins 9 » compte aussi le 9 : prends « ≥ ».")]),
    _exo("tailles", "lycee", LAWS, "Une porte trop basse", "Les tailles d'un groupe suivent une loi normale de moyenne 175 cm et d'écart-type 7 cm. Quelle part du groupe dépasse 185 cm ?", 0.0765637,
         "Règle la moyenne et l'écart-type de la loi, puis compare à 185.", "185 est à 1,43 écart-type au-dessus de la moyenne : environ 7,7 % des gens sont plus grands.",
         [("t", "normal", "Taille (cm)", 0, 0, {"mu": 175, "sigma": 7}), ("c", "compare", "Dépasse 185", 320, 0, {"value": 185})], "t>c", "c"),
    _exo("fahrenheit", "lycee", OPERATIONS, "En degrés Fahrenheit", "La température d'une pièce suit une loi normale de moyenne 20 °C et d'écart-type 3 °C. En Fahrenheit, F = 1,8 × C + 32. Quel est l'écart-type de la température en °F ?", 5.4,
         "Une température est multipliée, puis décalée. Lis l'écart-type dans le panneau du bloc.", "Ajouter 32 ne disperse rien. Multiplier par 1,8 multiplie l'écart-type : 3 × 1,8.",
         [("t", "normal", "Température (°C)", 0, 0, {"mu": 20, "sigma": 3}), ("f", "affine", "Température (°F)", 320, 0, {"a": 1.8, "b": 32})], "t>f", "f", kind="number", read="std", unit="°F", traps=[(29.16, "C'est la variance, l'écart-type au carré. L'écart-type est dans le panneau du bloc."), (37.4, "Ajouter 32 déplace toutes les températures, sans les disperser.")]),
    _exo("appels", "lycee", LAWS, "Le standard muet", "Un standard reçoit en moyenne 4 appels par heure, au hasard. Quelle est la chance de n'en recevoir aucun pendant une heure ?", e ** -4,
         "Cherche la loi qui compte des événements sur une période. « Quelle loi choisir ? » peut t'y mener.", "La chance de zéro appel est e⁻⁴, environ 1,8 %.",
         [("n", "poisson", "Appels par heure", 0, 0, {"lam": 4}), ("c", "compare", "Aucun appel", 320, 0, {"op": "==", "value": 0})], "n>c", "c"),
    _exo("au-moins-un-six", "lycee", EVENTS, "Au moins un six", "On lance deux dés. Quelle est la chance d'avoir au moins un 6 ?", 11 / 36,
         "Demande d'abord si chaque dé vaut 6, puis réunis les deux questions.", "La chance de n'avoir aucun 6 est 25/36. Il reste 11/36.",
         [("a", "die", "Dé 1", 0, 0, {}), ("b", "die", "Dé 2", 0, 400, {}), ("x", "compare", "Le 1 fait 6", 320, 0, {"op": "==", "value": 6}), ("y", "compare", "Le 2 fait 6", 320, 400, {"op": "==", "value": 6}), ("o", "logic", "L'un ou l'autre", 640, 200, {"op": "or"})], "a>x b>y x>o y>o", "o", traps=[(1 / 36, "C'est la chance de deux 6 à la fois. Un seul suffit."), (1 / 3, "Ajouter 1/6 et 1/6 compte deux fois le double 6.")]),

    _exo("taxi", "licence", OPERATIONS, "Le prix du taxi", "Une course fait entre 0 et 30 km, toutes les distances se valant. Le prix suit un barème en ligne brisée : 3 € pour 0 km, 23 € pour 10 km, 43 € pour 30 km. Quel est le prix moyen d'une course ?", 79 / 3,
         "Un bloc lit une valeur sur un barème donné par quelques points.", "13 € en moyenne sur le premier tiers des courses, 33 € sur les deux autres tiers.",
         [("k", "uniform", "Distance (km)", 0, 0, {"a": 0, "b": 30}), ("p", "response", "Prix (€)", 320, 0, {"points": "0:3 ; 10:23 ; 30:43"})], "k>p", "p", kind="number", unit="€"),
    _exo("trajet", "licence", OPERATIONS, "Plus de 20 minutes", "Tu marches entre 5 et 10 minutes, toutes les durées se valant. Puis tu attends un bus : 6 minutes en moyenne, et avoir déjà attendu ne change rien à la suite. Quelle est la chance que marche et attente dépassent 20 minutes ?", 1.2 * (e ** (-10 / 6) - e ** (-15 / 6)),
         "Deux lois différentes, une somme, puis une question sur le total.", "On fait la moyenne de e^(−(20 − m)/6) pour une marche m entre 5 et 10 minutes : environ 12,8 %.",
         [("m", "uniform", "Marche (min)", 0, 0, {"a": 5, "b": 10}), ("a", "exponential", "Attente (min)", 0, 400, {"mean": 6}), ("s", "add", "Total (min)", 320, 150, {}), ("c", "compare", "Plus de 20 min", 640, 150, {"value": 20})], "m>s a>s s>c", "c"),
    _exo("sachant", "licence", EVENTS, "Un bon total", "On lance deux dés. On apprend seulement que leur total dépasse 8. Combien vaut ce total en moyenne ?", 10,
         "Garde seulement les lancers où l'information est vraie.", "Il reste 10 lancers sur 36 : quatre 9, trois 10, deux 11 et un 12. Leur moyenne est 10.",
         [("a", "die", "Dé 1", 0, 0, {}), ("b", "die", "Dé 2", 0, 400, {}), ("s", "add", "Total", 320, 100, {}), ("c", "compare", "Dépasse 8", 640, 350, {"value": 8}), ("g", "given", "Total, si on le sait", 960, 100, {})], "a>s b>s s>c s>g:0 c>g:1", "g", kind="number"),

    _exo("energie", "master", OPERATIONS, "L'énergie du bruit", "Une tension de bruit suit une loi normale de moyenne 0 V et d'écart-type 2 V. L'énergie reçue est le carré de cette tension. Quelle est la chance que l'énergie dépasse 10 ?", 0.1138463,
         "Applique une fonction à la tension, puis compare.", "Il faut une tension au-delà de ±3,16 V, soit 1,58 écart-type de chaque côté.",
         [("v", "normal", "Tension (V)", 0, 0, {"mu": 0, "sigma": 2}), ("q", "apply", "Énergie", 320, 0, {"f": "square"}), ("c", "compare", "Plus de 10", 640, 0, {"value": 10})], "v>q q>c", "c"),
    _exo("fournisseurs", "master", EVENTS, "Deux fournisseurs", "70 % des pièces viennent d'un fournisseur A (longueur normale, moyenne 100 mm, écart-type 5) et 30 % d'un fournisseur B (moyenne 90 mm, écart-type 8). On prend une pièce au hasard. Quelle est la chance qu'elle fasse moins de 85 mm ?", 0.0807409,
         "Une pièce vient de A ou de B, jamais un peu des deux : n'additionne pas les longueurs.", "0,7 × 0,135 % + 0,3 × 26,6 % : presque toutes les pièces trop courtes viennent de B.",
         [("a", "normal", "Pièce de A (mm)", 0, 0, {"mu": 100, "sigma": 5}), ("b", "normal", "Pièce de B (mm)", 0, 400, {"mu": 90, "sigma": 8}), ("m", "mixture", "Une pièce au hasard", 320, 150, {"p": 0.7}), ("c", "compare", "Moins de 85 mm", 640, 150, {"op": "<", "value": 85})], "a>m:0 b>m:1 m>c", "c"),
    _exo("deux-signaux", "master", OPERATIONS, "Dix fois plus fort", "Deux signaux ont des puissances indépendantes, exponentielles et de même moyenne. Quelle est la chance que le premier soit plus de dix fois plus fort que le second ?", 1 / 11,
         "Regarde le rapport des deux puissances.", "Pour deux exponentielles de même moyenne, P(X/Y > r) = 1/(1 + r).",
         [("x", "exponential", "Signal 1", 0, 0, {}), ("y", "exponential", "Signal 2", 0, 400, {}), ("d", "div", "Rapport", 320, 150, {}), ("c", "compare", "Plus de 10", 640, 150, {"value": 10})], "x>d:0 y>d:1 d>c", "c"),
    _exo("cylindre", "master", OPERATIONS, "Le volume d'un cylindre", "Un cylindre a un rayon normal (moyenne 5 cm, écart-type 0,2) et une hauteur normale (moyenne 10 cm, écart-type 0,5), indépendants. Quel est l'écart-type de son volume π R² H ?", pi * (((25 + .04) ** 2 + 4 * 25 * .04 + 2 * .04 ** 2) * (100 + .25) - (25.04 * 10) ** 2) ** .5,
         "Écris la formule du volume avec les lettres des fils.", "Le rayon compte double : ses 4 % d'incertitude en deviennent 8, contre 5 % pour la hauteur. Ensemble : environ 9,4 %.",
         [("r", "normal", "Rayon (cm)", 0, 0, {"mu": 5, "sigma": .2}), ("h", "normal", "Hauteur (cm)", 0, 400, {"mu": 10, "sigma": .5}), ("v", "formula", "Volume (cm³)", 320, 150, {"formula": "3.14159265*A^2*B"})], "r>v:0 h>v:1", "v", kind="number", read="std", unit="cm³", traps=[(786.7, "C'est le volume moyen. La question porte sur l'écart-type, dans le panneau du bloc.")]),

    _exo("deuxieme-panne", "expert", OPERATIONS, "La deuxième durée", "Une durée de vie X suit une loi exponentielle. On remplace la pièce par une pièce de même loi, de durée Y indépendante de X. Quelle est la chance que Y dépasse le double de X ? Construis Y à partir de X, sans régler une deuxième loi.", 1 / 3,
         "Brancher X deux fois donnerait deux fois la même durée. Il faut un nouveau tirage.", "P(Y > 2X) est la moyenne de e^(−2X) : 1/(1 + 2). Avec X branchée deux fois, on trouverait 0.",
         [("x", "exponential", "Durée X", 0, 0, {}), ("y", "fresh", "Durée Y", 320, 0, {}), ("k", "affine", "Double de X", 320, 350, {"a": 2, "b": 0}), ("c", "compare", "Y dépasse 2X", 640, 100, {})], "x>y x>k y>c:0 k>c:1", "c", traps=[(0.0, "Y est ici la même durée que X, et non une nouvelle. Il faut un nouveau tirage de la même loi.")]),
    _exo("franchise", "expert", EVENTS, "La franchise", "Un sinistre coûte 1 000 € en moyenne et suit une loi exponentielle. L'assureur ne paie que ce qui dépasse 500 €. Combien paie-t-il en moyenne par sinistre, en comptant ceux où il ne paie rien ?", 1000 * e ** -.5,
         "Deux cas : sous 500 € il paie zéro, au-dessus il paie le coût moins 500. Une formule peut aussi suffire.", "61 % des sinistres dépassent 500 €, et dans ce cas l'excédent vaut encore 1 000 € en moyenne.",
         [("x", "exponential", "Coût (€)", 0, 0, {"mean": 1000}), ("c", "compare", "Dépasse 500", 320, 350, {"value": 500}), ("d", "affine", "Coût moins 500", 320, 0, {"a": 1, "b": -500}), ("z", "constant", "Rien", 320, 750, {"value": 0}), ("w", "where", "Payé (€)", 640, 200, {})], "x>c x>d c>w:0 d>w:1 z>w:2", "w", kind="number", unit="€"),
]
