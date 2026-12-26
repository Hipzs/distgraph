# Clair ou pas clair pour un humain

La référence pour nommer et montrer les choses dans distgraph. Elle part des retours du propriétaire du projet ;
chaque nouveau retour y ajoute une ligne. Les règles marquées ✔ sont vérifiées par `tests/test_clarity.py`.

## Les noms

| Règle | Pas clair | Clair |
|---|---|---|
| ✔ Le nom dit ce que le bloc fait, pas les mots de liaison qu'il utilise | Et, ou, non | Réunir des conditions |
| | Si / sinon | Choisir selon une condition |
| ✔ Un mot abstrait seul ne suffit pas : dire de quoi, ou sur quoi | Fonction, Seuil, Mélange | Appliquer une fonction, Calculer un seuil, Mélanger deux lois |
| Le nom courant d'abord, le terme savant entre parenthèses | Séparabilité (ROC) | Distinguer A de B (ROC) |
| ✔ Un réglage a un vrai nom, pas une lettre | k, i, a, b | Rang k, Numéro de l'élément, Multiplier par, Ajouter |
| ✔ 34 caractères au plus, et jamais deux blocs du même nom | | |

Exception : le nom consacré d'une loi (Gamma, Weibull) reste tel quel, avec un exemple de la vie courante dans sa fiche.

## Les explications

- ✔ Chaque bloc a une explication, de 170 caractères au plus, qui finit par un point.
- Dire ce que la personne obtient, puis comment lire le résultat : « Aire de 0,5 : non. »
- Un exemple concret vaut mieux qu'une définition : « beau temps ou pluie, marche ou panne ».
- Une erreur dit quoi faire ensuite, pas seulement ce qui ne va pas.

## L'écran

| Règle | Pas clair | Clair |
|---|---|---|
| Une animation a un seul sens | Des pointillés autour de tous les blocs | Des pointillés seulement pendant le calcul du bloc |
| Ne montrer que ce qui sert | Un curseur sous chaque réglage | Un bloc Curseurs, pour les variables choisies |
| Ce qui se ressemble est au même endroit | Un groupe « Vecteurs » à part | Le vecteur dans Source, son résumé dans Combiner |
| La personne choisit ce qu'elle voit | Une longue colonne fixe | Des groupes qui se replient |
| ✔ Une formule garde les symboles de la personne | 𝔼 = 7 | 𝔼 = a² + b, puis ≈ 7 |
| Dire d'où vient un chiffre | Un résultat sans origine | « Analytique » ou « Monte Carlo » |

## Avant d'ajouter un bloc

1. Quelqu'un qui ne lit que le nom devine-t-il à quoi il sert ?
2. Un bloc existant pourrait-il le faire avec un choix de plus ?
3. Sur un téléphone, sans bulle d'aide, reste-t-il compréhensible ?
