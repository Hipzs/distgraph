# Clair ou pas clair pour un humain

La référence pour nommer et montrer les choses dans distgraph. Elle part des retours du propriétaire du projet ;
chaque nouveau retour y ajoute une ligne. Les règles marquées ✔ sont vérifiées par `tests/test_clarity.py`.

## Les noms

| Règle | Pas clair | Clair |
|---|---|---|
| Le nom est le terme du domaine, celui d'un cours de probabilités et statistiques | Rendre des lois dépendantes, Carte en couleurs | Copule, Surface de réponse |
| Le groupe est un chapitre du domaine, pas une mécanique | Combiner, Transformer | Opérations sur les variables, Événements et conditionnement |
| ✔ Pas un nom fait de mots de liaison | Et, ou, non ; Si / sinon | Union, intersection ; Valeur selon un événement |
| Un bloc porte le même nom partout : le nom court du ruban est un morceau du nom complet | « Comparer » en haut, « Événement : comparer A et B » sur le bloc | Comparer ; Comparer A et B |
| Un réglage dont presque personne n'a besoin reste caché, avec un bouton pour le montrer | dim = 1 sur chaque loi | bouton « vecteur » |
| Un symbole est accompagné de son nom, au moins à l'endroit le plus lu | 𝔼 = 3,5 | Moyenne 𝔼 3,5 |
| ✔ Un mot abstrait seul ne suffit pas : dire de quoi, ou sur quoi | Fonction, Mélange | Fonction d'une variable f(X), Mélange de deux lois |
| Un terme savant est traduit juste en dessous, en mots simples, dans l'explication du bloc | Copule, sans rien d'autre | « Fait varier ensemble des lois quelconques » |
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
| Ce qui se ressemble est au même endroit | Un groupe « Vecteurs » à part | Le vecteur avec les autres lois, sa statistique avec les échantillons |
| La personne choisit ce qu'elle voit | Une longue colonne fixe | Des groupes qui se replient |
| ✔ Une formule garde les symboles de la personne | 𝔼 = 7 | 𝔼 = a² + b, puis ≈ 7 |
| Distinguer une brique de base d'un bloc qui en réunit plusieurs | Tous les blocs se ressemblent | Un 🧩, qui montre comment le construire |
| Dire d'où vient un chiffre | Un résultat sans origine | « Analytique » ou « Monte Carlo » |

## Avant d'ajouter un bloc

1. Quelqu'un qui ne lit que le nom trouve-t-il le mot dans un cours, et l'explication le dit-elle simplement ?
2. Un bloc existant pourrait-il le faire avec un choix de plus ?
3. Sur un téléphone, sans bulle d'aide, reste-t-il compréhensible ?
