# Feuille de route

> distgraph rend le calcul de probabilités visuel et exact : assez simple pour apprendre,
> assez puissant pour les usages professionnels.

Chaque action a un numéro, qui ne change pas : « fais la 12 » suffit. Une action terminée est retirée de la liste.
Les notes sur 10 sont celles du propriétaire du projet ; sans note, l'ordre n'est pas décidé.

## Priorités

| N° | Action | En une phrase | Note |
|---|---|---|---|
| 1 | Calcul à l'envers | Tu donnes le résultat voulu (une probabilité, un quantile, une moyenne) et l'outil trouve les réglages qui y mènent. | 9/10 |
| 3 | Document explicatif | Un document LaTeX, écrit à partir du projet, explique chaque bloc, ses formules et ses calculs. | 8/10 |
| 4 | Exporter les chiffres | Moyennes, quantiles et probabilités de tous les blocs partent dans un tableau CSV ou en Python. | 7/10 |

Déjà là pour la 1 : « Trouver une variable », qui règle une seule variable pour une moyenne ou une Pd voulue.

## Découvrir : pour les débutants

| N° | Action | En une phrase | Note |
|---|---|---|---|
| 5 | Tirer au hasard sous les yeux | Un bouton fait tomber les valeurs une par une, et leur tas prend peu à peu la forme de la courbe. | |
| 6 | Le résultat en français | À côté des chiffres, une phrase : « environ 2 fois sur 3, tu obtiens entre 5 et 9 ». | |
| 7 | Deviner avant de voir | L'outil demande ton avis, puis montre la réponse à côté. | |
| 8 | Leçons d'une minute | Le site montre quoi toucher, attend que ce soit fait, puis explique ; du dé aux cas avancés. | 5/10 |
| 9 | Défis | Un but à atteindre, par exemple « dépasser 10 une fois sur quatre », vérifié automatiquement. | |
| 10 | Page d'accueil | Une première page dit en une phrase à quoi sert l'outil et propose par où commencer. | 2/10 |
| 11 | Mode simple | Un bouton cache les blocs et les réglages avancés. | 2/10 |

## Professionnels : tous les métiers (7/10 pour l'ensemble)

| N° | Action | En une phrase | Pour qui |
|---|---|---|---|
| 12 | D'où vient l'incertitude | Un classement montre quelle entrée fait le plus varier le résultat, donc quoi améliorer d'abord. | tous |
| 17 | Hasard ou ignorance | Séparer ce qui varie vraiment de ce qu'on connaît mal, et montrer les deux sur la courbe. | nucléaire, spatial, risque |
| 19 | Comparer des scénarios | Garder plusieurs jeux de réglages d'un même projet et lire leurs résultats côte à côte. | tous |
| 20 | Preuve du calcul | Noter la version, la graine et le nombre de tirages, et dire si la simulation a assez tourné. | métiers réglementés |
| 21 | Unités | Écrire 5 mV ou 3 km, et refuser d'additionner des volts et des mètres. | ingénierie |

## Professionnels : par métier

| N° | Action | En une phrase | Pour qui |
|---|---|---|---|
| 23 | Budget d'incertitude de mesure | Un tableau dit ce que chaque source d'erreur apporte, avec l'intervalle à 95 % demandé par la norme GUM. | métrologie |

## Outils

| N° | Action | En une phrase |
|---|---|---|
| 35 | Carte en couleurs | Montrer un résultat selon deux variables à la fois, ou un résultat contre un autre. |

## Besoins repérés dans l'étude des métiers

| N° | Action | En une phrase | Pour qui |
|---|---|---|---|
| 40 | Meilleur réglage sous contrainte | Chercher le réglage le moins cher qui garde le risque sous une limite. | conception |
| 46 | Échanger avec Excel | Importer et exporter des lois pour les utiliser dans un tableur ou un autre logiciel. | tous |

## Déjà possible

Lois usuelles et mélange de deux lois, import de mesures, comparaison de deux distributions, taille d'échantillon, détection et courbes ROC,
saturation et quantification, formule libre, liens entre lois quelconques, avis d'expert, loi dessinée au doigt, événements très rares,
mise à jour bayésienne, précision d'une estimation, vérification de prévisions, essais surveillés ou accélérés, durées incomplètes, crue du siècle,
tolérances et Cpk, systèmes de pièces, réparations, indice β, pertes cumulées et au-delà du pire cas, décisions avec des coûts, planning, files d'attente,
évolution pas à pas, cibles de Swerling, CFAR, taux d'erreur, zone d'une position, et / ou / non, tirages stratifiés, courbe selon une variable, calcul exact quand il existe, blocs réutilisables, partage par lien,
script Python, images, exemples, usages par métier, fiches des lois et lexique.
