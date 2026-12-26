# Feuille de route

> distgraph rend le calcul de probabilités visuel et exact : assez simple pour apprendre,
> assez puissant pour les usages professionnels.

Chaque action a un numéro, qui ne change pas : « fais la 12 » suffit. Une action terminée est retirée de la liste.
Les notes sur 10 sont celles du propriétaire du projet ; sans note, l'ordre n'est pas décidé.

## Priorités

| N° | Action | En une phrase | Note |
|---|---|---|---|
| 1 | Calcul à l'envers | Tu donnes le résultat voulu (une probabilité, un quantile, une moyenne) et l'outil trouve les réglages qui y mènent. | 9/10 |
| 2 | Apprendre des mesures (bayésien) | Tu pars d'une idée de départ, tu ajoutes des mesures, et la loi se corrige toute seule. | 9/10 |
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
| 13 | Formule libre | Un bloc où tu écris ta propre formule, par exemple `P*V/(R*T)`, au lieu d'enchaîner dix blocs. | tous |
| 14 | Lier des entrées | Dire que deux sources varient ensemble, quelle que soit leur loi, au lieu de les croire indépendantes. | finance, structures, météo |
| 15 | Avis d'expert | Créer une loi à partir de trois valeurs : pessimiste, probable, optimiste. | projets, énergie, risque |
| 16 | Événements très rares | Estimer des chances comme une sur un milliard, que la simulation simple ne voit jamais. | sûreté, puces, radar |
| 17 | Hasard ou ignorance | Séparer ce qui varie vraiment de ce qu'on connaît mal, et montrer les deux sur la courbe. | nucléaire, spatial, risque |
| 18 | Précision d'une estimation | Dire à combien près on connaît un paramètre après n mesures, et combien il en faut. | essais, laboratoires |
| 19 | Comparer des scénarios | Garder plusieurs jeux de réglages d'un même projet et lire leurs résultats côte à côte. | tous |
| 20 | Preuve du calcul | Noter la version, la graine et le nombre de tirages, et dire si la simulation a assez tourné. | métiers réglementés |
| 21 | Unités | Écrire 5 mV ou 3 km, et refuser d'additionner des volts et des mètres. | ingénierie |

## Professionnels : par métier

| N° | Action | En une phrase | Pour qui |
|---|---|---|---|
| 22 | Tolérances de fabrication | Donner une limite basse et une limite haute, et lire le taux de rebut et l'indice Cpk. | industrie |
| 23 | Budget d'incertitude de mesure | Un tableau dit ce que chaque source d'erreur apporte, avec l'intervalle à 95 % demandé par la norme GUM. | métrologie |
| 24 | Panne d'un système | Mettre des pièces en série, en parallèle ou « 2 sur 3 », et lire la durée de vie de l'ensemble. | fiabilité |
| 25 | Durées de vie incomplètes | Trouver la loi des pannes même quand certaines pièces marchent encore à la fin de l'essai. | fiabilité, médical |
| 26 | Résistance contre charge | Comparer ce qu'un ouvrage supporte à ce qu'il subit, et lire l'indice de sûreté β. | génie civil |
| 27 | La crue du siècle | Estimer, à partir de relevés, la valeur dépassée une fois tous les cent ans. | hydrologie, vent, mer |
| 28 | Pertes cumulées | Additionner un nombre inconnu de sinistres de taille inconnue, et lire la perte du pire cas. | assurance, banque |
| 29 | Décider avec des coûts | Trouver le meilleur choix quand se tromper dans un sens coûte plus cher que dans l'autre. | stocks, détection, médical |
| 30 | Durée et coût d'un projet | Enchaîner des tâches incertaines et lire la date et le budget tenus 8 fois sur 10. | gestion de projet |
| 31 | File d'attente | Prévoir l'attente quand les demandes arrivent au hasard sur un nombre limité de serveurs. | informatique, services |
| 32 | Cibles qui scintillent | Calculer la détection quand l'écho varie (modèles de Swerling) et qu'on cumule plusieurs impulsions. | radar |
| 33 | Seuil qui suit le bruit | Régler le seuil d'après les cases voisines (CFAR), et mesurer ce que cela fait perdre. | radar |

## Outils

| N° | Action | En une phrase |
|---|---|---|
| 34 | Évolution dans le temps | Suivre une quantité pas à pas : marche au hasard, bruit qui a de la mémoire, états qui s'enchaînent. |
| 35 | Carte en couleurs | Montrer un résultat selon deux variables à la fois, ou un résultat contre un autre. |
| 36 | Loi dessinée au doigt | Tracer une courbe à la main, qui devient une source. |
| 37 | Fils colorés dès le départ | Donner leur couleur aux fils sans attendre le premier calcul (à décider). |

## Besoins repérés dans l'étude des métiers

| N° | Action | En une phrase | Pour qui |
|---|---|---|---|
| 38 | Vérifier ses prévisions | Comparer ce que le projet avait prévu à ce qui s'est passé, et dire s'il était trop optimiste. | énergie, finance, tous |
| 39 | Brancher son propre calcul | Utiliser comme bloc un fichier de résultats ou un programme extérieur, trop compliqué pour une formule. | ingénierie |
| 40 | Meilleur réglage sous contrainte | Chercher le réglage le moins cher qui garde le risque sous une limite. | conception |
| 41 | Au-delà du pire cas | Donner la perte moyenne quand la limite est dépassée, pas seulement la limite. | banque, assurance |
| 42 | Et, ou, non | Combiner des conditions avec des blocs clairs, au lieu de passer par minimum et maximum. | sûreté, tous |
| 43 | Pannes et réparations | Lire la part du temps où un système marche quand on répare ce qui casse. | maintenance |
| 44 | Essais accélérés | Déduire la durée de vie normale d'essais faits plus chaud ou plus fort. | fiabilité |
| 45 | Arrêter un essai au bon moment | Regarder les résultats en cours de route sans fausser la conclusion. | médical, tests A/B |
| 46 | Échanger avec Excel | Importer et exporter des lois pour les utiliser dans un tableur ou un autre logiciel. | tous |
| 47 | Zone autour d'une position | Dessiner l'ellipse qui contient la vraie position 95 fois sur 100. | GPS, radar, robotique |
| 48 | Taux d'erreur d'une transmission | Compter les symboles mal reçus selon le bruit, pour chaque type de modulation. | télécoms |
| 49 | Simulation plus rapide | Mieux répartir les tirages, pour la même précision avec moins de calcul. | tous |

## Déjà possible

Lois usuelles et mélange de deux lois, import de mesures, comparaison de deux distributions, taille d'échantillon, détection et courbes ROC,
saturation et quantification, courbe selon une variable, calcul exact quand il existe, blocs réutilisables, partage par lien,
script Python, images, exemples, usages par métier, fiches des lois et lexique.
