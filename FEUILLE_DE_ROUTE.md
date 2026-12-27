# Feuille de route

> distgraph rend le calcul de probabilités visuel et exact : assez simple pour apprendre,
> assez puissant pour les usages professionnels.

Chaque action a un numéro, qui ne change pas : « fais la 12 » suffit. Une action terminée est retirée de la liste.
Les notes sur 10 sont celles du propriétaire du projet ; sans note, l'ordre n'est pas décidé.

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

## Demandé par les essais

Votes des cinq profils, vagues 1 et 2 (`METHODE_TEST.md`) ; rien n'est décidé.

| N° | Action | En une phrase | Votes |
|---|---|---|---|
| 54 | Seuil en haut du panneau | « Probabilité d'un seuil » remplace souvent un bloc, mais se trouve tout en bas. | 2 sur 5 |
| 55 | Dire l'indépendance | Le panneau dit « entrées indépendantes » ou « même tirage », et les fils doublés se voient. | 2 sur 5 |
| 56 | Formule libre dans le ruban | Elle remplace souvent trois ou quatre blocs. | 2 sur 5 |
| 60 | Dire pourquoi un bloc est simulé | Et, si possible, quel montage serait exact (« A > 10·B » plutôt que « A ÷ B > 10 »). | 1 sur 5 |
| 62 | Lire une barre d'un toucher | Toucher une barre du dessin donne sa probabilité, sur le bloc aussi. | 1 sur 5 |
| 63 | Corrélation exacte des petits cas | Deux dés, un dé et le total : une énumération suffit, au lieu d'une simulation. | 1 sur 5 |
| 64 | Étendue d'un échantillon | « Étendue » parmi les résumés d'un vecteur. | 1 sur 5 |
| 65 | Un bloc « Pièce » | Pile ou face, prêt à poser, à côté du dé. | 1 sur 5 |
| 66 | Test unilatéral | La puissance d'un test est bilatérale. Ajouter le choix « dans un seul sens ». | 1 sur 5 |
| 67 | Écart-type connu ou estimé | Un choix dans « Intervalle de confiance ». | 1 sur 5 |
| 68 | Renommer « Rapport de vraisemblance » | Les deux agents qui en avaient besoin sont d'abord allés vers « Inférence bayésienne ». L'ingénieur qualité veut renommer (« De A ou de B ? (Bayes) »), le master veut garder le nom et citer Bayes. | 1 sur 2 |
| 69 | Nommer les états d'une chaîne | « soleil », « pluie » au lieu de 1 et 2 dans la chaîne de Markov. | 2 sur 5 |
| 70 | Marge d'erreur des essais accélérés | Un intervalle de confiance sur la durée de vie prolongée. | 1 sur 5 |
| 71 | Vrai taux de bits faux | Avec le code de Gray, juste aussi quand le signal est très faible. | 1 sur 5 |
| 72 | Comparer « entre » et « hors de » | Une seule question au lieu de deux comparaisons et d'une union. | 1 sur 5 |
| 73 | Planning en colonnes | Une vraie saisie en tableau, surtout au téléphone. | 1 sur 5 |

## Déjà possible

| Chapitre | Ce que l'outil sait faire |
|---|---|
| Lois de probabilité | Lois usuelles, avis d'expert, loi dessinée au doigt, vecteurs ; fiches des lois et lexique |
| Analyse de sensibilité | Courbe et surface de réponse, origine de l'incertitude et budget GUM, hasard séparé de l'ignorance |
| Opérations sur les variables | Somme, produit, formule libre, fonctions ; unités (5 mV, 3 km) ; espérance avec les symboles |
| Échantillons et ordre | n tirages, maximum, minimum, k-ième ; taille d'échantillon |
| Événements et conditionnement | Comparer, et / ou / non, loi conditionnelle, mélange de deux lois |
| Dépendance et corrélation | Liens entre lois quelconques, loi jointe |
| Comparaison de lois | Distances, diagramme quantile-quantile |
| Tests et décision | Détection et courbes ROC, essais surveillés, décisions avec des coûts |
| Estimation et inférence | Import de mesures, durées incomplètes, mise à jour bayésienne, précision d'une estimation, vérification de prévisions, zone d'une position |
| Processus stochastiques | Évolution pas à pas, chaînes de Markov, files d'attente |
| Valeurs extrêmes | Événements très rares, crue du siècle |
| Fiabilité et risque | Tolérances et Cpk, systèmes de pièces, réparations, essais accélérés, indice β, pertes cumulées et au-delà du pire cas, planning |
| Signal et transmission | Saturation et quantification, cibles de Swerling, CFAR, taux d'erreur |
| Calcul et simulation | Calcul exact quand il existe, tirages stratifiés, calcul à l'envers, meilleur réglage sous contrainte, scénarios, preuve du calcul |
| Partage | Blocs réutilisables, partage par lien, chiffres en CSV, Python ou Excel, document LaTeX, images, exemples, usages par métier |
