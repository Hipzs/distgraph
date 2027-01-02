# Feuille de route

> distgraph rend le calcul de probabilités visuel et exact : assez simple pour apprendre,
> assez puissant pour les usages professionnels.

Les actions à faire sont numérotées dans l'ordre conseillé : « fais la 3 » suffit.
Une action terminée passe dans « Déjà fait » et perd son numéro ; les autres gardent le leur.

## À faire

| N° | Action | En une phrase | Origine |
|---|---|---|---|
| 1 | Dire pourquoi un bloc est simulé | Et, si possible, quel montage serait exact (« A > 10·B » plutôt que « A ÷ B > 10 »). | essais |
| 2 | Test unilatéral | La puissance d'un test est bilatérale. Ajouter le choix « dans un seul sens ». | essais |
| 3 | Marge d'erreur des essais accélérés | Un intervalle de confiance sur la durée de vie prolongée. | essais |
| 4 | Leçons d'une minute | Le site montre quoi toucher, attend que ce soit fait, puis explique ; du dé aux cas avancés. Un premier exercice guidé existe déjà. | note 5/10 |
| 5 | Défis | Un but à atteindre, par exemple « dépasser 10 une fois sur quatre », vérifié automatiquement. Les exercices vérifient déjà une réponse, pas encore un but. |  |
| 6 | Deviner avant de voir | L'outil demande ton avis, puis montre la réponse à côté. |  |
| 7 | Page d'accueil | Une première page dit en une phrase à quoi sert l'outil et propose par où commencer. | note 2/10 |
| 8 | Mode simple | Un bouton cache les blocs et les réglages avancés. | note 2/10 |
| 9 | Corrélation exacte des petits cas | Deux dés, un dé et le total : une énumération suffit, au lieu d'une simulation. | essais |
| 10 | Vrai taux de bits faux | Avec le code de Gray, juste aussi quand le signal est très faible. | essais |
| 11 | Planning en colonnes | Une vraie saisie en tableau, surtout au téléphone. | essais |

« note » : donnée par le propriétaire du projet. « essais » : demandée pendant les essais (`METHODE_TEST.md`). « autres sites » : idée venue de sites comparables.

## Mis de côté

- **Tirer au hasard sous les yeux** : l'apport n'est pas convaincant.
- **Un bloc « Pièce »** : la loi binomiale le fait déjà.
- **Écart-type connu ou estimé** : « Intervalle de confiance » affiche déjà les deux valeurs.

## Déjà fait

### Lois et mesures

- **Avis d'expert** : créer une loi à partir de trois valeurs : pessimiste, probable, optimiste.
- **Loi dessinée au doigt** : tracer une courbe à la main, qui devient une source.
- **Apprendre des mesures (bayésien)** : tu pars d'une idée de départ, tu ajoutes des mesures, et la loi se corrige toute seule.
- **Précision d'une estimation** : dire à combien près on connaît un paramètre après n mesures, et combien il en faut.
- **Durées de vie incomplètes** : trouver la loi des pannes même quand certaines pièces marchent encore à la fin de l'essai.
- **Vérifier ses prévisions** : comparer ce que le projet avait prévu à ce qui s'est passé, et dire s'il était trop optimiste.
- **Échanger avec Excel** : importer et exporter des lois pour les utiliser dans un tableur ou un autre logiciel.

### Apprentissage sur des données

- **Lois géométrique, hypergéométrique et khi-deux** : le nombre d'essais avant un succès ; un tirage sans remise ; une somme de carrés de lois normales.
- **Exemple « test médical »** : un projet tout prêt montre pourquoi un test positif se trompe souvent quand la maladie est rare.
- **Tableau de données et régression linéaire** : coller ou importer un tableau, puis prédire un nombre avec toute sa marge.
- **Régression logistique et qualité d'un modèle** : prédire oui ou non, et mesurer les erreurs sur des lignes jamais vues.
- **Bayésien naïf, groupes cachés, bootstrap** : reconnaître une catégorie, retrouver des groupes mélangés, dire à combien près on connaît un résultat.

### Calculs et blocs

- **Loi conditionnelle calculée** : la loi de X sachant la condition s'écrit elle-même, et X > Y ou X + Y > 2 se calculent sans simulation. La densité est écrite en entier. Sommes, produits et quotients de lois continues indépendantes aussi.
- **Entrées liées, quelles que soient les lois** : quand deux entrées partagent un tirage (X et X + Z), le résultat est calculé case par case au lieu d'être simulé, jusqu'à trois tirages de départ. Étiquette « Calcul numérique », juste à environ 0,002 près.
- **Loi conditionnelle à un seuil** : la condition se règle dans le bloc, et sa deuxième sortie la donne à d'autres blocs. Un avertissement signale une condition sans lien avec X.
- **Formule libre** : un bloc où tu écris ta propre formule, par exemple `P*V/(R*T)`, au lieu d'enchaîner dix blocs.
- **Brancher son propre calcul** : coller les résultats de son calcul, point par point, dans « Fonction donnée par points ». Un programme extérieur ne se branche pas.
- **Lier des entrées** : dire que deux sources varient ensemble, quelle que soit leur loi, au lieu de les croire indépendantes.
- **Et, ou, non** : combiner des conditions avec des blocs clairs, au lieu de passer par minimum et maximum.
- **Comparer « entre » et « hors de »** : une seule question au lieu de deux comparaisons et d'une union.
- **Étendue d'un échantillon** : « Étendue » parmi les résumés d'un vecteur.
- **Évolution dans le temps** : suivre une quantité pas à pas : marche au hasard, bruit qui a de la mémoire, états qui s'enchaînent.
- **Nommer les états d'une chaîne** : « soleil », « pluie » au lieu de 1 et 2 dans la chaîne de Markov.
- **File d'attente** : prévoir l'attente quand les demandes arrivent au hasard sur un nombre limité de serveurs.

### Comprendre un résultat

- **Les fonctions des formules** : Φ, φ, Γ, F₁, f_X… sont expliquées dans le panneau Résultat, avec la formule de chaque entrée.
- **Blocs en amont** : choisir un bloc fait briller tous ceux dont il dépend.
- **Le résultat en français** : une phrase sous les chiffres, « environ 2 fois sur 3, tu obtiens entre 126 et 174 ».
- **Lire une barre d'un toucher** : toucher un dessin, sur le bloc ou dans le panneau, donne la probabilité de la valeur touchée.
- **Calcul à l'envers** : tu donnes le résultat voulu (une probabilité, un quantile, une moyenne) et l'outil trouve les réglages qui y mènent.
- **Meilleur réglage sous contrainte** : chercher le réglage le moins cher qui garde le risque sous une limite.
- **D'où vient l'incertitude** : un classement montre quelle entrée fait le plus varier le résultat, donc quoi améliorer d'abord.
- **Hasard ou ignorance** : séparer ce qui varie vraiment de ce qu'on connaît mal, et montrer les deux sur la courbe.
- **Budget d'incertitude de mesure** : un tableau dit ce que chaque source d'erreur apporte, avec l'intervalle à 95 % demandé par la norme GUM.
- **Carte en couleurs** : montrer un résultat selon deux variables à la fois, ou un résultat contre un autre.
- **Comparer des scénarios** : garder plusieurs jeux de réglages d'un même projet et lire leurs résultats côte à côte.
- **Preuve du calcul** : noter la version, la graine et le nombre de tirages, et dire si la simulation a assez tourné.
- **Unités** : écrire 5 mV ou 3 km, et refuser d'additionner des volts et des mètres.

### Risque et décision

- **Événements très rares** : estimer des chances comme une sur un milliard, que la simulation simple ne voit jamais.
- **La crue du siècle** : estimer, à partir de relevés, la valeur dépassée une fois tous les cent ans.
- **Pertes cumulées** : additionner un nombre inconnu de sinistres de taille inconnue, et lire la perte du pire cas.
- **Au-delà du pire cas** : donner la perte moyenne quand la limite est dépassée, pas seulement la limite.
- **Décider avec des coûts** : trouver le meilleur choix quand se tromper dans un sens coûte plus cher que dans l'autre.
- **Durée et coût d'un projet** : enchaîner des tâches incertaines et lire la date et le budget tenus 8 fois sur 10.
- **Arrêter un essai au bon moment** : regarder les résultats en cours de route sans fausser la conclusion.
- **Citer Bayes dans « Rapport de vraisemblance »** : le bloc s'appelle « Rapport de vraisemblance (Bayes) ».

### Industrie et fiabilité

- **Tolérances de fabrication** : donner une limite basse et une limite haute, et lire le taux de rebut et l'indice Cpk.
- **Panne d'un système** : mettre des pièces en série, en parallèle ou « 2 sur 3 », et lire la durée de vie de l'ensemble.
- **Résistance contre charge** : comparer ce qu'un ouvrage supporte à ce qu'il subit, et lire l'indice de sûreté β.
- **Pannes et réparations** : lire la part du temps où un système marche quand on répare ce qui casse.
- **Essais accélérés** : déduire la durée de vie normale d'essais faits plus chaud ou plus fort.

### Signal et position

- **Cibles qui scintillent** : calculer la détection quand l'écho varie (modèles de Swerling) et qu'on cumule plusieurs impulsions.
- **Seuil qui suit le bruit** : régler le seuil d'après les cases voisines (CFAR), et mesurer ce que cela fait perdre.
- **Taux d'erreur d'une transmission** : compter les symboles mal reçus selon le bruit, pour chaque type de modulation.
- **Zone autour d'une position** : dessiner l'ellipse qui contient la vraie position 95 fois sur 100.

### Lecture et confort

- **Document explicatif** : un document LaTeX, écrit à partir du projet, explique chaque bloc, ses formules et ses calculs.
- **Exporter les chiffres** : moyennes, quantiles et probabilités de tous les blocs partent dans un tableau CSV ou en Python.
- **Simulation plus rapide** : mieux répartir les tirages, pour la même précision avec moins de calcul.
- **L'erreur de chaque chiffre simulé** : « ± » aussi pour l'écart-type et la médiane, et seulement les chiffres sûrs.
- **Moyenne et écart-type en clair** : écrire « moyenne » à côté de 𝔼, et l'écart-type sur le bloc.
- **Seuil en haut du panneau** : « Probabilité d'un seuil » est juste sous la moyenne.
- **Dire l'indépendance** : le panneau dit si les entrées sont indépendantes, ou quel tirage elles partagent.
- **Formule libre dans le ruban** : elle est visible juste après « Somme ».
- **Un seul nom par bloc** : le même nom sur le bouton et sur le bloc.
- **Ranger « dim »** : le réglage ne s'affiche que si on demande un vecteur.
- **Fils colorés dès le départ** : les fils ont leur couleur sans attendre le premier calcul.
- **Légende repliable sur téléphone** : la légende ne prend plus trois lignes en bas de l'écran.
- **Boutons autour du bloc** : « + » ajoute un bloc relié, et le bouton Scope trace la courbe, sur téléphone et ordinateur.
- **Affichage concis** : un bouton ne laisse sur chaque bloc que son nom et sa formule, ou son chiffre pour une probabilité ou un seuil ; le bloc touché s'ouvre en entier.
- **Téléphone à la manière de draw.io** : double toucher pour ajouter un bloc, « + » autour du bloc choisi, menu ☰.
- **Blocs affichés un par un** : chaque bloc apparaît dès que son calcul est prêt.
- **Blocs compacts** : sur la carte réduite, l'explication et la formule des blocs sont cachées.

### Exercices

- **Exercice zéro, guidé** : poser un bloc, tirer un fil, lire le résultat, pas à pas.
- **Exercices manquants** : sachant (lycée), deux variables liées, moyenne qui n'existe pas, événement rare.

## Tout ce que l'outil sait faire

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
| Apprentissage sur des données | Tableaux CSV et Excel, régressions linéaire et logistique, bayésien naïf, groupes cachés, bootstrap, qualité d'un modèle |
| Calcul et simulation | Calcul exact quand il existe, tirages stratifiés, calcul à l'envers, meilleur réglage sous contrainte, scénarios, preuve du calcul |
| Partage | Blocs réutilisables, partage par lien, chiffres en CSV, Python ou Excel, document LaTeX, images, exemples, usages par métier |
