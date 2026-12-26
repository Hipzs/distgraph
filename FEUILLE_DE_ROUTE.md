# Feuille de route

## But

> distgraph rend le calcul de probabilités visuel et exact : assez simple pour apprendre,
> assez puissant pour les usages professionnels.

Le projet cherche l'équilibre entre l'enseignement et l'usage professionnel, pour le plus grand nombre.
Les domaines particuliers, comme la détection, servent d'exemples et n'apparaissent pas dans la description.

## Priorités

| Ordre | Chantier | Note |
|---|---|---|
| 1 | Fiche explicative générée depuis le graphe | 8/10 |
| 2 | Blocs professionnels et export | 7/10 |
| 3 | Exemples guidés | 5/10 |
| 4 | Page d'accueil et mode simple | 2/10 |

### 1. Fiche explicative générée depuis le graphe (8/10)

Expliquer ce que fait un graphe, dans un document LaTeX compilable.

- [ ] Résumé : les grandes entrées et les grandes sorties du graphe.
- [ ] Explication de tous les blocs, des entrées vers les sorties.
- [ ] Formules de probabilité de chaque bloc.
- [ ] Développement des calculs, étape par étape.

Déjà là : la formule et l'espérance en LaTeX des résultats exacts (`x.formula()`, `x.mean_formula()`),
et l'ordre des blocs (`Graph.order()`). Les développements et l'assemblage en document sont à écrire.
À prévoir : un bloc simulé n'a pas de formule exacte, la fiche doit le dire.

### 2. Blocs professionnels et export (7/10)

- [ ] Blocs prêts à l'emploi : lois usuelles, seuils, probabilités de dépassement.
- [ ] Export des résultats en Python ou en CSV.

Déjà là : 15 lois dans le bloc « Source », les blocs « Seuil », « Comparer » et « Test de détection »,
le script Python équivalent au graphe et le CSV des tirages.
À préciser : les blocs qui manquent, et l'export des résultats eux-mêmes (moyennes, quantiles, probabilités).

### 3. Exemples guidés (5/10)

- [ ] Parcours pas à pas, du lancer de dés aux cas avancés.

Déjà là : le menu « Exemples », treize projets tout prêts avec une explication chacun.

### 4. Page d'accueil et mode simple (2/10)

- [ ] Page d'accueil claire, avec la phrase du but.
- [ ] Mode simple qui masque les options avancées.

## Découvrir

Aider un débutant à comprendre les distributions.

- [ ] **Lancer pour de vrai** : un bouton « Tirer » ; les valeurs tombent une par une et l'histogramme se rapproche de la courbe.
- [ ] **Le résultat en phrase** : « environ 2 fois sur 3, tu obtiens entre 5 et 9 », à côté des chiffres.
- [ ] **Devine d'abord** : répondre avant de voir le résultat, puis comparer.
- [ ] **Leçons courtes** : 5 à 8 étapes d'une minute, où le site montre quoi toucher et attend que ce soit fait.
- [ ] **Défis** : « règle le dé pour dépasser 10 une fois sur quatre », avec validation automatique.
- [x] **Quelle loi choisir ?** : quelques questions simples qui mènent à la bonne loi.
- [x] **Fiche de chaque loi** : un exemple courant, l'effet de chaque réglage, les lois voisines.
- [x] **Lexique** : les mots du panneau de détail s'expliquent d'un toucher.

## Pour plus tard

- [ ] **Mise à jour bayésienne** : partir d'une loi a priori, ajouter des mesures, obtenir la loi a posteriori.
- [ ] **Estimation** : à partir de n mesures, l'intervalle de confiance d'un paramètre et la précision atteignable.
- [ ] **Queues et événements rares** : estimer des probabilités très faibles, que la simulation simple rate.
- [ ] **Processus dans le temps** : marche aléatoire, bruit corrélé, chaîne de Markov.
- [ ] **Bloc « Courbe », la suite** : carte en couleurs selon deux variables, et un résultat tracé contre un autre (Pd contre Pfa).
- [ ] **Mélange de lois** : par exemple 90 % de bruit normal et 10 % de pics, avec les proportions réglables.
- [ ] **Saturation et quantification** : l'effet d'un convertisseur analogique-numérique sur un signal.
- [ ] **Loi dessinée au doigt** : tracer la courbe, qui devient une source.
- [ ] **D'où vient l'incertitude** : la part de chaque entrée dans la variation du résultat.
- [ ] **Calcul à l'envers** : trouver l'entrée qui donne la sortie voulue.
- [ ] **Décision avec des coûts** : le meilleur seuil quand une fausse alarme et un raté ne coûtent pas pareil.
- [ ] **Seuil adaptatif (CFAR)** : un seuil radar qui suit le bruit voisin.
- [ ] **Fiabilité** : durée de vie d'un système dont les pièces sont en série ou en parallèle.

## Fait

- [x] Bloc « Scope d'une loi » : PDF, CDF, queue, quantiles, taux de risque et nombres clés.
- [x] Photo du projet et image de chaque graphique.
- [x] Bloc « Deux variables ensemble » : nuage, corrélation, part expliquée.
- [x] Lois de Student, Weibull, Rayleigh, Rice, Nakagami et K.
- [x] Bloc « Courbe » : un résultat selon une variable, avec une courbe par valeur d'une deuxième.
- [x] Blocs composés : entrées, sorties, réglages, librairie personnelle.
- [x] Partage d'un projet par un simple lien.
- [x] Bloc « Curseurs » pour les variables choisies, avec les courbes qui suivent.
- [x] Bloc « Scope » : plusieurs distributions sur le même graphique.
- [x] Import de mesures (CSV) et recherche de la loi qui leur ressemble.

## À décider

- Colorer les fils dès le lancement, au lieu de les afficher gris jusqu'au premier calcul (pas encore noté).
