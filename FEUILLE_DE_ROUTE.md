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

Déjà là : deux exemples sans guidage, celui du premier lancement (dés) et « Exemple : détection ».

### 4. Page d'accueil et mode simple (2/10)

- [ ] Page d'accueil claire, avec la phrase du but.
- [ ] Mode simple qui masque les options avancées.

## Pour plus tard

- [ ] **Mise à jour bayésienne** : partir d'une loi a priori, ajouter des mesures, obtenir la loi a posteriori.
- [ ] **Estimation** : à partir de n mesures, l'intervalle de confiance d'un paramètre et la précision atteignable.
- [ ] **Queues et événements rares** : estimer des probabilités très faibles, que la simulation simple rate.
- [ ] **Processus dans le temps** : marche aléatoire, bruit corrélé, chaîne de Markov.
- [ ] **Bloc « Courbe », la suite** : carte en couleurs selon deux variables, et un résultat tracé contre un autre (Pd contre Pfa).

## Fait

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
