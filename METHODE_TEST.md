# Tester distgraph avec des utilisateurs simulés

But : vérifier que chaque **bloc** est trouvable, compréhensible, juste et utile.
La méthode vaut pour un autre outil : remplacer « bloc » par « fonction » et « chapitre » par « partie de l'outil ».

Ce qu'elle ne fait pas : remplacer de vraies personnes. Les agents sont tous le même modèle ; leur accord prouve moins
qu'un blocage reproduit. Leur vraie force est de trouver ce qui cloche, pas de dire que tout va bien.

## 1. Préparer

- **Exercices** (`src/distgraph/exercises.py`, page « Exercices » du site) : une question concrète qui ne nomme pas le bloc,
  un niveau, un indice, une solution. La réponse est recalculée sans distgraph dans `tests/test_exercises.py`.
- **Réglages** : jamais ceux que le bloc propose d'origine, sinon la réponse est donnée.
- **Couverture** : chaque bloc du chapitre testé sert dans au moins un exercice (vérifié par le même test).
- **Témoins** : `au-moins-un-six`, `tailles`, `trajet`, `franchise`, `deux-signaux`. Leur énoncé ne change jamais :
  c'est avec eux que l'on compare deux vagues.

## 2. Les profils

Chaque profil a une liste de ce qu'il sait. Tout autre mot doit être expliqué **par l'écran** ; sinon, c'est un blocage à noter.

| Profil | Sait | Écran |
|---|---|---|
| Collège | fractions, pourcentages, moyenne, dé, pile ou face | ordinateur |
| Lycée | + événement, « sachant », loi binomiale, espérance, écart-type | ordinateur, téléphone |
| Licence | + densité, lois normale, uniforme, exponentielle, Poisson, indépendance | ordinateur |
| Master | + mélange, loi conditionnelle, convolution, transformation, Monte Carlo | ordinateur |
| Expert | tout le domaine ; compare avec Python, R ou @RISK | ordinateur, téléphone |

## 3. Le déroulement d'une vague

La consigne commune est `tools/essai/CONSIGNE.md` : la même pour tous, d'une vague à l'autre. Le message de chaque agent ne donne que
son profil, son poste, ses exercices et ses contrôles.

1. **Portée** : un à quatre chapitres. Cinq agents au plus, tous neufs. Trois ou quatre nouveaux exercices chacun, plus un témoin.
2. **Écran seul**, par `tools/essai/poste.js` : regarder, cliquer, tirer, taper. Ni code, ni calcul à côté.
3. **Exercices** dans l'ordre que l'agent veut, avec droit d'abandonner. Indice, puis solution, seulement s'il est bloqué.
4. **Contrôles** : il essaie de revoir deux ou trois défauts corrigés à la vague d'avant.
5. **Pièges** : un cinquième de son effort pour faire mentir l'outil.
6. **Notes** après chaque exercice, pas à la fin : le premier endroit cherché s'oublie vite.

« Rien à signaler » est une bonne réponse. Un reproche sans écran ni gestes pour le revoir ne compte pas.

## 4. Mesurer

`python tools/essai/bilan.py <dossier>` compte les gestes, les ratés et le temps de chaque exercice d'après le journal,
pas d'après le récit de l'agent. Pour chaque bloc, quatre questions :

| Question | Oui si |
|---|---|
| Trouvé ? | trouvé sans indice |
| Compris ? | son usage est expliqué juste, avec des mots du niveau |
| Juste ? | la bonne réponse sort |
| Utile ? | faire sans lui serait plus long |

Verdict : garder, renommer, expliquer, fusionner ou retirer.

## 5. Corriger entre deux vagues

| Ce qui remonte | Décision |
|---|---|
| **G1**, résultat faux ou travail perdu ; **G2**, bloqué ou induit en erreur : défaut revu à l'écran par celui qui corrige | corrigé tout de suite, avec un test |
| Texte ou emplacement peu clair | corrigé si deux profils butent dessus |
| Nouvelle fonction, bloc à fusionner ou à retirer | noté avec les votes ; **le propriétaire du projet décide** |
| Goût d'un seul agent | noté, rien de plus |

Avant de publier une correction d'affichage : refaire l'essai avec des variables et celui du téléphone. Deux corrections sur
vingt avaient cassé autre chose.

Un vote compte pour un profil, pas pour un agent : lycée ordinateur et lycée téléphone font une voix.

## 6. S'arrêter

De nouveaux agents refont les témoins. On passe au chapitre suivant quand une vague n'apporte plus de blocage important,
ou après trois vagues.

## Vagues

### Vague 1, pilote : lois, opérations, événements (7 agents, 18 exercices)

41 exercices faits, 41 réussis. La réussite ne départage donc rien : ce sont les gestes, le premier endroit cherché et les
défauts qui renseignent. Il fallait 11 à 65 gestes par exercice, et 40 à 60 % de plus au téléphone qu'à l'ordinateur pour
les mêmes exercices.

| Défaut confirmé | Vu par | Corrigé |
|---|---|---|
| « Formule exacte » des lois normales affichée pour des exponentielles | 2 experts | la vraie intégrale |
| Moyenne infinie d'un quotient affichée 21,68 | master, experts | « pas de moyenne », et pourquoi |
| Événement jamais vu en simulation : « 0 % » | expert | « < 1,5 × 10⁻⁵ » |
| Un dé branché dans « Et, ou » : « 100 % » | collège | refusé, avec quoi faire |
| Ctrl+A dans un champ de texte, puis Effacer : tous les blocs supprimés | licence, expert | agit sur le texte |
| Bouton « Exercice suivant » illisible | tous | lisible |
| Nouveau bloc à gauche de ce qu'il lit, ou caché sous le bandeau | tous | à droite, visible |
| `-1,39e-16` au lieu de 0 ; `P(1 = 0)` ; A et B inversés avec « < » ; entrée et sortie toutes deux X | 5 | corrigés |
| La recherche ignore « multiplier », « dépasser », « appels » | lycée | mots courants ajoutés |
| Exercices difficiles à trouver sur téléphone, réponse perdue en changeant d'onglet | téléphones | en haut de « + Bloc », réponse gardée |

Ce que la vague change dans la méthode :

- **Les agents en savent plus que leur profil** (le collégien a vite trouvé la binomiale). Leur avis sur la difficulté vaut peu ;
  leurs captures et leurs journaux valent beaucoup.
- **Un énoncé ne doit pas reprendre les réglages d'origine d'un bloc** : la réponse sortait sans rien régler (10 pièces, 3 appels).
- **Les pièges sont utiles** : une erreur courante (« ≥ » pour « > », le contraire) a maintenant sa propre explication.
- Le titre du témoin `trajet` était contraire à sa question ; il a changé, pas son énoncé.

### Vague 2 : vérifier les corrections (3 agents neufs)

16 exercices faits, 16 réussis. Nombre de gestes sur les exercices communs aux deux vagues :

| Profil | Vague 1 | Vague 2 | Lecture |
|---|---|---|---|
| Lycée, téléphone (4 exercices) | 136 | 103 | un quart de moins ; la recherche et la place des blocs aident |
| Collège, ordinateur (3 exercices) | 82 | 84 | pas de changement |
| Master, ordinateur (4 exercices) | 130 | 162 | non comparable : on lui demandait cette fois de tout vérifier |

Un seul agent par case : ces écarts donnent une direction, pas une mesure.

| Défaut confirmé | Vu par | Corrigé |
|---|---|---|
| Normale(0, 1) > 9 : « 0 %, exact » | master | la queue droite est calculée directement ; sans calcul sûr, le bloc simule et donne une borne |
| « Trouver un réglage » vise une moyenne qui n'existe pas | master | refusé |
| Densité d'un quotient écrasée par sa queue | master, experts (vague 1) | dessin centré, part laissée dehors annoncée |
| Même fil sur A et B : A < A simulé | master | 0 ou 1, exact |
| Lettres X et Y du développement inversées avec « < » | master | annoncées en tête |
| « Tout voir » disparu sur téléphone, **à cause d'une correction de la vague 1** | lycée | rétabli |
| Moyenne avec variables plus affichée, **à cause de l'action « Moyenne et écart-type en clair »** | contrôle interne | rétablie |
| Exemple gris du champ égal à une mauvaise réponse | collège | neutre |

Ce que la vague change dans la méthode :

- **Deux corrections avaient cassé autre chose.** Après une correction d'affichage, refaire les essais du téléphone et ceux avec variables.
- **Demander de piéger l'outil rapporte plus que les exercices** : les trois défauts de calcul viennent de là.

### Vague 3 : échantillons, ordre, dépendance (5 agents)

21 exercices faits, 21 réussis, un seul indice ouvert. Les gestes ne sont pas comparables : les pièges étaient comptés avec les
exercices (consigne corrigée depuis).

| Gravité | Défaut confirmé | Vu par | Corrigé |
|---|---|---|---|
| G1 | « Pas de moyenne » oublié par le bloc suivant (somme, maximum, formule) | master | le poids des queues suit les fils (`tails.py`) |
| G1 | Écart-type infini affiché fini ; corrélation affichée alors qu'elle n'existe pas | master, expert | dit, ou refusé |
| G1 | Poisson(3) > 26 et Normale > 40 : « 0 %, exact » | master | la vraie chance, ou « < 10⁻²⁹⁹ » |
| G1 | Erreur d'un quantile simulé : ± 4 × 10⁻¹³ | expert | la vraie erreur |
| G1 | Au téléphone, un toucher près d'un fil le supprime | lycée | il faut toucher deux fois |
| G2 | Copule : corrélation réglée −0,9, obtenue −0,59, sans le dire | licence | la corrélation obtenue est affichée |
| G2 | Erreur type d'une corrélation deux fois trop petite hors du cas normal | expert | calculée sans supposer la loi normale |
| G2 | Le même dé branché plusieurs fois passe pour plusieurs dés | les 5 | le bloc le dit |
| G2 | Texte trop petit dès quatre blocs : **la correction de la vague 2 ne suffisait pas** | les 5 | blocs compacts dès trois, colonnes de trois lois |
| G3 | Onglet actif caché, « 1 000 » refusé, recherche sans « troisième » ni « corrélation », « minimum 1e-09 » | 2 à 3 | corrigés |

Ce que la vague change dans la méthode :

- **Les contrôles servent** : deux corrections annoncées ne tenaient pas (texte trop petit, onglet caché).
- **Un défaut corrigé à un endroit se retrouve un bloc plus loin.** Toujours demander : « et si on branche ce résultat ailleurs ? »
- **Compter à part** les gestes des exercices, des contrôles et des pièges.

### Vague 4 : tests, comparaison de lois, estimation (5 agents)

23 exercices faits, 23 réussis, deux indices ouverts, aucune solution.

| Gravité | Défaut confirmé | Vu par | Corrigé |
|---|---|---|---|
| G1 | Bayes : résultat faux dès que les mesures sont loin de l'idée de départ (7,7 au lieu de 15), dit « Analytique » | master, expert | calcul exact pour la loi normale, recherche au bon endroit pour les autres |
| G1 | Bayes sans mesure : courbe « après » en U | lycée, licence | la courbe reste celle de départ |
| G1 | Q-Q : corrélation calculée sur 200 points, dite « exacte » | expert | vraie valeur ; refus si l'écart-type est infini |
| G1 | Coût minimal : « agir toujours » quand les cas à trouver sont du côté bas | expert | le bon côté est choisi ; un seuil insuffisant est signalé |
| G1 | Intervalle annoncé à 95 % pour une loi très étalée | expert | la vraie confiance est donnée |
| G1 | « 41,5, 66,2 » lu comme quatre nombres | lycée | deux nombres |
| G1 | Poisson = 26 et panneau d'une loi : 0 % | master | la vraie petite chance |
| G1 | ROC, détection et Kolmogorov faux avec des dés | master | corrigés |
| G2 | Loi continue contre loi discrète : 0 % sans explication | expert tél. | expliqué |
| G2 | Un fil refusé ne dit rien | lycée | le message dit pourquoi |
| G3 | Annuler défait chaque frappe ; une loi ajoutée après le calcul se place dessous | expert tél., master | une modification, un Annuler ; la loi va à gauche |

Ce que la vague change dans la méthode :

- **Deux agents trouvent la même erreur par deux chemins** : c'est la meilleure confirmation. Garder deux profils avancés par chapitre.
- **« Exact » se vérifie** : toute étiquette « Calcul exact » doit être comparée à une formule connue, surtout loin du cas habituel.
- **Le nom des scripts** doit porter celui du poste : deux agents se sont écrasé un fichier.

### Vague 5 : processus, extrêmes, fiabilité, signal (5 agents)

24 exercices faits, 24 réussis, sans indice ni solution.

| Gravité | Défaut confirmé | Vu par | Corrigé |
|---|---|---|---|
| G1 | File presque saturée : attente deux fois trop courte (506 au lieu de 980) | licence, master | départ proche du régime établi, plus de files simulées |
| G1 | Markov, « À la longue » faux quand on peut rester bloqué dans un état | licence ×2, master | calculé depuis l'état de départ |
| G1 | Événement rare : 100 % pour A > A, et 100,47 % pour un quotient | expert tél. | 0 %, et jamais plus de 100 % |
| G1 | Essais accélérés : résultat absurde quand un seul niveau a des pannes | expert tél. | refusé, avec la raison |
| G1 | Pertes sans moyenne : une moyenne était affichée, et le bloc suivant l'utilisait | master | dit, et refusé plus loin |
| G1 | Période de retour d'un dé : « 6 est dépassé » | master | la vraie chance, avec un avertissement |
| G1 | Planning : une deuxième tâche précédente ignorée après un « ; » | licence tél. | lue |
| G1 | Écho radar : SNR nécessaire approché, et cumul coupé à 50 % à 80 dB | expert | calculé, et 700 fois plus rapide |
| G2 | Bayes bloqué sans message pour un nombre moyen très grand | master | calcul exact |
| G2 | Événement impossible : calcul sans fin | expert tél. | « Impossible », tout de suite |
| G2 | Avertissements visibles seulement dans le panneau | experts, master | rappelés sur le bloc |

### Ce que les cinq vagues ont appris

- **Les exercices sont presque toujours réussis.** Ils montrent si l'on trouve les blocs, mais ne trouvent presque plus d'erreurs de calcul.
- **Les pièges et les comparaisons à une formule trouvent les erreurs graves.** Pour la suite : moins d'exercices, plus de cas limites.
- **Une correction faite à un endroit laisse souvent le même défaut ailleurs** (bloc suivant, panneau, loi discrète) : le contrôle à la vague suivante est indispensable.
- **Les profils avancés trouvent les erreurs de calcul, les débutants les blocages** : garder les deux.
