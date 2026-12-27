# Tester distgraph avec des utilisateurs simulés

But : vérifier que chaque **bloc** est trouvable, compréhensible, juste et utile.
La méthode vaut pour un autre outil : remplacer « bloc » par « fonction » et « chapitre » par « partie de l'outil ».

Ce qu'elle ne fait pas : remplacer de vraies personnes. Les agents sont tous le même modèle ; leur accord prouve moins
qu'un blocage reproduit. Leur vraie force est de trouver ce qui cloche, pas de dire que tout va bien.

## 1. Préparer

- **Exercices** (`src/distgraph/exercises.py`, page « Exercices » du site) : une question concrète qui ne nomme pas le bloc,
  un niveau, un indice, une solution. La réponse est recalculée sans distgraph dans `tests/test_exercises.py`.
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

1. Une vague porte sur un ou deux chapitres. Chaque agent est neuf : il n'a rien vu des vagues précédentes.
2. Il n'utilise que l'écran, par `tools/essai/poste.js` : regarder, cliquer, tirer, taper. Ni code, ni calcul à côté.
3. Il choisit l'ordre des exercices de son niveau, et peut abandonner.
4. L'indice, puis la solution, seulement s'il est bloqué : il le note.
5. Après chaque exercice : réponse, premier endroit où il a cherché, blocages, ce qu'il aurait aimé voir avant.
6. À la fin : l'ordre idéal des exercices, un avis sur chaque bloc utilisé, cinq souhaits au plus.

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
| Résultat faux ou défaut revu à l'écran par celui qui corrige | corrigé tout de suite, avec un test |
| Texte ou emplacement peu clair | corrigé si deux profils butent dessus |
| Nouvelle fonction, bloc à fusionner ou à retirer | noté avec les votes ; **le propriétaire du projet décide** |
| Goût d'un seul agent | noté, rien de plus |

Un vote compte pour un profil, pas pour un agent : lycée ordinateur et lycée téléphone font une voix.

## 6. S'arrêter

De nouveaux agents refont les témoins. On passe au chapitre suivant quand une vague n'apporte plus de blocage important,
ou après trois vagues.

## Vagues

Les résultats sont ajoutés ici.
