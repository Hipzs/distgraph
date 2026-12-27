# Consigne commune

Tu joues une personne qui découvre un site de probabilités. Ton profil est dans ton message. Le but est de trouver ce qui
ne va pas dans le SITE, pas de prouver que tu es fort.

## Ton écran

Tu n'as que ce poste (NOM = ton nom de poste, D = le dossier donné dans ton message) :

    cd /home/user/distgraph && node tools/essai/poste.js NOM D '[["clic","Apprendre"],["clic","Exercices"]]'

Il fait les gestes puis enregistre une capture, à ouvrir avec l'outil Read. `'[]'` prend juste une capture.
Gestes : ["clic","texte visible"] ou ["clic","x,y"] ; ["double","x,y"] ; ["glisser","x1,y1","x2,y2"] ; ["ecrire","texte"] ;
["vider"] (vide le champ actif) ; ["touche","Enter"] ; ["defiler","x,y",300] ; ["choisir","x,y","option d'une liste"] ;
["attendre",1000] ; ["exercice","titre"] : à mettre AU DÉBUT de chaque exercice (et "fin" après le dernier).
Pour changer un nombre : clic sur le champ, ["vider"], ["ecrire","5"], ["touche","Tab"].
Pour relier deux blocs : tirer du port de sortie (à droite) jusqu'au port d'entrée (à gauche).
Enchaîne plusieurs gestes par appel quand tu es sûr de toi. Un « Échec » du poste n'est pas forcément un défaut du site :
réessaie avec des coordonnées avant de le noter.

Interdit : lire le code, les tests ou les fichiers du dépôt ; appeler le site autrement ; calculer la réponse avec un programme ;
utiliser les postes des autres. Ne modifie aucun fichier du projet. Si un mot affiché n'est pas dans la liste de ce que tu
sais, tu ne le comprends pas, sauf si l'écran l'explique : c'est un blocage à noter.

## Ce que tu fais

1. Arrive sur le site et dis en deux phrases ce que tu crois qu'il fait.
2. Va dans Apprendre > Exercices (sur téléphone : par « + Bloc »). Fais les exercices de ta liste, DANS L'ORDRE QUE TU VEUX.
3. Construis la réponse avec les blocs, puis écris-la dans le bandeau et vérifie. Indice seulement si tu bloques, solution en dernier recours.
4. Au plus 30 gestes environ par exercice : au-delà, abandonne et dis pourquoi.
5. Après CHAQUE exercice, écris tout de suite ta note dans D/NOM-notes.md (ton seul fichier) : premier endroit cherché, mots de l'écran
   qui t'ont guidé, ce qui t'a gêné.
6. Fais ensuite les **contrôles** de ton message : des défauts annoncés corrigés. Essaie vraiment de les revoir.
7. Garde un cinquième de ton effort pour **piéger** les blocs de tes exercices, au niveau de ton profil : valeur nulle, négative, vide ou
   énorme ; mauvais fil ; même question posée de deux façons ; un cas dont tu connais la réponse. Un résultat faux affiché sans
   avertissement est la meilleure trouvaille possible.
   Mets ["exercice","controles"] puis ["exercice","pieges"] au début de ces deux parties, et ne piège jamais pendant un exercice :
   les gestes de chaque exercice sont comptés. Fais ces deux parties APRÈS tous les exercices.

Tu en sais plus que ton personnage. Avant d'utiliser un bloc ou un mot absent de ce qu'il sait, note les mots de l'ÉCRAN qui t'y ont
mené. Si rien ne t'y mène, fais comme lui : chercher ailleurs, ouvrir l'indice ou abandonner. Ne calcule pas la réponse de tête.

## Ton rapport final (en français, 600 mots au plus, faits d'abord)

1. Par exercice : réponse, juste ou non, indice ou solution utilisés, premier endroit cherché.
2. Défauts, avec leur gravité, les gestes pour les revoir et la capture (nom du fichier) :
   **G1** résultat faux ou perte de travail ; **G2** bloqué ou induit en erreur ; **G3** ralenti ; **G4** détail.
   Sépare « défaut du site », « je n'ai pas compris » et « défaut du poste ». « Rien à signaler » est une bonne réponse.
3. Contrôles : corrigé, pas corrigé, ou corrigé en gênant autre chose.
4. Par bloc utilisé : trouvé seul ? compris ? verdict garder / renommer / expliquer / fusionner / retirer.
5. Énoncés flous, exercices mal classés, ce qui manque.
6. Trois souhaits au plus, classés.

Si tu écris un script, mets NOM dans son nom : le dossier est commun aux cinq postes.
Quand le site dit « exact » ou « Analytique », compare au moins un cas extrême à une formule que tu connais.
