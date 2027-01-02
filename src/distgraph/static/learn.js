// Apprendre : la fiche de chaque loi, le guide « Quelle loi choisir ? » et le lexique. Du texte et de petits dessins, aucun calcul.

/** life : où on la rencontre ; set : ce que change chaque réglage, avec trois valeurs à comparer ; near : lois voisines. */
export const LAWS = {
  die: { life: "Lancer un dé, tirer un numéro au hasard : chaque résultat a la même chance.", set: { sides: ["Plus il y a de faces, plus chacune est rare.", 4, 6, 12] },
    near: { uniform: "la même idée, mais avec toutes les valeurs entre deux bornes", table: "si les faces n'ont pas toutes la même chance" } },
  table: { life: "Un loto, un sondage, une petite liste d'observations : tu donnes les valeurs et leur poids.", set: { table: ["Chaque valeur, puis son poids. Un poids double rend la valeur deux fois plus fréquente."] },
    near: { die: "si toutes les valeurs ont la même chance" } },
  constant: { life: "Un prix affiché, une longueur connue : rien n'est laissé au hasard.", set: { value: ["Le nombre lui-même."] }, near: { normal: "si la valeur est connue à une erreur près" } },
  bernoulli: { life: "Une seule question à réponse oui ou non : la pièce tombe sur pile, le client achète, le test est positif.", set: { p: ["La chance d'obtenir oui, donc 1.", .2, .5, .8] }, near: { binomial: "pour compter les oui sur plusieurs essais" } },
  binomial: { life: "Sur 10 lancers de pièce, combien de fois pile ? Sur 200 pièces fabriquées, combien de défauts ?", set: { n: ["Plus d'essais : le nombre de succès monte et s'étale.", 5, 10, 20], p: ["La chance de réussir chaque essai : elle déplace toute la courbe.", .2, .5, .8] },
    near: { bernoulli: "avec un seul essai", poisson: "avec beaucoup d'essais et une chance minuscule", normal: "sa forme quand il y a beaucoup d'essais" } },
  geometric: { life: "Combien de lancers avant de faire un 6 ? Combien de clients avant la première vente ?", set: { p: ["La chance de réussir chaque essai. Plus elle est petite, plus il faut attendre.", .1, .2, .5] },
    near: { exponential: "la même attente, mesurée en temps et non en essais", binomial: "le nombre de succès, quand le nombre d'essais est fixé" } },
  hypergeometric: { life: "Le nombre d'as dans une main de 5 cartes, ou de pièces ratées parmi celles qu'on contrôle dans un lot.", set: { size: ["Le nombre d'objets en tout. Un lot très grand ressemble à un tirage avec remise.", 20, 52, 200], good: ["Le nombre de bons dans ce lot.", 2, 4, 10], n: ["Le nombre d'objets tirés, sans les remettre.", 3, 5, 10] },
    near: { binomial: "si on remet l'objet après chaque tirage" } },
  poisson: { life: "Le nombre d'appels reçus en une heure, de fautes dans une page, de buts dans un match.", set: { lam: ["Le nombre moyen d'événements. Quand il monte, la courbe se déplace, s'étale et devient symétrique.", 1, 3, 8] },
    near: { exponential: "le temps d'attente entre deux de ces événements", binomial: "s'il y a un nombre d'essais connu" } },
  normal: { life: "La taille des adultes d'un même sexe, une erreur de mesure : beaucoup de petites causes qui s'ajoutent.", set: { mu: ["Le centre : la courbe glisse sans changer de forme.", -2, 0, 2], sigma: ["L'étalement : deux tiers des valeurs sont à moins d'un écart-type du centre.", .5, 1, 2] },
    near: { student: "si les valeurs extrêmes sont plus fréquentes", lognormal: "si les causes se multiplient au lieu de s'ajouter" } },
  uniform: { life: "L'attente d'un bus qui passe toutes les 10 minutes quand on arrive au hasard : tout se vaut entre deux bornes.", set: { a: ["La plus petite valeur possible.", 0, .3, .6], b: ["La plus grande valeur possible.", 1, 2, 3] },
    near: { die: "la même idée avec des nombres entiers", beta: "entre 0 et 1, avec des valeurs plus probables que d'autres" } },
  extreme: { life: "La plus haute crue, le vent le plus fort ou la plus grosse charge de chaque année.", set: { loc: ["Le maximum d'une année ordinaire.", 80, 100, 120], scale: ["Plus elle est grande, plus les années se ressemblent peu.", 10, 20, 40], shape: ["Positive : des records sans limite. Négative : il y a un plafond.", -.3, 0, .3] },
    near: { normal: "pour une valeur ordinaire, pas un maximum", weibull: "pour la plus petite de beaucoup de valeurs" } },
  expert: { life: "La durée d'un chantier ou le prix d'un devis, quand on n'a que l'avis de quelqu'un.", set: { low: ["Rien, ou presque, en dessous.", 0, 1, 2], mode: ["La valeur jugée la plus probable.", 2.5, 4, 6], high: ["Rien, ou presque, au-dessus.", 5, 7, 12], kind: ["Les deux bouts sont des limites jamais dépassées, ou des valeurs dépassées une fois sur dix."] },
    near: { uniform: "si aucune valeur n'est plus probable", drawn: "pour dessiner toi-même la forme" } },
  drawn: { life: "Une loi que tu connais à l'œil : deux pics, un creux, une fin brusque.", set: { shape: ["Trace la courbe dans le bloc. Seule la forme compte, pas la hauteur."] },
    near: { expert: "si tu n'as que trois valeurs", table: "pour des valeurs séparées, avec leurs chances" } },
  exponential: { life: "Le temps avant le prochain appel ou la prochaine panne au hasard : avoir déjà attendu n'y change rien.", set: { mean: ["L'attente moyenne. Les attentes courtes restent toujours les plus probables.", .5, 1, 2] },
    near: { gamma: "l'attente de plusieurs événements de suite", weibull: "si le risque change avec l'âge", poisson: "le nombre d'événements pendant une durée" } },
  lognormal: { life: "Un salaire, le prix d'un logement, la durée d'un trajet : jamais négatif, avec quelques valeurs très grandes.", set: { mu: ["Déplace la médiane, qui vaut e puissance μ.", -.5, 0, .5], sigma: ["Plus il est grand, plus les très grandes valeurs sont fréquentes.", .25, .5, 1] },
    near: { normal: "c'est la loi de son logarithme", gamma: "positive aussi, avec moins de valeurs extrêmes" } },
  gamma: { life: "Le temps pour servir trois clients de suite, la pluie tombée en un mois.", set: { shape: ["Le nombre d'attentes ajoutées. Petite : très penchée. Grande : presque une cloche.", 1, 2, 5], scale: ["Étire la courbe vers la droite sans changer sa forme.", .5, 1, 2] },
    near: { exponential: "avec une forme de 1", normal: "sa forme quand elle est grande", weibull: "une autre loi pour les durées" } },
  chi2: { life: "L'écart total entre ce qu'on attendait et ce qu'on observe : est-ce le hasard, ou autre chose ?", set: { df: ["Le nombre de carrés ajoutés. La moyenne vaut ce nombre.", 1, 3, 8] },
    near: { gamma: "une gamma de forme k/2 et d'échelle 2", normal: "la loi de chaque valeur, avant le carré" } },
  beta: { life: "Une proportion mal connue : le taux de réussite d'un joueur, la part de clients satisfaits.", set: { a: ["Plus il est grand, plus la courbe est poussée vers 1.", 1, 2, 5], b: ["Plus il est grand, plus la courbe est poussée vers 0.", 1, 2, 5] },
    near: { uniform: "avec α = β = 1", binomial: "le nombre de succès, quand la proportion est connue" } },
  student: { life: "Une moyenne calculée sur peu de mesures, la variation d'un cours en bourse.", set: { df: ["Petit : beaucoup de valeurs extrêmes. Grand : presque une gaussienne.", 1, 4, 30], loc: ["Le centre de la courbe.", -2, 0, 2], scale: ["L'étalement.", .5, 1, 2] },
    near: { normal: "sa forme quand les degrés de liberté sont nombreux" } },
  weibull: { life: "La durée de vie d'une ampoule ou d'un roulement, la vitesse du vent.", set: { shape: ["Sous 1 : les pannes arrivent surtout au début. À 1 : au hasard. Au-dessus : elles viennent avec l'usure.", .8, 1.5, 4], scale: ["La durée typique : elle étire la courbe.", .5, 1, 2] },
    near: { exponential: "avec une forme de 1", rayleigh: "avec une forme de 2" } },
  rayleigh: { life: "La distance au centre d'une cible quand on vise bien mais qu'on tremble autant dans les deux sens ; le niveau d'un bruit radio.", set: { power: ["La moyenne du carré : elle étire la courbe.", .5, 1, 3] },
    near: { rice: "si l'on vise à côté du centre", complex_normal: "c'est son module", weibull: "avec une forme de 2" } },
  rice: { life: "Le niveau reçu quand un signal fixe s'ajoute au bruit : une radio en vue directe de l'antenne.", set: { amplitude: ["Le signal. Près de 0, il ne reste que le bruit.", .1, 2, 4], var: ["La puissance du bruit : elle étale la courbe.", .3, 1, 3] },
    near: { rayleigh: "sans signal", normal: "sa forme quand le signal est fort" } },
  nakagami: { life: "Le niveau reçu par un téléphone en ville, où le signal rebondit sur les murs.", set: { shape: ["Petite : le signal s'évanouit souvent. Grande : il est stable.", .5, 1, 4], power: ["La puissance moyenne reçue : elle étire la courbe.", .5, 1, 3] },
    near: { rayleigh: "avec une forme de 1", rice: "un modèle proche, avec un trajet direct", gamma: "c'est la loi de son carré" } },
  k_law: { life: "L'écho de la mer vu par un radar : un bruit qui enfle et retombe avec les vagues.", set: { shape: ["Petite : des pics fréquents. Grande : un bruit régulier.", .5, 1, 10], power: ["La puissance moyenne : elle étire la courbe.", .5, 1, 3] },
    near: { rayleigh: "sa forme quand le bruit est régulier" } },
  complex_normal: { life: "Le bruit d'un récepteur radio : une flèche dont la longueur et la direction sont au hasard.", set: { var: ["La puissance du bruit : elle étale le nuage.", .3, 1, 3], re: ["Déplace le nuage à l'horizontale.", -2, 0, 2], im: ["Déplace le nuage à la verticale.", -2, 0, 2] },
    near: { rayleigh: "la loi de son module", modulus: "si la longueur est fixe et la direction au hasard" } },
  modulus: { life: "Une onde de force connue dont on ignore le décalage, ou les symboles d'une transmission numérique.", set: { radius: ["La longueur de la flèche.", 1, 2, 3], phase: ["Toutes les directions, ou seulement M directions régulières."], m: ["Le nombre de directions, si la phase est limitée à M."] },
    near: { complex_normal: "si la longueur est au hasard aussi" } },
  vector: { life: "Plusieurs mesures liées prises ensemble : la température de villes voisines, les antennes d'un réseau.", set: { kind: ["Des nombres réels ou complexes."], corr: ["Mesures indépendantes, ou liées par une matrice."], n: ["Le nombre de mesures."], var: ["L'étalement de chaque mesure."], cov: ["Comment les mesures varient ensemble."], mean: ["Le centre de chaque mesure."] },
    near: { normal: "avec une seule mesure réelle" } },
};

/** Chaque question mène à une autre question ou à des lois, la plus indiquée d'abord. */
export const ASK = {
  start: { q: "Que veux-tu représenter ?", a: [["Un nombre d'objets ou de fois", "Des personnes, des appels, des succès : 0, 1, 2, 3…", "count"], ["Une mesure", "Une taille, une durée, un prix, une proportion", "measure"], ["Une réponse oui ou non", "Pile ou face, malade ou non", ["bernoulli"]], ["Un signal ou un bruit radio", "Un niveau reçu, une onde", "radio"]] },
  count: { q: "D'où vient ce nombre ?", a: [["Je compte les succès sur un nombre d'essais connu", "Combien de pile sur 10 lancers", ["binomial"]], ["Je compte ce qui arrive pendant une durée", "Combien d'appels en une heure", ["poisson"]], ["Je compte les essais jusqu'au premier succès", "Combien de lancers avant un 6", ["geometric"]], ["Je tire sans remettre dans un lot", "Combien d'as dans une main de cartes", ["hypergeometric"]], ["C'est un tirage où tout a la même chance", "Un dé, un numéro", ["die"]], ["Je connais les valeurs et leurs chances", "Un loto, un sondage", ["table"]]] },
  measure: { q: "À quoi ressemble cette mesure ?", a: [["Elle tourne autour d'une valeur centrale", "Autant au-dessus qu'au-dessous", "centre"], ["Une durée ou une attente", "Avant un appel, avant une panne", "wait"], ["Un montant toujours positif", "Avec parfois une valeur très grande", ["lognormal", "gamma"]], ["Une proportion", "Entre 0 et 1, ou entre 0 et 100 %", ["beta"]], ["Une somme d'écarts au carré", "Dans un test, entre l'attendu et l'observé", ["chi2"]], ["Je sais seulement qu'elle est entre deux bornes", "Aucune valeur n'est favorisée", ["uniform"]], ["Le plus grand de beaucoup de valeurs", "La crue ou le vent le plus fort de l'année", ["extreme"]], ["Quelqu'un m'a donné trois valeurs", "Au mieux, probable, au pire", ["expert"]], ["Je sais seulement dessiner sa forme", "Tu traces la courbe au doigt", ["drawn"]]] },
  centre: { q: "Les valeurs très éloignées du centre sont-elles fréquentes ?", a: [["Non, elles sont très rares", "Une taille, une erreur de mesure", ["normal"]], ["Oui, il y en a de temps en temps", "La bourse, ou une moyenne sur peu de mesures", ["student"]]] },
  wait: { q: "Le risque que ça s'arrête change-t-il avec le temps ?", a: [["Non, avoir attendu n'y change rien", "Le prochain appel", ["exponential"]], ["Oui, à cause de l'usure ou des défauts de jeunesse", "Une ampoule, une machine", ["weibull"]], ["J'attends plusieurs événements de suite", "Servir trois clients", ["gamma"]]] },
  radio: { q: "Que regardes-tu ?", a: [["Le bruit lui-même, en complexe", "Avant de prendre le module", ["complex_normal"]], ["Une onde de force connue", "Sa phase est au hasard, ou parmi quelques-unes", ["modulus"]], ["Le niveau du bruit seul", "Le module, sans signal", ["rayleigh"]], ["Le niveau d'un signal dans le bruit", "Avec un trajet direct", ["rice"]], ["Un niveau qui s'évanouit par moments", "Un téléphone en ville", ["nakagami"]], ["L'écho de la mer ou du sol", "Un fouillis qui a des pics", ["k_law"]]] },
};

// Les dessins du lexique : la même courbe penchée partout, pour comparer les mots entre eux.
const W = 240, H = 96, X = x => 12 + x * 31, f = x => x * Math.exp(-x), Y = y => 80 - y * 170, n1 = v => v.toFixed(1);
const curve = (g, a = 0, b = 7) => Array.from({ length: 71 }, (_, i) => a + (b - a) * i / 70).map((x, i) => (i ? "L" : "M") + n1(X(x)) + " " + n1(Y(g(x)))).join("");
const area = (a, b, g = f) => `<path class="fill" d="${curve(g, a, b)}L${n1(X(b))} 80L${n1(X(a))} 80Z"/>`;
const line = (d, c = "one") => `<path class="${c}" d="${d}"/>`, mark = (x, t, up = 8) => `<path class="mark" d="M${n1(X(x))} ${up}V80"/><text x="${n1(X(x) + 4)}" y="${up + 9}">${t}</text>`;
const word = (x, y, t) => `<text x="${x}" y="${y}">${t}</text>`, sticks = h => h.map((v, i) => `<rect class="stick" x="${22 + i * 30}" y="${n1(80 - v * 66)}" width="16" height="${n1(v * 66)}"/>`).join("");
const bell = (m, s, k = .36) => x => k * Math.exp(-(((x - m) / s) ** 2) / 2), cdf = x => .4 * (1 - (1 + x) * Math.exp(-x)), base = line("M12 80H229", "floor");
const cloud = Array.from({ length: 40 }, (_, i) => { const u = (i * .618) % 1, v = (i * .7549 + .1) % 1; return `<circle class="dot" cx="${n1(30 + 180 * u)}" cy="${n1(66 - 44 * u + 26 * (v - .5))}" r="2.2"/>`; }).join("");
const roc = line("M40 80V10", "floor") + line("M40 80C48 28 90 14 200 12") + line("M40 80L200 12", "dash");
const noise = line(curve(bell(1.6, .7)), "one") + line(curve(bell(4.4, .8)), "two");

/** say : la phrase simple ; match : les mots du panneau qui y mènent. */
export const TERMS = {
  mean: { name: "Moyenne 𝔼 (espérance)", say: "La valeur qu'on obtient en moyenne si on recommence un très grand nombre de fois. Sur le dessin, c'est le point où la courbe tiendrait en équilibre.", pic: area(0, 7) + line(curve(f)) + mark(2, "𝔼"), match: ["𝔼", "Moyenne 𝔼", "𝔼 de chaque élément"] },
  std: { name: "Écart-type σ", say: "De combien les valeurs s'éloignent d'habitude de la moyenne. Petit : elles se ressemblent. Grand : elles sont dispersées. Pour une cloche, 2 valeurs sur 3 sont à moins d'un écart-type.", pic: area(2.5, 4.5, bell(3.5, 1)) + line(curve(bell(3.5, 1))) + mark(3.5, "𝔼", 2) + word(X(4.6), 44, "σ de chaque côté"), match: ["Écart-type", "Écart-type σ", "Écart-type √E|z − μ|²"] },
  variance: { name: "Variance", say: "L'écart-type multiplié par lui-même. Moins parlante, mais pratique : les variances de quantités indépendantes s'ajoutent.", pic: line(curve(bell(3.5, .6))) + line(curve(bell(3.5, 1.5, .15)), "two") + word(150, 20, "petite") + word(178, 62, "grande"), match: ["Variance"] },
  median: { name: "Médiane", say: "La valeur du milieu : une fois sur deux on est en dessous, une fois sur deux au-dessus. Quelques valeurs énormes ne la déplacent presque pas, contrairement à la moyenne.", pic: area(0, 1.678) + line(curve(f)) + mark(1.678, "médiane") + word(26, 74, "50 %"), match: ["Médiane"] },
  law: { name: "Loi de probabilité", say: "La liste de ce qui peut arriver, avec la chance de chaque valeur. Pour un dé : 1, 2, 3, 4, 5 ou 6, une chance sur six chacun.", pic: line(curve(f)), match: ["Loi"] },
  event: { name: "Événement", say: "Une question dont la réponse est oui ou non : « le dé dépasse-t-il 4 ? ». Le bloc « Comparer A et B » la pose, et donne la chance que ce soit oui.", pic: area(3, 7) + line(curve(f)) + mark(3, "limite"), match: ["Événement"] },
  chance: { name: "Probabilité", say: "La part des cas où l'événement arrive, si on recommence un très grand nombre de fois. 8,3 % : environ 8 fois sur 100. Une très petite chance s'écrit 8,3 × 10⁻³, soit 0,0083.", pic: area(3, 7) + line(curve(f)) + mark(3, "limite"), match: ["Probabilité"] },
  mode: { name: "Mode", say: "La valeur la plus probable : le sommet de la courbe.", pic: line(curve(f)) + mark(1, "mode"), match: ["Mode (le plus probable)"] },
  quantile: { name: "Quantile", say: "Le quantile à 95 % est la valeur qu'on ne dépasse que 5 fois sur 100. La médiane est le quantile à 50 %.", pic: area(0, 4.744) + line(curve(f)) + mark(4.744, "95 % à gauche", 24), match: ["Quantiles"] },
  iqr: { name: "Écart interquartile", say: "La largeur de la moitié centrale : on écarte le quart le plus bas et le quart le plus haut.", pic: area(.961, 2.693) + line(curve(f)) + word(X(3), 30, "50 % au milieu"), match: ["Écart interquartile"] },
  pmf: { name: "Probabilité de chaque valeur", say: "Pour une loi discrète. La hauteur d'un bâton est la chance d'obtenir exactement cette valeur. Toutes les hauteurs font 100 %.", pic: sticks([.2, .55, 1, .8, .45, .2, .08]), match: ["Probabilités", "Probabilité de chaque valeur"] },
  pdf: { name: "Densité (PDF)", say: "Pour une loi continue. La hauteur n'est pas une probabilité : c'est l'aire sous la courbe, entre deux valeurs, qui en est une. L'aire totale fait 100 %.", pic: area(1, 2.5) + line(curve(f)) + word(X(2.9), 34, "aire = probabilité"), match: ["Densité", "Densité (PDF)"] },
  cdf: { name: "Répartition (CDF) ou cumul", say: "Pour chaque x, la chance d'obtenir x ou moins. Elle monte toujours, de 0 à 100 %.", pic: line(curve(cdf)) + line(`M12 ${n1(Y(.4))}H229`, "dash") + word(16, 24, "100 %"), match: ["Cumul", "Répartition (CDF)"] },
  tail: { name: "Queue", say: "Les valeurs rares, loin du centre. Une queue lourde veut dire que les surprises énormes ne sont pas si rares.", pic: area(4, 7) + line(curve(f)) + word(X(4.2), 48, "la queue"), match: ["Queue : P(X > x), échelle log"] },
  hazard: { name: "Taux de risque", say: "Si X est une durée : la chance que ça s'arrête maintenant, sachant que ça dure encore. Il monte pour une pièce qui s'use et reste plat pour un pur hasard.", pic: line(curve(x => .06 + .045 * x)) + line(curve(() => .16), "two") + word(150, 22, "usure") + word(20, 46, "pur hasard"), match: ["Taux de risque"] },
  skew: { name: "Asymétrie", say: "De quel côté la courbe s'étire. 0 : pareille des deux côtés. Positive : étirée vers les grandes valeurs. Négative : vers les petites.", pic: line(curve(f)) + word(110, 40, "étirée à droite"), match: ["Asymétrie"] },
  kurtosis: { name: "Kurtosis", say: "Mesure les valeurs extrêmes. Une gaussienne vaut 3 ; au-dessus, les surprises sont plus fréquentes que chez elle.", pic: line(curve(bell(3.5, 1, .34)), "two") + line(curve(x => .4 / (1 + 1.6 * (x - 3.5) ** 2))) + word(160, 56, "plus d'extrêmes"), match: ["Kurtosis (gaussienne : 3)"] },
  entropy: { name: "Entropie", say: "À quel point le résultat est imprévisible. Une pièce équilibrée vaut 1 bit ; une pièce truquée, moins. Pour une loi continue, le nombre peut être négatif et ne sert qu'à comparer.", pic: sticks([.5, .5, .5]) + `<g transform="translate(110 0)">${sticks([.06, 1, .06])}</g>` + word(20, 24, "imprévisible") + word(168, 10, "prévisible"), match: ["Entropie (bits)", "Entropie différentielle (bits)"] },
  discrete: { name: "Discret", say: "Des valeurs séparées, qu'on peut compter : 1, 2, 3… On les dessine en bâtons, et le port du bloc est carré.", pic: sticks([.5, .8, 1, .8, .5]), match: ["discret"] },
  continuous: { name: "Continu", say: "Toutes les valeurs d'un intervalle sont possibles, comme une taille ou une durée. On dessine une courbe, et le port du bloc est rond.", pic: area(0, 7) + line(curve(f)), match: ["continu"] },
  correlation: { name: "Corrélation", say: "De −1 à 1 : est-ce que deux quantités montent ensemble (vers 1), s'opposent (vers −1), ou ne suivent aucune droite (0) ? Elle ne dit pas que l'une cause l'autre.", pic: cloud, match: ["Corrélation", "Corrélation entre éléments", "Corrélation entre éléments (module)"] },
  exact: { name: "Analytique", say: "Le résultat vient d'une formule, sans tirage au hasard : il est le même à chaque fois.", pic: line(curve(bell(3.5, 1.1))), match: ["Analytique"] },
  numeric: { name: "Calcul numérique", say: "Pas de tirage au hasard, mais pas de formule courte non plus : on découpe les valeurs possibles en petites cases et on additionne leurs probabilités. Le résultat est le même à chaque fois, juste à environ 0,002 près.", pic: sticks([.1, .34, .78, 1, .7, .4, .08]) + line(curve(bell(3.5, 1.1)), "two"), match: ["Calcul numérique"] },
  montecarlo: { name: "Monte Carlo", say: "Le résultat est estimé en tirant un très grand nombre de valeurs au hasard. Il est donc approché : plus il y a de tirages, plus il est précis.", pic: sticks([.1, .34, .78, 1, .7, .4, .08]) + line(curve(bell(3.1, 1.25, .36)), "two"), match: ["Monte Carlo"] },
  clipping: { name: "Saturation", say: "Quand un signal dépasse ce que l'appareil sait mesurer, il reste bloqué à la valeur limite. C'est la part des valeurs concernées.", pic: line(curve(x => .2 + .3 * Math.sin(1.8 * x)), "dash") + line(curve(x => .2 + Math.max(-.16, Math.min(.16, .3 * Math.sin(1.8 * x))))), match: ["Saturé"] },
  quantization: { name: "Quantification et rapport signal / erreur", say: "Un appareil numérique arrondit chaque valeur au niveau le plus proche. Le rapport compare la puissance du signal à celle de cette erreur : chaque bit de plus gagne environ 6 dB.", pic: line(curve(x => .2 + .17 * Math.sin(1.1 * x)), "dash") + line(curve(x => .2 + .085 * Math.max(-1.5, Math.min(1.5, Math.floor(2 * Math.sin(1.1 * x)) + .5)))), match: ["Erreur efficace", "Signal / erreur"] },
  threshold: { name: "Seuil", say: "Une limite : on décide « oui » dès que la valeur la dépasse.", pic: area(3, 7) + line(curve(f)) + mark(3, "seuil"), match: ["Seuil", "Probabilité d'un seuil"] },
  pfa: { name: "Fausse alarme (Pfa)", say: "La chance de crier « signal ! » alors qu'il n'y a que du bruit. C'est la part du bruit qui dépasse le seuil.", pic: area(2.6, 7, bell(1.6, .7)) + noise + mark(2.6, "seuil"), match: ["Fausse alarme"] },
  pd: { name: "Détection (Pd)", say: "La chance de voir le signal quand il est vraiment là. Baisser le seuil l'augmente, mais augmente aussi les fausses alarmes.", pic: area(2.6, 7, bell(4.4, .8)) + noise + mark(2.6, "seuil"), match: ["Détection Pd"] },
  roc: { name: "Courbe ROC (ou COR)", say: "Tous les compromis possibles entre bien détecter (en hauteur) et se tromper (en largeur). Plus elle colle au coin en haut à gauche, mieux on distingue. La diagonale : pur hasard.", pic: roc, match: ["Courbe ROC", "Courbe COR : détection selon la fausse alarme", "Aire"] },
};
for (const t of Object.values(TERMS)) t.pic = `<svg viewBox="0 0 ${W} ${H}" class="sketch" aria-hidden="true">${t.pic}${base}</svg>`;
/** Le lexique suit les mêmes chapitres que les blocs. */
export const CHAPTERS = {
  "Lois de probabilité": ["discrete", "continuous", "pmf", "pdf", "cdf", "tail", "hazard"],
  "Caractéristiques d'une loi": ["law", "event", "chance", "mean", "variance", "std", "median", "mode", "quantile", "iqr", "skew", "kurtosis", "entropy"],
  "Dépendance et corrélation": ["correlation"],
  "Tests et décision": ["threshold", "pfa", "pd", "roc"],
  "Signal et transmission": ["clipping", "quantization"],
  "Calcul et simulation": ["exact", "numeric", "montecarlo"],
};
export const BY_WORD = Object.fromEntries(Object.entries(TERMS).flatMap(([id, t]) => t.match.map(w => [w, id])));
