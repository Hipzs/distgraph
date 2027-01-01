// Les icônes du ruban, dessinées à la main sur 32 × 32. l : axe gris ; s : trait bleu ; f : surface bleue ; o, q : trait et surface orange.
const n = v => +v.toFixed(1);
const plot = (f, k = 20, a = 0, b = 1) => Array.from({ length: 27 }, (_, i) => { const t = a + (b - a) * i / 26; return `${i ? "L" : "M"}${3 + i} ${n(26 - k * f(t))}`; }).join("");
const p = (c, d) => `<path class="${c}" d="${d}"/>`, dot = (x, y, r = 2, c = "q") => `<circle class="${c}" cx="${x}" cy="${y}" r="${r}"/>`, box = (x, y, w, h, c = "f", r = 2) => `<rect class="${c}" x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}"/>`;
const word = (t, size = 15, x = 16, y = 21, c = "") => `<text class="${c}" x="${x}" y="${y}" font-size="${size}">${t}</text>`;
const floor = p("l", "M3 26H29"), axes = p("l", "M4 4V27H29"), bell = (m, s) => t => Math.exp(-(((t - m) / s) ** 2) / 2);
const law = (f, k) => p("f", plot(f, k) + "L29 26L3 26Z") + p("s", plot(f, k)) + floor;
const sticks = (h, hot = [], w = 4) => floor + h.map((v, i) => box(5 + i * (24 / h.length), n(26 - v), w, v, hot.includes(i) ? "q" : "f", .8)).join("");
const two = (a, b) => p("f", plot(a) + "L29 26L3 26Z") + p("s", plot(a)) + p("o", plot(b)) + floor;
const gammaLike = (k, s) => t => ((t * s) ** k) * Math.exp(-t * s) / (k ** k * Math.exp(-k)), rayl = s => t => t * s * Math.exp(.5 - (t * s) ** 2 / 2);
const tail = (f, from) => p("s", plot(f)) + p("q", plot(f).split(/(?=L)/).slice(from).join("").replace("L", "M") + `L29 26L${3 + from} 26Z`) + floor, circle = (x, y, r, c = "s") => `<circle class="${c}" cx="${x}" cy="${y}" r="${r}"/>`;
const B = bell(.5, .16);

const DRAW = {
  // lois
  normal: law(B), die: box(6, 6, 20, 20, "f", 4) + box(6, 6, 20, 20, "s", 4) + dot(11, 11) + dot(21, 11) + dot(16, 16) + dot(11, 21) + dot(21, 21), table: sticks([8, 18, 5, 12]), constant: floor + p("o", "M16 26V6") + dot(16, 6, 2.6),
  bernoulli: sticks([9, 18], [1], 7), geometric: sticks([19, 13, 9, 6, 4], [0], 3.6), hypergeometric: sticks([15, 17, 8, 3], [], 4.6), chi2: law(gammaLike(.9, 6)), binomial: sticks([4, 11, 18, 11, 4], [], 3.6), poisson: sticks([10, 18, 14, 7, 3], [], 3.6), uniform: p("f", "M7 26V11H25V26Z") + p("s", "M3 26H7V11H25V26H29"), exponential: law(t => Math.exp(-3.6 * t), 21),
  lognormal: law(gammaLike(1.2, 9)), gamma: law(gammaLike(2, 8)), beta: law(t => 6.75 * t * t * (1 - t)), student: law(t => (1 + ((t - .5) / .13) ** 2 / 2) ** -1.5), weibull: law(gammaLike(1.5, 6)), rayleigh: law(rayl(3.2)), rice: law(bell(.58, .17)),
  nakagami: law(t => (t * 2.4) ** 3 * Math.exp(1.5 - 1.5 * (t * 2.4) ** 2)), k_law: law(gammaLike(.6, 8)), extreme: law(t => Math.exp(1 - (t - .32) / .11 - Math.exp(-(t - .32) / .11))), expert: p("f", "M4 26L13 7L28 26Z") + p("s", "M4 26L13 7L28 26") + floor, drawn: p("s", "M3 24C8 22 8 9 13 11S18 21 21 15S26 22 29 24") + floor + p("o", "M19 9L26 2L29 5L22 12L18 13Z"),
  complex_normal: axes + [[12, 14], [17, 10], [16, 17], [21, 15], [13, 20], [19, 20], [23, 9], [10, 9]].map(([x, y]) => dot(x, y, 1.6)).join("") + circle(16.5, 15, 9), modulus: p("l", "M16 3V29M3 16H29") + circle(16, 16, 9.5) + p("o", "M16 16L23 9") + dot(23, 9), vector: [0, 1, 2].map(i => box(9, 4 + i * 8, 14, 7, i === 1 ? "q" : "f")).join("") + p("s", "M7 3H4V29H7M25 3H28V29H25"),
  // opérations
  add: word("Σ", 24, 16, 25), mul: word("×", 26, 16, 25), sub: word("−", 28, 16, 25), div: word("÷", 26, 16, 25), affine: axes + p("s", "M6 24L27 7") + dot(6, 24), apply: word("f(x)", 14), formula: p("s", "M4 17L8 15L12 25L17 6H28") + word("x", 13, 22, 22), response: axes + p("s", "M7 23L13 13L19 11L26 6") + dot(7, 23) + dot(13, 13) + dot(19, 11) + dot(26, 6), fresh: box(4, 9, 15, 17, "f") + box(4, 9, 15, 17, "s") + box(13, 4, 15, 17, "bg") + box(13, 4, 15, 17, "o"),
  // échantillons
  stack: dot(5, 7, 2.4) + dot(5, 16, 2.4) + dot(5, 25, 2.4) + p("o", "M8 7H15M8 16H15M8 25H15") + [0, 1, 2].map(i => box(18, 4 + i * 8, 8, 7)).join("") + p("s", "M17 3V29M17 3H19M17 29H19M29 3V29M29 3H27M29 29H27"), reduce: box(5, 4, 7, 7) + box(5, 12.5, 7, 7) + box(5, 21, 7, 7) + p("s", "M15 7L21 16L15 25") + box(22, 12.5, 7, 7, "q"), max: sticks([9, 19, 13, 6], [1]), min: sticks([12, 19, 15, 6], [3]), kth: sticks([9, 19, 14, 6], [2]), repeat: box(3, 13, 13, 13, "f") + box(8, 8, 13, 13, "bg") + box(8, 8, 13, 13, "s") + box(14, 3, 14, 14, "bg") + box(14, 3, 14, 14, "o") + word("n", 11, 21, 14),
  // événements
  compare: word("A&gt;B", 13), logic: circle(12, 16, 8.5, "f") + circle(12, 16, 8.5) + circle(20, 16, 8.5) + p("q", "M16 8.5A8.5 8.5 0 0 1 16 23.5A8.5 8.5 0 0 1 16 8.5Z"), where: p("s", "M3 16H10L18 8H27M10 16L18 24H27") + dot(27, 8, 2.6) + circle(27, 24, 2.4) + dot(10, 16, 2.4), given: word("X|C", 14), conditional: tail(B, 14) + p("o", "M17 5V26"), mixture: law(t => .8 * bell(.28, .1)(t) + bell(.7, .11)(t), 18),
  // dépendance, comparaison
  linked: p("s", "M14 11L17 8A5.5 5.5 0 0 1 25 16L22 19M18 21L15 24A5.5 5.5 0 0 1 7 16L10 13") + p("o", "M12.5 19.5L19.5 12.5"), joint: axes + [[9, 22], [12, 18], [14, 20], [17, 14], [20, 15], [22, 10], [25, 8]].map(([x, y]) => dot(x, y, 1.7)).join(""),
  distance: two(bell(.32, .12), bell(.7, .12)) + p("l", "M12 4H21M14 2L12 4L14 6M19 2L21 4L19 6"), qq: axes + p("l", "M5 26L28 5") + [[8, 24], [13, 19], [17, 14.5], [21, 11], [26, 5]].map(([x, y]) => dot(x, y, 1.9)).join(""),
  // décision
  threshold: tail(B, 18) + p("o", "M21 4V26"), detect: two(bell(.32, .13), bell(.72, .13)) + p("l", "M16.5 3V26"), best_order: p("f", "M5 11L16 5L27 11V24L16 29L5 24Z") + p("s", "M5 11L16 17L27 11M16 17V29M5 11L16 5L27 11V24L16 29L5 24Z"), best_cut: p("s", "M16 4V27M9 27H23M6 9H26") + p("f", "M2 18L6 9L10 18ZM22 18L26 9L30 18Z") + p("o", "M2 18H10M22 18H30"),
  interim: p("s", "M3 16H29") + dot(7, 16, 2.6) + dot(16, 16, 2.6) + circle(25, 16, 2.6) + p("o", "M3 6C10 6 14 10 29 11M3 26C10 26 14 22 29 21"), roc: axes + p("l", "M4 27L28 5") + p("s", "M4 27C5 12 12 6 28 5"), likelihood: two(bell(.32, .13), bell(.72, .13)) + dot(12, 9, 2.4) + p("l", "M12 9V26"), power: axes + p("s", "M5 25C14 25 12 7 28 7") + p("l", "M4 11H28"),
  // estimation
  learned: p("s", plot(bell(.45, .22), 9)) + p("f", plot(bell(.58, .08)) + "L29 26L3 26Z") + p("o", plot(bell(.58, .08))) + floor, precision: p("s", "M6 16H26M6 11V21M26 11V21") + dot(16, 16, 3.2), zone: `<g transform="rotate(-32 16 16)"><ellipse class="f" cx="16" cy="16" rx="13" ry="7"/><ellipse class="s" cx="16" cy="16" rx="13" ry="7"/></g>` + dot(16, 16, 2.4), check: circle(16, 16, 11.5) + p("o", "M10 16.5L14.5 21L22.5 11.5"), measures: box(4, 5, 24, 22, "s") + p("l", "M4 12H28M12 5V27") + p("o", "M14 24C17 24 18 15 20 15S23 24 27 24"),
  // processus
  path: axes + p("s", "M4 19L8 14L12 17L15 9L19 13L23 7L28 10"), chain: circle(8, 16, 5, "f") + circle(8, 16, 5) + circle(24, 16, 5, "f") + circle(24, 16, 5) + p("o", "M10 9C13 5 19 5 22 9M22 6V9H19M22 23C19 27 13 27 10 23M10 26V23H13"), queue: dot(5, 16, 2.6) + dot(11.5, 16, 2.6) + dot(18, 16, 2.6) + box(22, 9, 8, 14) + box(22, 9, 8, 14, "s"),
  // extrêmes
  rare: tail(bell(.36, .13), 20) + p("o", "M25 10V20M22 17L25 20L28 17"), return_level: p("f", "M3 20C8 14 11 14 15 20S24 26 29 18V28H3Z") + p("s", "M3 20C8 14 11 14 15 20S24 26 29 18") + p("o", "M3 8H29"),
  // fiabilité
  project: box(4, 5, 11, 5) + box(10, 13.5, 12, 5, "q") + box(18, 22, 11, 5) + p("l", "M3 3V29"), tolerance: law(B) + p("o", "M7 4V26M25 4V26"), strength: two(bell(.33, .14), bell(.67, .14)) + p("q", "M12 26C14 25 15 20 16 18C17 20 18 25 20 26Z"), system: box(3, 12, 7, 8) + box(12.5, 12, 7, 8, "q") + box(22, 12, 7, 8) + p("s", "M10 16H12.5M19.5 16H22"), uptime: circle(16, 16, 11.5) + p("o", "M16 9V16L21 19"),
  losses: [[5, 22], [5, 17.5], [5, 13]].map(([x, y]) => `<ellipse class="f" cx="${x + 6}" cy="${y}" rx="7" ry="3"/><ellipse class="s" cx="${x + 6}" cy="${y}" rx="7" ry="3"/>`).join("") + word("+", 18, 24, 21, "hot"), shortfall: tail(B, 17), accelerated: p("s", "M12 19V6A3.5 3.5 0 0 1 19 6V19A6 6 0 1 1 12 19Z") + p("o", "M15.5 10V22") + dot(15.5, 24, 3.4) + p("l", "M22 8H26M22 13H25"),
  // signal
  db: word("dB", 17), convert: p("l", "M4 24L28 7") + p("s", "M4 24H10V18.5H16V13H22V7.5H28"), echo: p("s", "M8 24A15 15 0 0 1 8 8M4 27A21 21 0 0 1 4 5") + p("o", "M13 16H24M20 12L24 16L20 20") + dot(28, 16, 2.4), cfar: sticks([7, 9, 19, 8, 6], [2], 3.6) + p("o", "M3 13H11M20 12H29"), symbols: p("l", "M16 3V29M3 16H29") + dot(9, 9, 2.8) + dot(23, 9, 2.8) + dot(9, 23, 2.8) + dot(23, 23, 2.8),
  // données
  dataset: box(4, 5, 24, 22, "s") + p("f", "M4 5H28V11H4Z") + p("l", "M4 11H28M4 16.5H28M4 22H28M12 5V27M20 5V27"), regression: axes + p("s", "M6 25L28 6") + [[8, 20], [12, 22], [16, 13], [21, 15], [25, 6]].map(([x, y]) => dot(x, y, 1.9)).join(""), logistic: axes + p("s", "M5 25C16 25 14 7 28 7") + [[7, 25], [11, 25], [21, 7], [26, 7]].map(([x, y]) => dot(x, y, 1.9)).join(""),
  naive_bayes: box(4, 4, 10, 6) + box(4, 13, 10, 6) + box(4, 22, 10, 6) + p("o", "M15 7L23 14M15 16H22M15 25L23 18") + circle(26, 16, 3.4), groups: two(bell(.28, .1), bell(.7, .13)) + dot(11, 29, 1.4) + dot(22, 29, 1.4), bootstrap: law(B) + p("o", "M9 5H23M12 2L9 5L12 8M20 2L23 5L20 8"),
  quality: axes + p("s", "M4 27C6 12 14 7 28 6") + p("l", "M4 27L28 6") + p("o", "M17 20L20 23L27 15"),
  // affichage
  scope: box(3, 5, 26, 22, "s") + p("s", plot(bell(.4, .12), 15).replace(/(\S+) (\S+?)(?=L|$)/g, "$1 $2")) + p("o", plot(bell(.65, .12), 13)), profile: box(3, 5, 26, 22, "s") + p("f", plot(B, 16) + "L29 26L3 26Z") + p("o", "M6 24C15 24 15 9 26 9"), curve: axes + p("s", "M5 24C12 22 13 9 28 7") + dot(15, 14.5, 2.4), map: [0, 1, 2].flatMap(i => [0, 1, 2].map(j => `<rect class="${(i + j) % 4 > 1 ? "q" : "f"}" opacity="${n(.45 + .18 * ((i * j) % 4))}" x="${4 + 8.3 * i}" y="${4 + 8.3 * j}" width="7.6" height="7.6"/>`)).join(""),
  sliders: p("l", "M4 9H28M4 16H28M4 23H28") + dot(11, 9, 3) + dot(21, 16, 3) + dot(14, 23, 3),
  input: box(16, 8, 12, 16) + box(16, 8, 12, 16, "s") + p("o", "M3 16H15M11 12L15 16L11 20"), output: box(4, 8, 12, 16) + box(4, 8, 12, 16, "s") + p("o", "M17 16H29M25 12L29 16L25 20"),
  // commandes
  "concise-parts": box(4, 5, 24, 22) + p("s", "M9 11L11 13L14 9") + p("s", "M17 11H24") + p("s", "M9 20L11 22L14 18") + p("s", "M17 20H24"),
  concise: box(4, 5, 24, 8) + p("s", "M8 9H18") + box(4, 19, 24, 8) + p("s", "M8 23H18") + dot(24, 9) + dot(24, 23),
  undo: p("s", "M9 6L4 11L9 16M4 11H19A7 7 0 0 1 19 25H11"), redo: p("s", "M23 6L28 11L23 16M28 11H13A7 7 0 0 0 13 25H21"), choose: p("l dash", "M4 4H24V24H4Z") + p("q", "M14 13L28 19L22 21L20 27Z"), fit: p("s", "M4 11V4H11M21 4H28V11M28 21V28H21M11 28H4V21") + box(10, 11, 12, 10), studies: circle(14, 14, 9, "f") + circle(14, 14, 9) + p("o", "M20.5 20.5L28 28"),
  exercises: p("f", "M6 4H26V28H6Z") + p("s", "M6 4H26V28H6Z") + p("o", "M10 11L12 13L16 9M10 21L12 23L16 19") + p("l", "M19 11H23M19 21H23"), example: box(4, 4, 10, 10) + box(18, 4, 10, 10, "q") + box(4, 18, 10, 10, "q") + box(18, 18, 10, 10), trades: box(4, 10, 24, 17) + box(4, 10, 24, 17, "s") + p("s", "M12 10V6H20V10M4 17H28"), guide: circle(16, 16, 12) + word("?", 17, 16, 22, "hot"), sheets: p("f", "M7 3H20L26 9V29H7Z") + p("s", "M7 3H20L26 9V29H7ZM11 14H22M11 19H22M11 24H18"), lexicon: p("f", "M4 6C9 4 13 5 16 8V27C13 24 9 24 4 25Z") + p("s", "M16 8C13 5 9 4 4 6V25C9 24 13 24 16 27C19 24 23 24 28 25V6C23 4 19 5 16 8V27"),
};
export const has = id => id in DRAW;
export const icon = id => `<svg class="ico" viewBox="0 0 32 32" aria-hidden="true">${DRAW[id] ?? DRAW.sheets}</svg>`;
