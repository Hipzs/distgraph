// Le ruban des grands écrans : des onglets de thèmes, des groupes d'icônes, et un menu ▾ par groupe avec tous ses blocs.
import { icon } from "./icons.js";

const OPEN = "distgraph-ruban";
export const THEMES = {
  "Probabilités": ["Lois de probabilité", "Opérations sur les variables", "Échantillons et ordre", "Événements et conditionnement", "Dépendance et corrélation"],
  "Statistique": ["Comparaison de lois", "Tests et décision", "Estimation et inférence"],
  "Applications": ["Processus stochastiques", "Valeurs extrêmes", "Fiabilité et risque", "Signal et transmission"],
  "Données": ["Apprentissage sur des données"],
  "Apprendre": ["Apprendre"],
};
// Sous une icône, la place manque : un nom court, le nom complet restant dans le menu et la bulle d'aide.
export const SHORT = { complex_normal: "Gaussienne complexe", table: "Table", extreme: "Extrêmes", expert: "Avis d'expert", drawn: "Dessinée", vector: "Vecteur", bernoulli: "Bernoulli", hypergeometric: "Hypergéo-métrique", dataset: "Tableau", regression: "Régression linéaire", logistic: "Régression logistique", naive_bayes: "Bayésien naïf", groups: "Groupes cachés", bootstrap: "Marge d'erreur", quality: "Qualité", sub: "Différence", div: "Quotient", affine: "a·X + b", apply: "Fonction f(X)", formula: "Formule", response: "Par points", fresh: "Copie",
  stack: "Vecteur", reduce: "D'un vecteur", kth: "k-ième", repeat: "n tirages", measures: "Ajuster une loi", compare: "Comparer", logic: "Union (et, ou)", where: "Valeur selon", conditional: "Loi condition-nelle", given: "X | C", mixture: "Mélange", linked: "Copule", joint: "Loi jointe", distance: "Distance", qq: "Quantiles Q-Q", threshold: "Quantile", detect: "Détection", best_order: "Quantité optimale",
  best_cut: "Coût minimal", interim: "Séquentiel", roc: "ROC", likelihood: "Vraisem-blance", power: "Puissance", learned: "Bayes", precision: "Intervalle", zone: "Région", check: "Calibration", path: "Marche", chain: "Markov", queue: "File", rare: "Événement rare", return_level: "Période de retour", project: "Planning",
  tolerance: "Capabilité", strength: "Résistance", system: "Système", uptime: "Disponibilité", losses: "Somme aléatoire", shortfall: "Pires cas", accelerated: "Essais accélérés", convert: "Quantifi-cation", echo: "Écho radar", cfar: "CFAR", symbols: "Erreurs", profile: "Une loi", curve: "Courbe", map: "Surface" };

/** `groups` : { titre: [{ id, label, help, made, family, make(contenu) }] } ; `fixed` : les groupes toujours affichés, à droite. */
export default function ribbon({ el, groups, fixed }) {
  const bar = document.querySelector("#ribbon"), menu = el("div", { id: "menu", hidden: true });
  document.body.append(menu);
  let theme = "Probabilités", from = null;
  try { const t = localStorage.getItem(OPEN); if (t in THEMES) theme = t; } catch { /* stockage refusé */ }
  const drawn = id => { const s = el("span", { className: "draw" }); s.innerHTML = icon(id); return s; };
  const piece = () => el("span", { className: "puzzle", title: "Fait de blocs plus simples" }, "🧩");

  const close = () => { menu.hidden = true; from?.setAttribute("aria-expanded", false); from = null; };
  function open(title, items, by) {
    if (from === by) return close();
    close(); from = by; by.setAttribute("aria-expanded", true);
    let family;
    menu.replaceChildren(...items.flatMap(i => {
      const b = i.make([drawn(i.id), el("span", { className: "what" }, el("b", {}, i.label, ...(i.made ? [" ", piece()] : [])), el("small", {}, i.help))]);
      b.addEventListener("click", close);
      const head = i.family && i.family !== family ? [el("h3", {}, family = i.family)] : [];
      return [...head, b];
    }));
    menu.setAttribute("aria-label", title); menu.hidden = false;
    const r = by.closest(".group").getBoundingClientRect();
    menu.style.top = r.bottom + 2 + "px"; menu.style.left = Math.max(8, Math.min(r.left, innerWidth - menu.offsetWidth - 8)) + "px";
  }
  addEventListener("pointerdown", e => { if (!menu.hidden && !menu.contains(e.target) && e.target.closest(".group-name") !== from) close(); }, true);
  addEventListener("keydown", e => { if (e.key === "Escape" && !menu.hidden) { const b = from; close(); b?.focus(); e.stopPropagation(); } }, true);

  function group(title, items) {
    const tools = items.map(i => { const b = i.node ?? i.make([drawn(i.id), el("span", { className: "short" }, SHORT[i.id] ?? i.label), ...(i.made ? [piece()] : [])]); b.classList.add("tool"); return b; });
    const listed = items.filter(i => i.make), name = listed.length ? el("button", { className: "group-name", title, "aria-haspopup": "true", "aria-expanded": "false" }, el("span", {}, title), " ▾") : el("span", { className: "group-name" }, title);
    if (listed.length) name.onclick = () => open(title, listed, name);
    return el("section", { className: "group", "aria-label": title }, el("div", { className: "tools" }, ...tools), name);
  }
  // Les icônes qui ne tiennent pas dans la largeur restent dans le menu ▾ de leur groupe.
  function squeeze() {
    const row = bar.querySelector(".row");
    if (!row?.clientWidth) return;
    const all = [...row.querySelectorAll(".tools")].map(t => [...t.children]);
    all.flat().forEach(t => { t.hidden = false; });
    while (row.scrollWidth > row.clientWidth) {
      // Le premier groupe du thème garde deux icônes de plus ; les groupes fixes ne cèdent qu'en dernier.
      const size = t => t.length - (t === all[0] ? 2 : 0), more = side => all.filter(t => t.length > 1 && t[0].closest(side)).sort((a, b) => size(b) - size(a))[0];
      const widest = more(".flex") ?? more(".fixed");
      if (!widest) break;
      widest.pop().hidden = true;
    }
  }
  function draw() {
    close();
    const tabs = Object.keys(THEMES).map(t => { const b = el("button", { role: "tab", "aria-selected": t === theme }, t); b.onclick = () => { theme = t; try { localStorage.setItem(OPEN, t); } catch { /* idem */ } draw(); }; return b; });
    bar.replaceChildren(el("div", { className: "themes", role: "tablist" }, ...tabs),
      el("div", { className: "row" }, el("div", { className: "flex" }, ...THEMES[theme].filter(g => groups[g]).map(g => group(g, groups[g]))), el("div", { className: "fixed" }, ...Object.entries(fixed).map(([t, items]) => group(t, items)))));
    squeeze();
  }
  addEventListener("resize", () => { close(); squeeze(); });
  draw();
  return { redraw: draw, show: t => { theme = t; draw(); } };
}
