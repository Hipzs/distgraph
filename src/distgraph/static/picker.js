// La petite fenêtre des blocs, comme dans draw.io : elle s'ouvre là où on touche deux fois, ou au bout d'une flèche « + » d'un bloc.
import { icon } from "./icons.js";
import { SHORT } from "./ribbon.js";

const SHELVES = [
  ["Courants", ["normal", "uniform", "die", "add", "formula", "compare", "repeat", "scope"]],
  ["Lois", ["Lois de probabilité"]],
  ["Calculs", ["Opérations sur les variables", "Échantillons et ordre"]],
  ["Événements", ["Événements et conditionnement", "Dépendance et corrélation", "Tests et décision", "Comparaison de lois"]],
  ["Voir", ["scope", "profile", "curve", "map"]],
  ["Données", ["Apprentissage sur des données", "Estimation et inférence"]],
  ["Applications", ["Processus stochastiques", "Valeurs extrêmes", "Fiabilité et risque", "Signal et transmission"]],
];

/** `groups` : { chapitre: [outil] } ; `all` : tous les outils ; `search(texte)` : outils trouvés ; `choose(id, départ)` : pose le bloc ;
 *  `suits(id, départ)` : ce bloc peut-il se brancher là ? */
export default function picker({ el, groups, all, search, choose, suits, more }) {
  const box = document.querySelector("#picker"), of = id => all.find(i => i.id === id);
  let from = null, shelf = "Courants";
  const close = () => { box.hidden = true; from = null; };
  const item = i => {
    const b = el("button", { className: "pick", title: i.help }), art = el("span", { className: "draw" });
    art.innerHTML = icon(i.id); b.append(art, el("span", {}, SHORT[i.id]?.replace("-", "\u00ad") ?? i.label));
    b.dataset.type = i.id;
    b.onclick = () => { const f = from; close(); choose(i, f); };
    return b;
  };
  /** Les outils d'une étagère qui conviennent au départ. */
  const stock = list => list.flatMap(k => groups[k] ?? (of(k) ? [of(k)] : [])).filter(i => !from?.port || suits(i.id, from));
  function open(at) {
    from = at;
    const field = el("input", { type: "search", placeholder: "Chercher : dé, somme…", "aria-label": "Chercher un bloc", autocomplete: "off" }), grid = el("div", { className: "grid" }), rows = el("div", { className: "shelves" });
    const shelves = SHELVES.map(([name, list]) => [name, stock(list)]).filter(([, items]) => items.length);
    const show = name => {
      shelf = shelves.some(([n]) => n === name) ? name : shelves[0]?.[0];
      grid.replaceChildren(...(shelves.find(([n]) => n === shelf)?.[1] ?? []).map(item)); grid.scrollTop = 0;
      for (const b of rows.children) b.setAttribute("aria-pressed", b.textContent === shelf);
    };
    rows.append(...shelves.map(([name]) => { const b = el("button", {}, name); b.onclick = () => { field.value = ""; show(name); }; return b; }));
    field.oninput = () => {
      const q = field.value.trim();
      if (!q) return show(shelf);
      const hits = search(q).filter(i => !from?.port || suits(i.id, from));
      grid.replaceChildren(...(hits.length ? hits.map(item) : [el("p", {}, `Aucun bloc pour « ${q} ».`)]));
    };
    field.onkeydown = e => { if (e.key === "Escape") close(); if (e.key === "Enter") { e.preventDefault(); grid.querySelector(".pick")?.click(); } };
    const all = el("button", { className: "whole" }, "Variables et mes blocs"); all.onclick = () => { close(); more(); };
    box.replaceChildren(el("div", { className: "top" }, field, (() => { const x = el("button", { "aria-label": "Fermer" }, "×"); x.onclick = close; return x; })()), rows, grid, ...(at.port ? [] : [all]));
    show(!at.port ? "Courants" : at.out ? "Calculs" : "Lois"); box.hidden = false;
    // Près du doigt, sans sortir de l'écran ni couvrir l'endroit touché.
    const w = box.offsetWidth, h = box.offsetHeight, bottom = innerHeight - 8, y = at.y + 14 + h <= bottom ? at.y + 14 : at.y - 14 - h >= 8 ? at.y - 14 - h : bottom - h;
    box.style.left = Math.max(8, Math.min(at.x - w / 2, innerWidth - w - 8)) + "px"; box.style.top = Math.max(8, y) + "px";
    if (matchMedia("(pointer: fine)").matches) field.focus();          // au doigt, le clavier cacherait les blocs
  }
  addEventListener("pointerdown", e => { if (!box.hidden && !box.contains(e.target)) { close(); if (e.target.closest("#canvas") && !e.target.closest(".node, #around")) e.stopPropagation(); } }, true);
  addEventListener("keydown", e => { if (e.key === "Escape" && !box.hidden) { e.stopPropagation(); close(); } }, true);
  return { open, close, get shown() { return !box.hidden; } };
}
