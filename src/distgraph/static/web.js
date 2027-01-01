// Version site web : Python tourne dans un worker, le projet reste dans le navigateur.
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const waiting = new Map();
let next = 0, progress = () => {}, last = "", broken = null;

worker.onmessage = ({ data }) => {
  if (data.progress !== undefined) { last = data.progress; return progress(last); }
  const [ok, no, early] = waiting.get(data.id);
  if (data.early) return early?.(data.early);
  waiting.delete(data.id);
  data.error === undefined ? ok(data.ok) : no(new Error(data.error));
};
worker.onerror = () => {
  broken = new Error("Python n'a pas pu démarrer : vérifie ta connexion, puis recharge la page.");
  for (const [, no] of waiting.values()) no(broken);
  waiting.clear();
};
export const onProgress = f => { progress = f; if (last) f(last); };

// IndexedDB plutôt que localStorage : une grande matrice dépasse sa limite de 5 Mo.
const db = new Promise((ok, no) => {
  const r = indexedDB.open("distgraph", 1);
  r.onupgradeneeded = () => r.result.createObjectStore("projects");
  r.onsuccess = () => ok(r.result); r.onerror = () => no(new Error("Stockage du navigateur indisponible."));
});
db.catch(() => {});
const store = async (mode, f) => {
  const t = (await db).transaction("projects", mode), r = f(t.objectStore("projects"));
  return new Promise((ok, no) => { t.oncomplete = () => ok(r.result); t.onerror = t.onabort = () => no(new Error("Stockage du navigateur plein ou indisponible.")); });
};

/** Charge le calcul formel en silence : la prochaine modification n'aura pas à l'attendre. */
export const warm = () => { worker.postMessage({ path: "/warm" }); };

/** `early` reçoit { bloc: aperçu } au fur et à mesure du calcul. */
export async function call(path, body, early) {
  if (path === "/api/save") return store("readwrite", s => s.put(body.graph, "projet"));
  if (broken) throw broken;
  return new Promise((ok, no) => { waiting.set(++next, [ok, no, early]); worker.postMessage({ id: next, path, body: JSON.stringify(body) }); });
}
// Derniers calculs complets, gardés d'une visite à l'autre : au plus KEPT, et seulement ceux de cette version du site.
const KEPT = 6, version = new URL("./", import.meta.url).pathname;
const nameOf = async graph => {
  const bytes = new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(version + JSON.stringify(graph))));
  return "calcul-" + [...bytes.slice(0, 12)].map(b => b.toString(16).padStart(2, "0")).join("");
};
export async function recall(graph) {
  try {
    const name = await nameOf(graph);
    return await store("readonly", s => s.get(name)) ?? null;
  } catch { return null; }
}
export async function remember(graph, result) {
  try {
    const name = await nameOf(graph), list = [name, ...(await store("readonly", s => s.get("calculs")) ?? []).filter(k => k !== name)];
    await store("readwrite", s => { for (const k of list.slice(KEPT)) s.delete(k); s.put(result, name); return s.put(list.slice(0, KEPT), "calculs"); });
  } catch { /* stockage plein ou refusé : on recalculera */ }
}
export async function project() {
  const base = await (await fetch("project.json")).json();
  const graph = await store("readonly", s => s.get("projet")).catch(() => null);
  return graph ? { ...base, graph } : base;
}
