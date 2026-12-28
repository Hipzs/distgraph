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

/** `early` reçoit { bloc: aperçu } au fur et à mesure du calcul. */
export async function call(path, body, early) {
  if (path === "/api/save") return store("readwrite", s => s.put(body.graph, "projet"));
  if (broken) throw broken;
  return new Promise((ok, no) => { waiting.set(++next, [ok, no, early]); worker.postMessage({ id: next, path, body: JSON.stringify(body) }); });
}
export async function project() {
  const base = await (await fetch("project.json")).json();
  const graph = await store("readonly", s => s.get("projet")).catch(() => null);
  return graph ? { ...base, graph } : base;
}
