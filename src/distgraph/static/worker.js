// Charge Python (Pyodide) avec numpy et scipy, puis répond comme le serveur local.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const say = progress => postMessage({ progress });
const ready = (async () => {
  say("Chargement de Python (environ 30 Mo la première fois)…");
  const [py, code] = await Promise.all([loadPyodide({ packages: ["numpy", "scipy"] }),
    fetch("distgraph.zip").then(r => { if (!r.ok) throw new Error(); return r.arrayBuffer(); })]);
  say("Démarrage du moteur de calcul…");
  py.unpackArchive(code, "zip", { extractDir: "/lib/distgraph" });
  py.runPython("import sys; sys.path.insert(0, '/lib/distgraph')");
  const handle = py.pyimport("distgraph.api").handle_json;
  say("");
  return { py, handle };
})();
ready.catch(() => {});
let symbolic = null;
async function load(py, quiet) {
  if (!quiet) say("Les formules avec tes variables arrivent…");
  for (const wait of [1000, 4000, 0]) {          // une coupure de réseau passe souvent toute seule
    try {
      await py.loadPackage("sympy");
      py.runPython("import importlib; importlib.invalidate_caches(); import sympy");          // loadPackage ne signale pas toujours un échec
      return quiet || say("");
    } catch (e) {
      if (!wait) { quiet || say(""); throw e; }
      await new Promise(ok => setTimeout(ok, wait));
    }
  }
}

onmessage = async ({ data: { id, path, body } }) => {
  let py, handle;
  try { ({ py, handle } = await ready); }
  catch { return path === "/warm" || postMessage({ id, error: "Python n'a pas pu démarrer : vérifie ta connexion, puis recharge la page." }); }
  if (path === "/warm") { try { await (symbolic ??= load(py, true)); } catch { symbolic = null; } return; }
  // Le calcul formel ne sert qu'aux variables, aux développements et aux règles nouvelles : il est chargé à ce moment-là.
  const early = text => postMessage({ id, early: JSON.parse(text) });
  // Première fois avec des variables : les nombres d'abord, sans attendre le calcul formel.
  if (path === "/api/evaluate" && !symbolic && JSON.parse(body).graph.variables?.length) {
    try { const r = JSON.parse(handle(path, JSON.stringify({ ...JSON.parse(body), plain: true }), early)); if (r.ok) postMessage({ id, early: r.ok.results }); } catch { /* le calcul complet dira pourquoi */ }
  }
  if (path === "/api/learn" || path === "/api/derive" || path === "/api/export" && JSON.parse(body).kind === "tex" || (path === "/api/evaluate" || path === "/api/solve") && JSON.parse(body).graph.variables?.length) {
    try { await (symbolic ??= load(py)); }
    catch { symbolic = null; return postMessage({ id, error: "Les formules avec tes variables n'ont pas pu être chargées : vérifie ta connexion. Le site réessaiera tout seul." }); }
  }
  try { postMessage({ id, ...JSON.parse(path === "/api/evaluate" ? handle(path, body, early) : handle(path, body)) }); }
  catch { postMessage({ id, error: "Calcul interrompu, sans doute par manque de mémoire : réduis le projet." }); }
};
