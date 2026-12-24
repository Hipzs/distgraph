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
  return handle;
})();
ready.catch(() => {});

onmessage = async ({ data: { id, path, body } }) => {
  let handle;
  try { handle = await ready; }
  catch { return postMessage({ id, error: "Python n'a pas pu démarrer : vérifie ta connexion, puis recharge la page." }); }
  try { postMessage({ id, ...JSON.parse(handle(path, body)) }); }
  catch { postMessage({ id, error: "Calcul interrompu, sans doute par manque de mémoire : réduis le projet." }); }
};
