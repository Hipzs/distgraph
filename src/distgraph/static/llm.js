// Le modèle de l'assistant tourne dans le navigateur (WebLLM, sur la carte graphique) : rien n'est
// envoyé à un serveur. Téléchargé une fois, il reste dans le cache du navigateur.
import { grammar, instructions, question } from "./assistant.js";

const LIBRARY = "https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@0.2.89/+esm";
export const MODELS = [
  { id: "Qwen3.5-2B", name: "Version légère", size: "1,1 Go", memory: "2,5 Go" },
  { id: "Qwen3.5-4B", name: "Version précise, pour ordinateur", size: "2,4 Go", memory: "4 à 5 Go" },
];
let lib = null, engine = null, worker = null, format = null;

/** Pourquoi le modèle ne peut pas tourner ici, ou "". */
export async function obstacle() {
  const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
  if (!adapter) return "Ce navigateur ne sait pas faire tourner l'IA dans la page (WebGPU). Essaie avec une version récente de Chrome ou d'Edge.";
  format = adapter.features.has("shader-f16") ? "q4f16_1" : "q4f32_1";
  return "";
}
const full = id => `${id}-${format}-MLC`;
/** Le modèle déjà choisi, s'il est encore sur cet appareil. */
export async function downloaded() {
  const m = MODELS.find(m => m.id === localStorage.getItem("assistant-model"));
  if (!m) return null;      // évite de charger la bibliothèque pour rien
  lib ??= await import(LIBRARY);
  return await lib.hasModelInCache(full(m.id)) ? m : null;
}
export async function start(m, progress) {
  lib ??= await import(LIBRARY);
  worker?.terminate();
  worker = new Worker(new URL("./llm.worker.js", import.meta.url), { type: "module" });
  try {
    engine = await lib.CreateWebWorkerMLCEngine(worker, full(m.id), { initProgressCallback: p => progress(p.progress) });
  } catch (e) { stop(); throw e; }
  localStorage.setItem("assistant-model", m.id);
}
function stop() { worker?.terminate(); worker = engine = null; }
export const stopped = () => !engine;
/** Une demande, sur un projet de blocs `nodes` → { actions } ou { reponse }. `before` : échanges précédents, [{ role, text }]. */
export async function ask(text, project, blocks, nodes, before = []) {
  await engine.resetChat().catch(() => {});      // chaque demande repart de zéro : la mémoire est petite
  const out = await engine.chat.completions.create({
    messages: [{ role: "system", content: instructions(blocks) }, ...before.map(m => ({ role: m.role, content: m.text })), { role: "user", content: question(text, project) }],
    response_format: { type: "grammar", grammar: grammar(blocks, nodes) }, temperature: 0, max_tokens: 700, extra_body: { enable_thinking: false },
  }).catch(e => {
    if (!/context window/i.test(e?.message ?? e)) {      // carte graphique perdue, mémoire pleine… : il faut recharger
      console.error(e); stop();
      throw new Error("L'IA s'est arrêtée, sans doute par manque de mémoire. Rien n'a changé dans ton projet.");
    }
    if (before.length) return null;
    throw new Error("Ce projet est trop gros pour moi.");
  });
  if (!out) return ask(text, project, blocks, nodes);      // sans les échanges précédents, ça peut tenir
  const raw = out.choices[0].message.content;
  try { return JSON.parse(raw.slice(raw.indexOf("{"))); } catch { throw new Error("Ma réponse était trop longue : demande moins de choses à la fois."); }
}
