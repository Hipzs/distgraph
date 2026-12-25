// Reconnaissance du français, hors de la page pour qu'elle reste fluide. Modèle Kroko ASR (Banafo, CC-BY-SA),
// un Zipformer au fil de l'eau converti par le projet sherpa-onnx, exécuté sur le processeur par ONNX Runtime.
import { Fbank } from "./fbank.js";

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const MODEL = "https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-fr-kroko-2025-08-06/resolve/08b84b7b7cf519be9817e9c16919d96a7a8bad91/";
const SIZES = { "encoder.onnx": 70.1, "decoder.onnx": .6, "joiner.onnx": .4, "tokens.txt": .01 };
const WINDOW = 141, STEP = 128, BINS = 80;           // le modèle lit 1,41 s de son à la fois et avance de 1,28 s
let ort, encoder, decoder, joiner, tokens;

async function file(name, progress) {
  const cache = await caches.open("distgraph-dictee").catch(() => null), known = await cache?.match(MODEL + name);
  if (known) { progress(1); return known.arrayBuffer(); }
  const r = await fetch(MODEL + name);
  if (!r.ok) throw new Error(`${name} : ${r.status}`);
  const parts = [], reader = r.body.getReader();
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length; progress(Math.min(1, got / (SIZES[name] * 1e6)));
  }
  const all = new Blob(parts);
  await cache?.put(MODEL + name, new Response(all)).catch(() => {});      // disque plein : on s'en passe
  return all.arrayBuffer();
}
const loading = (async () => {
  const names = Object.keys(SIZES), total = names.reduce((s, n) => s + SIZES[n], 0), share = {};
  const [e, d, j, t] = await Promise.all([import(ORT + "ort.wasm.min.mjs").then(m => { ort = m; }), ...names.map(n => file(n, x => {
    share[n] = x * SIZES[n] / total; postMessage({ progress: Object.values(share).reduce((a, b) => a + b, 0) });
  }))]).then(all => all.slice(1));
  ort.env.wasm.wasmPaths = ORT; ort.env.wasm.numThreads = 1;
  tokens = new TextDecoder().decode(t).trim().split("\n").map(line => line.slice(0, line.lastIndexOf(" ")));
  const open = bytes => ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  encoder = await open(e); decoder = await open(d); joiner = await open(j);
})();
loading.then(() => postMessage({ ready: true }), e => { postMessage({ error: e.message }); close(); });

const zeros = m => {
  const dims = m.shape.map(d => typeof d === "number" ? d : 1), n = dims.reduce((a, b) => a * b, 1);
  return m.type === "int64" ? new ort.Tensor("int64", new BigInt64Array(n), dims) : new ort.Tensor("float32", new Float32Array(n), dims);
};
let turn, bank, state, said, context;
async function begin(id) {
  turn = id; bank = new Fbank(); said = []; state = {};
  for (const m of encoder.inputMetadata) if (m.name !== "x") state[m.name] = zeros(m);
  context = await look([0, 0]);
}
const look = async last => (await decoder.run({ y: new ort.Tensor("int64", BigInt64Array.from(last, BigInt), [1, 2]) })).decoder_out;
const text = () => new TextDecoder().decode(Uint8Array.from(said.flatMap(i => { const b = tokens[i].match(/^<0x(..)>$/); return b ? [parseInt(b[1], 16)] : [...new TextEncoder().encode(tokens[i])]; }))).replace(/▁/g, " ").trim();

async function advance() {
  while (bank.frames.length >= WINDOW) {
    const x = new Float32Array(WINDOW * BINS);
    for (let i = 0; i < WINDOW; i++) x.set(bank.frames[i], i * BINS);
    bank.frames.splice(0, STEP);
    const out = await encoder.run({ x: new ort.Tensor("float32", x, [1, WINDOW, BINS]), ...state });
    for (const k of Object.keys(state)) state[k] = out["new_" + k];
    const [, count, width] = out.encoder_out.dims, before = said.length;
    for (let i = 0; i < count; i++) {                 // à chaque pas, le signe le plus probable ; 0 = rien de nouveau
      const here = new ort.Tensor("float32", out.encoder_out.data.slice(i * width, (i + 1) * width), [1, width]);
      const { data } = (await joiner.run({ encoder_out: here, decoder_out: context })).logit;
      let best = 0;
      for (let k = 1; k < data.length; k++) if (data[k] > data[best]) best = k;
      if (best > 1) { said.push(best); context = await look([0, ...said].slice(-2)); }
    }
    if (said.length > before) postMessage({ turn, text: text() });
  }
}
let queue = loading.catch(() => {});                  // un message après l'autre
onmessage = ({ data }) => {
  queue = queue.then(async () => {
    if (data.begin) return begin(data.begin);
    if (data.turn !== turn) return;                   // reste d'une écoute abandonnée
    if (data.sound) bank.add(data.sound);
    if (data.end) bank.add(new Float32Array(16000 * 2.6));      // du silence, pour que la fin de la phrase sorte
    await advance();
    if (data.end) postMessage({ turn, final: true, text: text() });
  }).catch(e => { console.error(e); postMessage({ turn: data.turn ?? data.begin, error: String(e.message ?? e) }); });
};
