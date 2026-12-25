// Dictée sans serveur : le micro est lu et transcrit dans la page. Aucun son, aucun texte ne quitte l'appareil.
// Le modèle (voice.worker.js) est téléchargé à la première utilisation, puis gardé par le navigateur.
export const SIZE = "71 Mo";
const RATE = 16000, BLOCK = 1600;                    // un paquet = 0,1 s
const QUIET = 15, NOTHING = 80, LONGEST = 300;       // en paquets : silence qui termine, attente sans parole, durée maximale

const MIC = `registerProcessor("mic", class extends AudioWorkletProcessor {
  constructor() { super(); this.block = new Float32Array(${BLOCK}); this.n = 0; }
  process([[x]]) {
    for (const v of x ?? []) { this.block[this.n++] = v; if (this.n === ${BLOCK}) { this.port.postMessage(this.block); this.n = 0; } }
    return true;
  }
})`;

/** Repère la fin de la phrase : du silence après de la parole. Rend "" , "fin" ou "rien". */
export function ending() {
  let floor = .02, spoke = 0, quiet = 0, n = 0;
  return block => {
    let sum = 0;
    for (const v of block) sum += v * v;
    const level = Math.sqrt(sum / block.length);
    floor = Math.min(level, floor * 1.02 + 1e-6);      // le bruit de fond, suivi lentement
    const loud = level > Math.max(.004, Math.min(.03, 3 * floor));      // une longue phrase sans pause ne devient pas du « bruit »
    n++; quiet = loud ? 0 : quiet + 1; spoke += loud;
    return spoke >= 2 && quiet >= QUIET || n >= LONGEST ? "fin" : spoke < 2 && n >= NOTHING ? "rien" : "";
  };
}

let worker = null, ready = null, turn = 0;
function load(progress) {
  if (ready) return ready;
  worker = new Worker(new URL("./voice.worker.js", import.meta.url), { type: "module" });
  ready = new Promise((ok, fail) => {
    worker.onmessage = e => { if (e.data.progress != null) progress(e.data.progress); if (e.data.ready) ok(); if (e.data.error) fail(new Error(e.data.error)); };
    worker.onerror = e => fail(new Error(e.message || "module introuvable"));
  });
  ready.catch(() => { worker?.terminate(); worker = ready = null; });
  return ready;
}

/** Écoute une phrase. `on.progress(0..1)`, `on.start()`, `on.text(texte provisoire)`.
 *  Rend { stop(), abort(), done } ; `done` donne le texte final, "" si rien n'a été dit ou si c'est abandonné. */
export function listen(on) {
  const me = ++turn;
  let stream, ctx, over = false, end, aborted = false;
  const release = () => { stream?.getTracks().forEach(t => t.stop()); ctx?.close().catch(() => {}); stream = ctx = null; };
  const finish = () => { if (over) return; over = true; release(); end?.(); };
  const done = (async () => {
    try {
      // Le micro d'abord : la demande d'autorisation suit ainsi directement le toucher.
      stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
      if (over) return "";
      ctx = new AudioContext({ sampleRate: RATE });
      const code = URL.createObjectURL(new Blob([MIC], { type: "text/javascript" }));
      await Promise.all([ctx.audioWorklet.addModule(code), load(on.progress)]);
      URL.revokeObjectURL(code);
      if (over) return "";
      worker.postMessage({ begin: me });
      const stopped = new Promise(ok => end = ok), silence = ending(), mic = new AudioWorkletNode(ctx, "mic", { numberOfOutputs: 0 });
      let heard = true;
      const text = new Promise((ok, fail) => {
        worker.onmessage = ({ data }) => { if (data.turn !== me) return; if (data.error) fail(new Error(data.error)); else if (data.final) ok(data.text); else if (!aborted) on.text(data.text); };
        worker.onerror = e => fail(new Error(e.message));
      });
      text.catch(finish);
      mic.port.onmessage = ({ data }) => {
        if (over) return;
        worker.postMessage({ turn: me, sound: data });
        const s = silence(data);
        if (s) { heard = s === "fin"; finish(); }
      };
      ctx.createMediaStreamSource(stream).connect(mic);
      await ctx.resume();
      on.start();
      await stopped;
      if (aborted || !heard) return "";
      worker.postMessage({ turn: me, end: true });
      return tidy(await text);
    } finally { over = true; release(); }
  })();
  return { stop: finish, abort: () => { aborted = true; finish(); }, done };
}

// --- le texte ------------------------------------------------------------------------
const UNITS = { zéro: 0, un: 1, une: 1, deux: 2, trois: 3, quatre: 4, cinq: 5, six: 6, sept: 7, huit: 8, neuf: 9, dix: 10, onze: 11, douze: 12, treize: 13,
  quatorze: 14, quinze: 15, seize: 16, vingt: 20, vingts: 20, trente: 30, quarante: 40, cinquante: 50, soixante: 60, cent: 100, cents: 100, mille: 1000 };
function value(words) {
  let total = 0, part = 0;
  for (const w of words) {
    const v = UNITS[w];
    if (v === undefined) continue;                                // « et » de « vingt et un »
    if (v === 1000) { total += (part || 1) * 1000; part = 0; }
    else if (v === 100) part = part ? part * 100 : 100;
    else if (v === 20 && part % 100 === 4) part += 76;            // quatre-vingts
    else part += v;
  }
  return total + part;
}
const WORD = Object.keys(UNITS).sort((a, b) => b.length - a.length).join("|"), TENS = "vingt|trente|quarante|cinquante|soixante";
const L = "(?<![\\p{L}\\d'])", R = "(?![\\p{L}\\d'])";
const NUMBER = `(?:${WORD})(?:-et-(?:une?|onze)${R}|(?<=${TENS}) et (?:une?|onze)${R}|[ -](?:${WORD})${R})*`;
const FULL = new RegExp(`${L}(${NUMBER})${R}(?: virgule (${NUMBER})${R})?( pour ?cents?${R})?`, "giu");

/** « deux virgule cinq » → « 2,5 », et les confusions habituelles de la dictée. « un dé » reste « un dé ». */
export function tidy(text) {
  return text.replace(/’/g, "'").replace(FULL, (all, whole, decimals, percent, at, full) => {
    const words = s => s.toLowerCase().split(/[ -]/);
    if (/^une?$/i.test(whole) && !decimals && !percent && !/\b(entre|à|de) (\S+ )?et $|virgule $/i.test(full.slice(0, at))) return all;
    let out = String(value(words(whole)));
    if (decimals) {                                               // « zéro virgule zéro cinq » : les zéros comptent
      const d = words(decimals), zeros = d.findIndex(w => w !== "zéro");
      out += "," + "0".repeat(zeros < 0 ? d.length : zeros) + (zeros < 0 ? "" : value(d.slice(zeros)));
    }
    return out + (percent ? " %" : "");
  }).replace(/\bcaussien/gi, "gaussien").replace(/(^|[,.] )mais (?=l'|le |la |les |en |une? )/gi, (_, a) => a + (a ? "mets " : "Mets "))
    .replace(/ (et|est)[.,?]?$/i, "").trim();      // syllabe entendue dans le silence final
}
