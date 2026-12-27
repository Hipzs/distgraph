// Un poste d'essai : un navigateur gardé ouvert, piloté comme le ferait une personne, et un journal de chaque geste.
//   Ouvrir :  node tools/essai/poste.js ouvrir <nom> <pc|tel> <dossier> [adresse]
//   Agir   :  node tools/essai/poste.js <nom> <dossier> '<gestes en JSON>'
const http = require("http"), fs = require("fs"), path = require("path");
const [mode, ...rest] = process.argv.slice(2);
const HELP = 'gestes : ["clic","texte ou x,y"] ["double","x,y"] ["glisser","x1,y1","x2,y2"] ["ecrire","texte"] ["vider"] ["touche","Enter"] ["defiler","x,y",300] ["choisir","x,y","option"] ["attendre",1000] ["exercice","titre"]';

if (mode === "ouvrir") serve(...rest); else ask(mode, ...rest);

function ask(name, dir, text) {
  let acts;
  try { acts = JSON.parse(text ?? "[]"); if (!Array.isArray(acts)) throw 0; if (typeof acts[0] === "string") acts = [acts]; } catch { console.log("JSON illisible. " + HELP); process.exit(1); }
  const req = http.request({ socketPath: path.join(dir, name + ".sock"), method: "POST" }, r => { let s = ""; r.on("data", d => s += d); r.on("end", () => console.log(s)); });
  req.on("error", e => { console.log("Poste fermé : " + e.message); process.exit(1); });
  req.end(JSON.stringify(acts));
}

async function serve(name, kind, dir, url = "https://hipzs.github.io/distgraph/") {
  const { chromium, devices } = require("playwright");
  const phone = kind === "tel", browser = await chromium.launch();
  const page = await (await browser.newContext(phone ? { ...devices["Pixel 7"], deviceScaleFactor: 1 } : { viewport: { width: 1440, height: 860 } })).newPage();
  browser.on("disconnected", () => process.exit(0));        // navigateur fermé : le poste aussi
  page.setDefaultTimeout(5000);
  const sock = path.join(dir, name + ".sock"), log = path.join(dir, name + ".jsonl"), t0 = Date.now();
  let shot = 0, exercise = null, errors = [];
  const note = o => fs.appendFileSync(log, JSON.stringify({ t: Math.round((Date.now() - t0) / 1000), exercise, ...o }) + "\n");
  page.on("pageerror", e => { errors.push(String(e)); note({ error: String(e) }); });
  page.on("dialog", d => { errors.push("Message du navigateur : " + d.message()); d.accept(); });
  const at = s => { const m = String(s).match(/^\s*(\d+)\s*,\s*(\d+)\s*$/); return m && [+m[1], +m[2]]; };
  const tap = (x, y) => phone ? page.touchscreen.tap(x, y) : page.mouse.click(x, y);
  const find = async words => {              // comme à l'œil : seulement ce qui est visible
    for (const exact of [true, false]) {
      const all = page.getByText(words, { exact }), n = await all.count();
      for (let i = 0; i < n; i++) if (await all.nth(i).isVisible()) return all.nth(i);
    }
    throw new Error(`« ${words} » n'est pas visible à l'écran`);
  };
  const DO = {
    async clic(w) { const p = at(w); if (p) return tap(...p); const l = await find(w); return phone ? l.tap() : l.click(); },
    async double(w) { await page.mouse.dblclick(...at(w)); },
    async glisser(a, b) {
      const [p, q] = [at(a), at(b)];
      if (!phone) { await page.mouse.move(...p); await page.mouse.down(); await page.mouse.move(...q, { steps: 12 }); return page.mouse.up(); }
      const c = await page.context().newCDPSession(page), send = (type, pts) => c.send("Input.dispatchTouchEvent", { type, touchPoints: pts.map(([x, y]) => ({ x, y })) });
      await send("touchStart", [p]);
      for (let i = 1; i <= 12; i++) await send("touchMove", [[p[0] + (q[0] - p[0]) * i / 12, p[1] + (q[1] - p[1]) * i / 12]]);
      await send("touchEnd", []); await c.detach();
    },
    ecrire: s => page.keyboard.type(String(s)), touche: k => page.keyboard.press(k),
    async vider() { await page.keyboard.press("Control+A"); await page.keyboard.press("Delete"); },
    async defiler(w, dy) { const p = at(w); if (phone) return DO.glisser(`${p[0]},${p[1]}`, `${p[0]},${Math.max(5, Math.min(830, p[1] - dy))}`); await page.mouse.move(...p); await page.mouse.wheel(0, dy); },
    async choisir(w, option) { const s = await page.evaluateHandle(([x, y]) => document.elementFromPoint(x, y)?.closest("select"), at(w)); if (!s.asElement()) throw new Error("pas de liste à cet endroit"); await s.asElement().selectOption({ label: option }); },
    attendre: ms => page.waitForTimeout(Math.min(ms, 15000)), exercice: async t => { exercise = t; },
  };
  await page.goto(url);
  await page.waitForSelector(".node .mean", { timeout: 90000, state: "attached" });
  if (fs.existsSync(sock)) fs.unlinkSync(sock);
  http.createServer((req, res) => {
    let s = "";
    req.on("data", d => s += d); req.on("end", async () => {
      let said = "";
      for (const [what, ...args] of JSON.parse(s)) {
        try { if (!DO[what]) throw new Error("geste inconnu. " + HELP); await DO[what](...args); note({ what, args }); } catch (e) { said = `Échec de ${what} ${JSON.stringify(args)} : ${e.message.split("\n")[0]}`; note({ what, args, failed: said }); break; }
        await page.waitForTimeout(120);
      }
      await page.waitForTimeout(900);
      const file = path.join(dir, `${name}-${String(++shot).padStart(3, "0")}.png`);
      await page.screenshot({ path: file });
      res.end([said, ...errors.splice(0).map(e => "ERREUR DU SITE : " + e), "Écran : " + file].filter(Boolean).join("\n"));
    });
  }).listen(sock, () => console.log("prêt " + name));
}
