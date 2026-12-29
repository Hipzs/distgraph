// Le résultat en une phrase : « Environ 2 fois sur 3, tu obtiens entre 5 et 9. »

const whole = n => n.toLocaleString("fr-FR");
const tidy = x => +x.toPrecision(2);
/** Une probabilité dite comme à l'oral. `exact` : sans « environ » quand la fraction tombe juste. */
export function times(p, exact = false) {
  if (p >= 1) return "toujours";
  if (p <= 0) return "jamais";
  if (p < .095) return p < 1e-7 ? "moins de 1 fois sur 10 millions" : `environ 1 fois sur ${whole(tidy(1 / p))}`;
  if (p > .905) return 1 - p < 1e-7 ? "presque toujours" : `presque toujours, sauf environ 1 fois sur ${whole(tidy(1 / (1 - p)))}`;
  let best = null;
  for (const n of [2, 3, 4, 5, 6, 10]) {
    const k = Math.min(n - 1, Math.max(1, Math.round(p * n))), gap = Math.abs(p - k / n);
    if (!best || gap < best.gap - .012) best = { k, n, gap };
  }
  return `${exact && best.gap < 1e-9 ? "" : "environ "}${best.k} fois sur ${best.n}`;
}
const capital = s => s[0].toUpperCase() + s.slice(1);

/** Les valeurs voisines les plus serrées qui réunissent au moins 60 % des chances ; à égalité, les plus probables puis les plus centrales. */
function core({ x, y }, middle) {
  let best = null, sum = 0, i = 0;
  for (let j = 0; j < x.length; j++) {
    sum += y[j];
    while (sum - y[i] >= .6 - 1e-9) sum -= y[i++];
    if (sum < .6 - 1e-9) continue;
    const c = { i, j, p: sum, wide: x[j] - x[i], off: Math.abs((x[i] + x[j]) / 2 - middle) };
    const order = best && (c.wide - best.wide || (Math.abs(c.p - best.p) > 1e-9 ? best.p - c.p : c.off - best.off));
    if (!best || order < 0) best = c;
  }
  return best;
}
/** La valeur sous laquelle tombe une part `q` des tirages, lue sur le dessin. */
function at({ x, cdf, width, kind }, q) {
  const edge = i => x[i] + (kind === "histogram" ? width / 2 : 0), j = cdf.findIndex(c => c >= q);
  if (j < 0) return edge(x.length - 1);
  if (j === 0) return edge(0);
  return edge(j - 1) + (edge(j) - edge(j - 1)) * (q - cdf[j - 1]) / (cdf[j] - cdf[j - 1]);
}
/** Arrondi à la finesse utile : le vingtième de l'écart entre les deux bornes. */
function round(v, gap) {
  const step = 10 ** Math.floor(Math.log10(gap / 5));
  return +(Math.round(v / step) * step).toPrecision(12);
}

/** Rien si aucune phrase simple ne dit ce résultat. */
export function phrase(r, event, say) {
  if (!r || r.error || r.vector || r.complex || r.versus || r.metric !== undefined) return "";
  if (r.detection) return `Quand H1 est vraie, le test réagit ${times(r.detection.pd)}. Quand H0 est vraie, il se trompe ${times(r.detection.pfa)}.`;
  if (event) {
    if (!r.exact && r.mean <= 0) return `Cela n'est jamais arrivé en ${whole(r.n)} tirages.`;
    if (!r.exact && r.mean >= 1) return `C'est arrivé à chacun des ${whole(r.n)} tirages.`;
    return r.mean <= 0 ? "Cela n'arrive jamais." : `Cela arrive ${times(r.mean, r.exact)}.`;
  }
  const p = r.plot;
  if (r.nature === "point" || !p?.cdf?.length) return "";
  if (p.kind === "bars") {
    const { x, y } = p;
    if (x.length === 1) return "";
    if (x.length === 2) return `${capital(times(y[0], r.exact))}, tu obtiens ${say(x[0])} ; sinon, ${say(x[1])}.`;
    const c = core(p, r.mean ?? r.quantiles[2][1]);
    if (!c) return "";
    const values = c.i === c.j ? say(x[c.i]) : c.j === c.i + 1 ? `${say(x[c.i])} ou ${say(x[c.j])}` : `entre ${say(x[c.i])} et ${say(x[c.j])}`;
    return `${capital(times(Math.min(c.p, 1), r.exact))}, tu obtiens ${values}.`;
  }
  const mass = (p.atoms ?? []).reduce((a, b) => b[1] > (a?.[1] ?? .1) ? b : a, null);          // max(X, 0) : zéro revient sans cesse
  if (mass) return `${capital(times(mass[1]))}, tu obtiens exactement ${say(mass[0])}.`;
  const lo = at(p, 1 / 6), hi = at(p, 5 / 6);
  if (hi > lo && say(round(lo, hi - lo)) === say(round(hi, hi - lo))) return `Tu obtiens presque toujours environ ${say(round(lo, hi - lo))}.`;
  return hi > lo ? `Environ 2 fois sur 3, tu obtiens entre ${say(round(lo, hi - lo))} et ${say(round(hi, hi - lo))}.` : "";
}
