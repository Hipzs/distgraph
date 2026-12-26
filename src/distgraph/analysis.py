"""Analyses d'un résultat : d'où vient l'incertitude (indices de Sobol), budget de mesure (GUM), hasard ou ignorance, preuve du calcul."""
from __future__ import annotations

import hashlib
import json
import math
import platform

import numpy as np
import scipy

from . import engine
from .engine import NUMBERS, PARTS, NotExact, Sampler, _draw_cost, _reaches
from .knobs import real_number, statistic
from .laws import Samples
from .metrics import _num, chart, line, pct
from .reports import tidy

VERSION = "0.7.0"
DRAWS = 40_000


def origins(graph, node_id):
    """{nœud aléatoire du calcul: nom du bloc d'où il vient}, du plus en amont au plus en aval."""
    rv = graph.variable(node_id)
    roots, names = _reaches(rv, ())[0], {}
    for i in graph.order():
        built = graph._built.get(i)
        if not isinstance(built, ValueError) and built is not None:
            for r in _reaches(built, ())[0] & roots:
                names.setdefault(r, (i, graph.nodes[i]["name"]))
    return rv, {r: names.get(r, (str(k), f"Source {k + 1}")) for k, r in enumerate(roots)}


def influence(graph, node_id):
    """Part de la variance due à chaque source : seule (premier ordre) et avec les autres (total), puis le budget d'incertitude."""
    rv, names = origins(graph, node_id)
    real_number(rv)
    if rv.op in NUMBERS or not names:
        raise ValueError("Ce résultat est un nombre fixe : rien ne le fait varier.")
    groups = {}
    for r, (i, name) in names.items():
        groups.setdefault(i, (name, []))[1].append(r)
    if len(groups) > 60:
        raise ValueError("Trop de sources : au plus 60.")
    n = int(min(DRAWS, engine.MAX_DRAWS // max(1, _draw_cost(rv) * (len(groups) + 2)), 12_000_000 // (len(groups) + 2)))
    if n < 1000:
        raise ValueError("Ce projet est trop lourd pour cette analyse.")
    rng = np.random.default_rng(0)
    a, b = Sampler(n, rng, PARTS), Sampler(n, rng, PARTS)
    ya, yb = (np.broadcast_to(s.sample(rv), n).astype(float) for s in (a, b))
    fixed = {k: v for k, v in a.cache.items() if k.op in NUMBERS}
    mean = (ya.mean() + yb.mean()) / 2
    var = (((ya - mean) ** 2).mean() + ((yb - mean) ** 2).mean()) / 2
    if not var > 0:
        raise ValueError("Ce résultat ne varie pas dans les tirages.")
    rows = []
    for name, roots in groups.values():
        s = Sampler(n, rng)
        s.cache = {**fixed, **{r: (b if r in roots else a).sample(r) for r in names}}
        y = np.broadcast_to(s.sample(rv), n)
        alone = float(np.clip(((yb - mean) * (y - ya)).mean() / var, 0, 1))
        total = float(np.clip(((ya - y) ** 2).mean() / (2 * var), 0, 1))
        rows.append({"name": name, "alone": min(alone, total), "total": total})
    rows.sort(key=lambda r: -r["total"])
    std, both = math.sqrt(var), sum(r["alone"] for r in rows)
    top = rows[0]
    say = f"« {top['name']} » compte le plus : à elle seule, {_num(100 * top['alone'])} % de la variation du résultat."
    if len(rows) == 1:
        say = f"Tout vient de « {top['name']} ». Un bloc qui refait lui-même ses tirages (répéter, pertes cumulées, file…) compte pour une seule source."
    if len(rows) > 1 and both < .9:
        say += f" {_num(100 * (1 - both))} % viennent de sources qui agissent ensemble, pas d'une seule."
    report = [{"text": say}, {"bars": [[r["name"], r["total"], r["alone"]] for r in rows]},
              {"text": "Barre pleine : la source seule. Barre claire : avec ce qu'elle fait en se combinant aux autres. Une source à 0 % peut être remplacée par une constante."},
              {"table": {"head": ["Source", "Seule", "Avec les autres", "Écart-type si elle ne variait plus"],
                         "rows": [[r["name"], pct(r["alone"]), pct(r["total"]), std * math.sqrt(max(0, 1 - r["alone"]))] for r in rows]}},
              {"text": f"Écart-type actuel : {_num(std)}. Parts estimées sur {_num(n)} tirages, à 1 ou 2 points près."}]
    if set(np.unique(ya[:4000])) <= {0.0, 1.0}:         # oui ou non : ni intervalle, ni coefficient de sensibilité
        return tidy({"report": report})
    return tidy({"report": report + _budget(rv, groups, ya)})


def _budget(rv, groups, y):
    """Tableau GUM : incertitude type de chaque source, coefficient de sensibilité, contribution ; comparé à la simulation."""
    if any(r.dim or r.is_complex for _, rs in groups.values() for r in rs):
        return [{"title": "Budget d'incertitude"}, {"text": "Le tableau demande des sources simples : ici, une source est un vecteur ou un nombre complexe."}]
    solver, info = engine.ExactSolver(), []
    for name, roots in groups.values():
        for r in roots:
            try:
                law = solver.law(r)
            except NotExact:
                law = Samples(np.broadcast_to(Sampler(20_000, 1).sample(r), 20_000))
            info.append((name, r, float(law.mean), float(law.std)))
    if not all(math.isfinite(m) and math.isfinite(s) for *_, m, s in info):
        return [{"title": "Budget d'incertitude"}, {"text": "Impossible ici : une source n'a pas d'écart-type fini."}]
    k = len(info)
    x = np.tile([m for *_, m, _ in info], (2 * k + 1, 1))
    for j, (*_, s) in enumerate(info):
        x[2 * j + 1, j] += s / 2
        x[2 * j + 2, j] -= s / 2
    s = Sampler(2 * k + 1, 0)
    s.cache = {r: x[:, j] for j, (_, r, *_) in enumerate(info)}
    try:
        f = np.broadcast_to(s.sample(rv), 2 * k + 1).astype(float)
    except ValueError:
        f = np.full(2 * k + 1, np.nan)
    lo, hi = (float(v) for v in np.quantile(y, (.025, .975)))
    u = float(y.std())
    out = [{"title": "Budget d'incertitude (GUM)"}]
    parts = [(name, m, s, (f[2 * j + 1] - f[2 * j + 2]) / s if s else 0.0) for j, (name, _, m, s) in enumerate(info)]
    together = math.sqrt(sum((c * s) ** 2 for *_, s, c in parts))
    if np.isfinite(f).all() and together > 0 and len(np.unique(y[:2000])) > 20:
        out += [{"table": {"head": ["Source", "Valeur", "u", "Sensibilité", "Apport", "Part"],
                           "rows": [[name, m, s, c, abs(c * s), pct((c * s / together) ** 2)] for name, m, s, c in sorted(parts, key=lambda p: -abs(p[2] * p[3]))]}},
                {"stats": [["Résultat", float(f[0])], ["Incertitude type", together], ["Élargie (k = 1,96)", 1.96 * together]]},
                {"text": f"À 95 % : {_num(float(f[0]))} ± {_num(1.96 * together)}, soit de {_num(f[0] - 1.96 * together)} à {_num(f[0] + 1.96 * together)} par le calcul du GUM."}]
        near = abs(together / u - 1) < .05 and abs(f[0] - y.mean()) < .1 * u and max(abs(f[0] - 1.96 * together - lo), abs(f[0] + 1.96 * together - hi)) < .15 * u
        out.append({"text": f"Par simulation (supplément 1 du GUM) : de {_num(lo)} à {_num(hi)}. " + ("Les deux s'accordent." if near else "Les deux diffèrent : le calcul est courbe ou les lois dissymétriques. Garde l'intervalle simulé.")})
    else:
        out += [{"stats": [["Incertitude type", u], ["De", lo], ["À", hi]]}, {"text": "Intervalle à 95 % par simulation. Le tableau du GUM demande un résultat qui varie en douceur avec chaque source : ce n'est pas le cas ici."}]
    return out


# --- hasard ou ignorance -----------------------------------------------------------------
OUTER = 80


def ignorance(graph, node_id, outer=OUTER, budget=12):
    """Deux boucles. Dehors, ce qu'on connaît mal (sources marquées, variables données à ± près) ; dedans, le vrai hasard."""
    import time
    data = graph.data
    vague = [n for n in data.get("nodes", []) if n.get("unknown") and n["id"] in graph.top]
    spread = {v["name"]: float(v["spread"]) for v in data.get("variables", []) if v.get("spread")}
    if not vague and not spread:
        raise ValueError("Dis d'abord ce que tu connais mal : coche une source, ou donne un ± à une variable.")
    for n in vague:
        rv = graph.variable(n["id"])
        if rv.dim or rv.is_complex:
            raise ValueError(f"« {n['name']} » est un vecteur ou un nombre complexe : seule une source simple peut être marquée.")
    base = real_number(graph.variable(node_id))
    rng, end = np.random.default_rng(0), time.monotonic() + budget
    # Une seule simulation conjointe des inconnues, répartie au mieux.
    drawn = Sampler(outer, rng, 1)
    known = {n["id"]: np.broadcast_to(drawn.sample(graph.variable(n["id"])), outer) for n in vague}
    from scipy.special import ndtri
    moved = {k: graph.variables[k] + s * ndtri((rng.permutation(outer) + rng.random(outer)) / outer) for k, s in spread.items()}
    laws, lost = [], 0
    for j in range(outer):
        nodes = [{**n, "type": "constant", "params": {"value": float(known[n["id"]][j])}} if n["id"] in known else n for n in data["nodes"]]
        edges = [e for e in data.get("edges", []) if e["to"] not in known]
        variables = [{**v, "value": float(moved[v["name"]][j]) if v["name"] in moved else v.get("value", 0)} for v in data.get("variables", [])]
        try:
            law, = engine.evaluate([type(graph)({**data, "nodes": nodes, "edges": edges, "variables": variables}).variable(node_id)], n_samples=8000)
            if isinstance(law, ValueError):
                raise law
            laws.append(law)
        except ValueError:
            lost += 1               # une valeur interdite, par exemple un écart-type négatif
        if time.monotonic() > end and len(laws) >= 25:
            break
    if len(laws) < 20:
        raise ValueError("Trop de valeurs tirées sont interdites : réduis les ±.")
    whole, = engine.evaluate([base], n_samples=40_000)
    means, stds = np.array([l.mean for l in laws]), np.array([l.std for l in laws])
    lo, mid, hi = (float(v) for v in np.quantile(means, (.05, .5, .95)))
    event = all(set(np.round(np.atleast_1d(l.quantile(np.array([.0001, .9999]))), 9)) <= {0.0, 1.0} for l in laws)
    share = float(means.var() / (means.var() + (stds ** 2).mean())) if means.var() + (stds ** 2).mean() > 0 else 0.0
    show = pct if event else (lambda v: v)
    word = _percent if event else _num
    out = [{"stats": [["Valeur centrale", show(mid)], ["Au plus bas (5 %)", show(lo)], ["Au plus haut (95 %)", show(hi)]]},
           {"text": f"{'La probabilité' if event else 'La moyenne'} est mal connue : elle peut être n'importe où entre {word(lo)} et {word(hi)}, 9 fois sur 10. Mieux connaître les entrées resserre cette plage ; faire plus de tirages, non."}]
    if not event:
        a, b = min(float(l.quantile(np.array(.005))) for l in laws), max(float(l.quantile(np.array(.995))) for l in laws)
        x = np.linspace(a, b, 121)
        F = np.array([l.cdf(x) for l in laws])
        q = np.quantile(F, (.05, .5, .95), axis=0)
        out += [chart([line(x, q[1], "cumul le plus plausible")], "valeur", "Répartition, et ce qu'on en ignore", unit="%", bands=[{"x": x, "lo": q[0], "hi": q[2], "of": 0}]),
                {"text": "La courbe dit le hasard. La bande dit l'ignorance : la vraie courbe y est 9 fois sur 10."},
                {"stats": [["Part de l'ignorance", pct(share)], ["Part du hasard", pct(1 - share)]]}]
        rows = []
        for p in (.05, .5, .95):
            v = np.array([float(l.quantile(np.array(p))) for l in laws])
            rows.append([f"{round(100 * p)} %", *(float(t) for t in np.quantile(v, (.05, .5, .95)))])
        out.append({"table": {"head": ["Quantile", "Bas", "Central", "Haut"], "rows": rows}})
    out.append({"text": f"{len(laws)} mondes possibles calculés" + (f", {lost} écartés car impossibles" if lost else "") + f". Tout mélangé, la moyenne vaut {word(whole.mean) if not isinstance(whole, ValueError) else '—'}."})
    return tidy({"report": out})


def _percent(p):
    return "moins de 0,01 %" if 0 < p < 1e-4 else _num(100 * p) + " %"


# --- preuve du calcul --------------------------------------------------------------------
def fingerprint(data):
    """Empreinte du projet : change dès qu'une valeur, un fil ou un bloc change ; pas quand un bloc est déplacé."""
    keep = {"variables": data.get("variables", []), "edges": sorted(json.dumps({k: e.get(k) for k in ("from", "to", "port", "out")}, sort_keys=True) for e in data.get("edges", [])),
            "nodes": sorted(json.dumps({k: n.get(k) for k in ("id", "type", "name", "params", "unknown")}, sort_keys=True) for n in data.get("nodes", [])),
            "custom": data.get("custom", {}), "matrices": data.get("matrices", {})}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


def proof(graph, seed=0, draws=engine.DEFAULT_SAMPLES):
    """Chaque résultat est recalculé avec une autre graine : une simulation qui a assez tourné redonne la même chose."""
    first, again = graph.evaluate(seed=seed, n_samples=draws), None
    if any(not isinstance(l, ValueError) and not l.exact for l in first.values()):
        again = type(graph)(graph.data).evaluate(seed=seed + 1, n_samples=draws)
    rows, bad = [], 0
    for i, node in graph.top.items():
        key = i if i in first else graph.real(i)
        law = first.get(key)
        if law is None:
            continue
        if isinstance(law, ValueError):
            rows.append([node["name"], "—", "en erreur", "", ""])
            continue
        if law.exact:
            rows.append([node["name"], "formule", "exact", "", "sûr"])
            continue
        other = again[key]
        n, value, error, verdict = getattr(law, "n", None) or len(getattr(law, "samples", [])), "", "", "vecteur ou complexe : à lire élément par élément"
        if isinstance(law, Samples) and not isinstance(other, ValueError):
            rv = graph._built[graph.real(key)]
            error = float(rv.detail[1].get("stderr") or 0) if rv.op in NUMBERS and rv.detail else law.error
            gap = abs(law.mean - other.mean)
            error = error or gap / math.sqrt(2)         # un nombre tiré de lois simulées : son erreur se lit dans l'écart entre les deux essais
            scale = max(law.std, abs(law.mean), 1e-300)
            ok = gap <= 5 * math.hypot(error, error) + 1e-12 * scale and error <= .01 * scale
            rare = 0 < law.mean < 1 and set(np.unique(law.samples[:1000])) <= {0.0, 1.0}
            if rare and error > .1 * law.mean:
                ok = False
            never = rv.op not in NUMBERS and law.std == 0       # rien n'a bougé : un événement trop rare pour ces tirages, ou impossible
            ok = ok and not never
            bad += not ok
            verdict = "a assez tourné" if ok else "toujours la même valeur : trop rare pour ces tirages" if never else "pas assez de tirages"
            value = law.mean
        rows.append([node["name"], f"{n:,} tirages".replace(",", "\u202f"), value, error, verdict])
    facts = [["distgraph", VERSION], ["Python", platform.python_version()], ["numpy", np.__version__], ["scipy", scipy.__version__],
             ["Graine", str(seed)], ["Tirages demandés", f"{draws:,}".replace(",", "\u202f")], ["Empreinte du projet", fingerprint(graph.data)]]
    said = "Tous les résultats sont des formules exactes." if again is None else "Toutes les simulations ont assez tourné." if not bad else f"{bad} résultat{'s' * (bad > 1)} demande{'nt' * (bad > 1)} plus de tirages."
    return tidy({"facts": facts, "rows": rows, "ok": not bad, "report": [{"text": said}, {"table": {"head": ["Bloc", "Calcul", "Moyenne", "Erreur type", "Verdict"], "rows": rows}},
                 {"text": "Chaque simulation est refaite avec une autre graine. « A assez tourné » : les deux s'accordent, et l'erreur reste sous 1 % de l'échelle du résultat."},
                 {"title": "De quoi refaire ce calcul"}, {"table": {"head": ["", ""], "rows": facts}}]})
