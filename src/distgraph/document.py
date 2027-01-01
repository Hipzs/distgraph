"""Un document LaTeX écrit à partir du projet : chaque bloc, ses réglages, ses formules, son calcul et sa courbe."""
from __future__ import annotations

import math
import re
import time


from . import engine
from .analysis import proof
from .blocks import BLOCKS, SOURCES
from .composite import is_custom
from .derivation import NoDerivation, derive
from .metrics import _num
from .units import name as unit_name, quantity, show

BUDGET = 25             # secondes de calcul formel pour tout le document
MATH = {"≤": r"\le ", "≥": r"\ge ", "≠": r"\ne ", "≈": r"\approx ", "±": r"\pm ", "×": r"\times ", "·": r"\cdot ", "÷": r"\div ", "√": r"\surd ", "∞": r"\infty ", "→": r"\to ", "←": r"\leftarrow ", "∈": r"\in ", "∑": r"\sum ", "∫": r"\int ",
        "α": r"\alpha ", "β": r"\beta ", "γ": r"\gamma ", "δ": r"\delta ", "ε": r"\varepsilon ", "θ": r"\theta ", "λ": r"\lambda ", "μ": r"\mu ", "µ": r"\mu ", "ν": r"\nu ", "π": r"\pi ", "ρ": r"\rho ", "σ": r"\sigma ", "τ": r"\tau ", "φ": r"\varphi ", "χ": r"\chi ",
        "ω": r"\omega ", "Ω": r"\Omega ", "Φ": r"\Phi ", "Σ": r"\Sigma ", "Δ": r"\Delta ", "Λ": r"\Lambda ", "𝔼": r"\mathbb{E}", "−": "-", "′": "'", "²": "^2", "³": "^3", "₀": "_0", "₁": "_1", "₂": "_2", "ₖ": "_k", "ᵢ": "_i", "₃": "_3"}
PLAIN = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#", "%": r"\%", "_": r"\_", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}", "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}",
         "«": r"\og ", "»": r"\fg{}", "’": "'", "…": r"\ldots{}", "—": "---", "–": "--", "€": r"\euro{}", "°": r"\textdegree{}", "\u202f": r"\,", "\u00a0": "~", "œ": r"\oe{}", "Œ": r"\OE{}", "\n": " ", "₁₀": ""}


def text(s):
    """Texte ordinaire -> LaTeX : aucun signe du projet ne peut devenir une commande."""
    out = []
    for c in str(s):
        if c in PLAIN:
            out.append(PLAIN[c])
        elif c in MATH:
            out.append(f"\\ensuremath{{{MATH[c].strip() if c not in '²³₀₁₂₃ₖᵢ′' else '{}' + MATH[c]}}}")
        elif ord(c) < 128 or c in "àâäçéèêëîïôöùûüÿÀÂÄÇÉÈÊËÎÏÔÖÙÛÜæÆñÑ":
            out.append(c)
        else:
            out.append("?")
    return re.sub(r"(?<=\d)e(-?)\+?0*(\d+)", r"\\ensuremath{\\cdot 10^{\1\2}}", "".join(out)).replace(r"\og  ", r"\og ").replace(r" \fg", r"\fg")


def formula(f):
    f = "".join(MATH.get(c, c if ord(c) < 128 or c in "àâçéèêëîïôùûü" else "") for c in f)
    f = f.replace("E[", r"\mathbb{E}[")
    return f if len(f) < 105 else rf"\resizebox{{\ifdim\width>\linewidth\linewidth\else\width\fi}}{{!}}{{$\displaystyle {f}$}}"


def equations(lines):
    return "".join(f"\\[ {formula(f)} \\]\n" for f in lines)


def _value(v):
    if v is None:
        return "---"
    if isinstance(v, dict):
        return "---" if v.get("p") is None else text(_num(100 * v["p"]) + " %")
    return text(_num(v)) if isinstance(v, (int, float)) else text(v)


def table(head, rows, widths=None):
    n = max([len(head), *map(len, rows)])
    cols = "l" + "r" * (n - 1) if widths is None else widths
    line = lambda r: " & ".join([*r, *[""] * n][:n]) + r" \\" + "\n"
    big = n > 5
    body = f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n" + (line(map(text, head)) + "\\midrule\n" if any(head) else "") + "".join(line(map(_value, r)) for r in rows) + "\\bottomrule\n\\end{tabular}"
    return "\\begin{center}\n" + (f"\\resizebox{{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}}{{!}}{{{body}}}" if big else body) + "\n\\end{center}\n"


def _points(x, y, most=120):
    keep = [(float(a), float(b)) for a, b in zip(x, y) if a is not None and b is not None and math.isfinite(a) and math.isfinite(b)]
    step = max(1, len(keep) // most)
    keep = keep[::step] + ([keep[-1]] if keep and (len(keep) - 1) % step else [])
    return " ".join(f"({a:.6g},{b:.6g})" for a, b in keep)


COLORS = ["blue!70!black", "orange!90!black", "teal", "red!75!black", "violet", "brown", "gray", "olive"]


def _ticks(x):
    """Cinq graduations rondes environ : pgfplots en met trop quand les nombres sont longs."""
    x = [v for v in x if v is not None and math.isfinite(v)]
    a, b = min(x), max(x)
    raw = (b - a) / 5
    step = 10 ** math.floor(math.log10(raw))
    step *= next(k for k in (1, 2, 5, 10) if k * step >= raw)
    return ",".join(f"{k * step:.10g}" for k in range(math.ceil(a / step), math.floor(b / step) + 1))


def curve(plot, label):
    """La densité ou les probabilités d'un bloc."""
    if plot.get("kind") not in ("bars", "density") or len(plot["x"]) < 2:
        return ""
    bars = plot["kind"] == "bars"
    if bars and len(plot["x"]) > 80:
        bars = False
    style = "ycomb, mark=*, mark size=1.2pt, thick, blue!70!black" if bars else "no marks, thick, blue!70!black, fill=blue!12"
    close = "" if bars else r" \closedcycle"
    return ("\\begin{center}\n\\begin{tikzpicture}\n\\begin{axis}[width=0.78\\linewidth, height=5cm, ymin=0, axis lines=left, /pgf/number format/use comma, "
            f"scaled ticks=false, tick label style={{/pgf/number format/fixed, /pgf/number format/precision=6, /pgf/number format/1000 sep={{\\,}}}}, xtick={{{_ticks(plot['x'])}}}, xlabel={{{text(label)}}}, ylabel={{{'probabilité' if plot['kind'] == 'bars' else 'densité'}}}, enlarge x limits=0.03]\n"
            f"\\addplot[{style}] coordinates {{{_points(plot['x'], plot['y'])}}}{close};\n\\end{{axis}}\n\\end{{tikzpicture}}\n\\end{{center}}\n")


def chart(c):
    """Une courbe d'un rapport de bloc."""
    lines = [l for l in c["lines"] if _points(l["x"], l["y"])]
    if not lines:
        return ""
    kind = {(True, True): "loglogaxis", (True, False): "semilogxaxis", (False, True): "semilogyaxis"}.get((bool(c.get("logx")), bool(c.get("logy"))), "axis")
    many = 1 < len(lines) <= 6
    out = f"\\begin{{center}}\n\\begin{{tikzpicture}}\n\\begin{{{kind}}}[width=0.78\\linewidth, height=5.5cm, axis lines=left, /pgf/number format/use comma, xlabel={{{text(c.get('xlab', ''))}}}, title={{{text(c.get('title', ''))}}}{', legend pos=outer north east, legend cell align=left, legend style={font=\\footnotesize, draw=none}' if many else ''}]\n"
    for k, l in enumerate(lines[:8]):
        style = "only marks, mark size=0.8pt" if l.get("points") else "no marks, thick" + (", dashed" if l.get("dash") else "")
        out += f"\\addplot[{style}, {COLORS[k % 8]}] coordinates {{{_points(l['x'], l['y'])}}};\n" + (f"\\addlegendentry{{{text(l['name'])}}}\n" if many else "")
    return out + f"\\end{{{kind}}}\n\\end{{tikzpicture}}\n\\end{{center}}\n"


def report(parts):
    out = ""
    for p in parts or []:
        if p.get("title"):
            out += f"\\paragraph{{{text(p['title'])}}}\n"
        elif p.get("text"):
            out += text(p["text"]) + "\n\n"
        elif p.get("stats"):
            out += table([k for k, _ in p["stats"]], [[v for _, v in p["stats"]]], "c" * len(p["stats"]))
        elif p.get("table"):
            out += table(p["table"]["head"], p["table"]["rows"][:40])
        elif p.get("chart"):
            out += chart(p["chart"])
    return out


HEAD = r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[french]{babel}
\usepackage{lmodern}
\usepackage{amsmath,amssymb,booktabs,graphicx,textcomp,eurosym}
\usepackage[margin=2.3cm]{geometry}
\usepackage{pgfplots}
\pgfplotsset{compat=1.15}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}\setlength{\parskip}{6pt}
"""


def document(graph, seed=0, draws=engine.DEFAULT_SAMPLES, title="projet", budget=BUDGET):
    """`budget` : secondes laissées à SymPy pour développer les calculs ; 0 pour s'en passer."""
    res = graph.summaries(seed=seed, n_samples=draws)
    end = time.monotonic() + budget
    order = {i: k for k, i in enumerate(graph.order())}
    tops = sorted((i for i in graph.top if i in res), key=lambda i: order.get(graph.real(i), 0))
    used = {e["from"] for e in graph.edges if e["to"] in graph.top}
    ends = [i for i in tops if i not in used]
    label = lambda n: graph.data["custom"][n["type"]].get("label", "Bloc") if is_custom(n) else BLOCKS[n["type"]].label
    unit = lambda i: unit_name(graph.dims.get(graph.real(i)))
    chance = lambda i: not is_custom(graph.top[i]) and (BLOCKS[graph.top[i]["type"]].percent or graph.top[i]["type"] in ("logic", "tolerance", "strength", "detect", "compare", "bernoulli", "logistic", "naive_bayes"))

    def amount(i, v):
        if v is None or not math.isfinite(v):
            return "infini"
        return _num(100 * v) + " %" if chance(i) else show(v, unit(i))

    def headline(i):
        r = res[i]
        if "error" in r:
            return "en erreur"
        if r.get("vector"):
            return f"vecteur de {r['dim']} éléments"
        if r.get("complex"):
            return f"{_num(r['mean'][0])} {'−' if r['mean'][1] < 0 else '+'} {_num(abs(r['mean'][1]))} i"
        return amount(i, r["mean"])
    out = [HEAD, f"\\title{{{text(title.replace('_', ' '))}}}\n\\author{{}}\n\\date{{\\today}}\n\\begin{{document}}\n\\maketitle\n",
           "\\section{Ce que calcule ce projet}\n",
           f"Ce projet enchaîne {len(tops)} blocs. Chaque bloc reçoit des valeurs qui dépendent du hasard, et en donne d'autres. Une formule exacte est utilisée quand elle existe ; sinon, le résultat est estimé par {_num(draws)} tirages au hasard.\n\n".replace("\u202f", r"\,"),
           table(["Résultat", "Bloc", "Moyenne", "Calcul"], [[graph.top[i]["name"], label(graph.top[i]), headline(i), "formule" if res[i].get("exact") else "tirages" if "error" not in res[i] else "---"] for i in ends], "llrl")]
    if graph.variables:
        out += ["\\subsection*{Variables}\n", table(["Nom", "Valeur"], [[v["name"], _num(graph.variables[v["name"]] / (quantity("1 " + v["unit"])[0] if v.get("unit") else 1)) + (" " + v["unit"] if v.get("unit") else "")] for v in graph.data["variables"]], "lr")]
    out.append("\\section{Les blocs, un par un}\n")
    late = 0
    for i in tops:
        n, r = graph.top[i], res[i]
        block = None if is_custom(n) else BLOCKS[n["type"]]
        out.append(f"\\subsection{{{text(n['name'])}}}\n\\textbf{{{text(label(n))}.}} {text(graph.data['custom'][n['type']].get('help', '') if block is None else block.help)}\n\n")
        feeds = {}
        for e in graph.edges:
            if e["to"] == i and e["from"] in graph.top:
                feeds.setdefault(int(e.get("port", 0)), []).append(graph.top[e["from"]]["name"])
        if feeds:
            names = [p[0] for p in block.inputs] if block else [f"entrée {k + 1}" for k in range(max(feeds) + 1)]
            out.append("Reçoit : " + " ; ".join(f"{text(names[k] if k < len(names) else 'entrée')} $\\leftarrow$ {', '.join(map(text, v))}" for k, v in sorted(feeds.items())) + ".\n\n")
        settings = []
        for p in block.params if block else ():
            raw = n.get("params", {}).get(p.name, p.default)
            port = next((k for k, v in block.fallback.items() if v == p.name), None)
            if p.name == "dim" and raw in (1, "1") or port in feeds or p.kind == "matrix":
                continue
            settings.append([p.label, dict(p.choices).get(raw, raw) if p.kind == "choice" else (_num(raw) if isinstance(raw, (int, float)) else str(raw)[:90])])
        if settings:
            out.append(table(["Réglage", "Valeur"], settings, "lp{9cm}"))
        if "error" in r:
            out.append(f"Ce bloc n'est pas calculable : {text(r['error'])}\n\n")
            continue
        rv = graph._built[graph.real(i)]
        if r.get("literal") and r["literal"].get("lines"):
            out.append("\\paragraph{Formule, avec les variables}\n" + equations(r["literal"]["lines"]))
        if (r.get("expected") or {}).get("tex"):
            out.append("\\paragraph{Espérance, avec les variables}\n" + equations(["E[X] = " + r["expected"]["tex"], *filter(None, [r["expected"].get("note")])]))
        for key, title, sign in (("std", "Écart-type", r"\sigma = "), ("var", "Variance", r"\sigma^2 = "), ("median", "Médiane", r"\text{médiane} = ")):
            if line := (r.get("spread") or {}).get(key):
                out.append(f"\\paragraph{{{title}, avec les variables}}\n" + equations([sign + line["tex"], *line.get("notes", [])]))
        if lines := (r.get("spread") or {}).get("quantiles"):
            told = list(dict.fromkeys(t for l in lines if l for t in l.get("notes", [])))
            out.append("\\paragraph{Quantiles, avec les variables}\n" + equations([rf"q_{{{round(100 * p)}\,\%}} = {l['tex']}" for (p, _), l in zip(r["quantiles"], lines) if l and p != .5] + told))
        if r.get("formula"):
            out.append("\\paragraph{Formule, avec les valeurs}\n" + equations([*r["formula"], *([r["expectation"]] if r.get("expectation") else [])]))
        elif not r["exact"]:
            out.append("\\paragraph{Calcul} Pas de formule connue : ce bloc est simulé. " + text(f"Erreur type sur la moyenne : {_num(r['stderr'])}." if r.get("stderr") else "") + "\n\n")
        if r["exact"] and block and block.group != SOURCES and not rv.dim and not r.get("complex") and "metric" not in r and "versus" not in r:
            if time.monotonic() > end:
                late += 1
            else:
                try:
                    done = derive(rv, seconds=min(6, max(1, end - time.monotonic())))
                    out.append("\\paragraph{Le calcul, étape par étape}\n" + "".join(f"\\textit{{{text(s['title'])}.}} {text(s['text'])}\n{equations(s['lines'])}" for s in done["steps"]) + text(done["check"]) + "\n\n")
                except (NoDerivation, ValueError):
                    pass
        if not r.get("vector") and not r.get("complex") and "metric" not in r and r.get("std", 0) is not None and r.get("nature") != "point":
            out.append(table(["Moyenne", "Écart-type", *(f"{round(100 * p)} %" for p, _ in r["quantiles"])], [[amount(i, r["mean"]), show(r["std"], unit(i)), *(show(v, unit(i)) for _, v in r["quantiles"])]], "c" * (2 + len(r["quantiles"]))))
            out.append(curve(r["plot"], n["name"] + (f" ({unit(i)})" if unit(i) else "")))
        out.append(report(r.get("report")))
    if late and budget:
        out.append(f"\nLe développement de {late} bloc{'s' * (late > 1)} a été laissé de côté : il aurait pris trop de temps.\n")
    check = proof(graph, seed, draws)
    out += ["\\section{De quoi refaire ce calcul}\n", report([check["report"][0], *check["report"][2:]])]
    if any(row[1] not in ("formule", "—") for row in check["rows"]):
        out.append(table(["Bloc", "Calcul", "Moyenne", "Erreur type", "Verdict"], check["rows"]))
    return "".join(out) + "\\end{document}\n"
