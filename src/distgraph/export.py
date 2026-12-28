"""Les chiffres du projet vers un tableur ou Python, et des lois depuis un tableur.

Un classeur .xlsx est une archive de fichiers XML : l'écrire et le lire tient ici en peu de lignes, sans autre bibliothèque.
"""
from __future__ import annotations

import base64
import csv
import io
import math
import re
import unicodedata
import zipfile
from xml.etree import ElementTree
from xml.sax.saxutils import escape

import numpy as np

from . import engine
from .analysis import VERSION, fingerprint
from .blocks import BLOCKS, SOURCES
from .composite import is_custom

LEVELS = (.01, .05, .25, .5, .75, .95, .99)
HEAD = ["Bloc", "Type", "Calcul", "Unité", "Moyenne", "Écart-type", "1 %", "5 %", "25 %", "Médiane", "75 %", "95 %", "99 %", "Erreur type"]
KEYS = ["bloc", "type", "calcul", "unite", "moyenne", "ecart_type", "q01", "q05", "q25", "mediane", "q75", "q95", "q99", "erreur_type"]
MOST_ROWS = 2000
DRAWN = 2000


def _label(graph, node):
    return graph.data["custom"][node["type"]].get("label", "Bloc") if is_custom(node) else BLOCKS[node["type"]].label


def _finite(x):
    return float(x) if x is not None and math.isfinite(x) else None


def figures(graph, seed=0, draws=engine.DEFAULT_SAMPLES, laws=None):
    """Une ligne par bloc (par élément pour un vecteur), avec les colonnes de HEAD ; None quand un chiffre n'existe pas."""
    from . import units
    laws, rows = laws or graph.evaluate(seed=seed, n_samples=draws), []
    for i, node in graph.top.items():
        ids = [i] + sorted(p for p in graph.ports if p.startswith(i + ":"))
        for k, key in enumerate(ids):
            law = laws.get(key, laws.get(graph.real(key)))
            if law is None:
                continue
            name = node["name"] + (f" (sortie {k + 1})" if k else "")
            if isinstance(law, ValueError):
                rows.append([name, _label(graph, node), "erreur : " + str(law), "", *[None] * 10])
                continue
            base = [_label(graph, node), "formule" if law.exact else "simulation", units.name(graph.dims.get(graph.real(key)))]
            rv = graph._built[graph.real(key)]
            if rv.dim:
                s = law.summary()
                for j in range(min(s["dim"], 256)):
                    if s.get("complex"):
                        rows += [[f"{name}[{j + 1}] (réel)", *base, _finite(s["mean"]["re"][j]), _finite(s["std"][j]), *[None] * 8], [f"{name}[{j + 1}] (imaginaire)", *base, _finite(s["mean"]["im"][j]), None, *[None] * 8]]
                    else:
                        lo, mid, hi = (_finite(s["plot"][w][j]) for w in ("lo", "mid", "hi"))
                        rows.append([f"{name}[{j + 1}]", *base, _finite(s["mean"]["re"][j]), _finite(s["std"][j]), None, lo, None, mid, None, hi, None, None])
            elif rv.is_complex:
                m = complex(law.mean)
                rows += [[name + " (réel)", *base, _finite(m.real), _finite(law.std), *[None] * 8], [name + " (imaginaire)", *base, _finite(m.imag), None, *[None] * 8]]
            else:
                rows.append([name, *base, _finite(law.mean), _finite(law.std), *(_finite(q) for q in law.quantile(np.array(LEVELS))), 0.0 if law.exact else _finite(law.error)])
    return rows[:MOST_ROWS]


def _safe(cell):
    """Un nom qui commence par = serait exécuté comme une formule par un tableur."""
    return "'" + cell if isinstance(cell, str) and cell[:1] in ("=", "+", "-", "@") else cell


def to_csv(rows, french=True):
    """CSV pour un tableur français (« ; » et virgule décimale), ou pour un programme (« , » et point)."""
    out = io.StringIO()
    w = csv.writer(out, delimiter=";" if french else ",", lineterminator="\n")
    w.writerow(HEAD if french else KEYS)
    for r in rows:
        w.writerow(["" if c is None else repr(c).replace(".", "," if french else ".") if isinstance(c, float) else _safe(c) for c in r])
    return ("\ufeff" if french else "") + out.getvalue()         # la marque du début fait lire les accents à Excel


def to_python(rows, graph):
    """Un dictionnaire {bloc: {moyenne, …}} à coller dans un script."""
    lines = [f"# Résultats calculés par distgraph {VERSION}, projet {fingerprint(graph.data)}", "resultats = {"]
    for r in rows:
        lines.append(f"    {r[0]!r}: {{" + ", ".join(f"{k!r}: {v!r}" for k, v in zip(KEYS[1:], r[1:]) if v not in (None, "")) + "},")
    return "\n".join([*lines, "}"]) + "\n"


# --- classeur Excel ----------------------------------------------------------------------
class Formula(str):
    """Une cellule calculée par le tableur."""


def _cell(ref, v, bold=False):
    style = ' s="1"' if bold else ""
    if v is None or v == "":
        return ""
    if isinstance(v, Formula):
        return f'<c r="{ref}"{style}><f>{escape(v)}</f></c>'
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return f'<c r="{ref}"{style}><v>{v!r}</v></c>' if math.isfinite(v) else ""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", str(v))
    return f'<c r="{ref}" t="inlineStr"{style}><is><t xml:space="preserve">{escape(text)}</t></is></c>'


def column(k):
    """0 -> A, 26 -> AA."""
    out = ""
    k += 1
    while k:
        k, r = divmod(k - 1, 26)
        out = chr(65 + r) + out
    return out


def write_xlsx(sheets):
    """{nom: lignes} -> octets d'un classeur. La première ligne de chaque feuille est en gras et reste visible."""
    out = io.BytesIO()
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    head = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    kinds = "application/vnd.openxmlformats-officedocument.spreadsheetml."
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        def put(name, text):
            z.writestr(zipfile.ZipInfo(name, (2000, 1, 1, 0, 0, 0)), head + text, zipfile.ZIP_DEFLATED)       # date fixe : même projet, même fichier
        put("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            f'<Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="{kinds}sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="{kinds}styles+xml"/>'
            + "".join(f'<Override PartName="/xl/worksheets/sheet{k}.xml" ContentType="{kinds}worksheet+xml"/>' for k in range(1, len(sheets) + 1)) + "</Types>")
        put("_rels/.rels", f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        put("xl/workbook.xml", f'<workbook {ns} xmlns:r="{rel}"><sheets>' + "".join(f'<sheet name="{escape(n, {chr(34): "&quot;"})}" sheetId="{k}" r:id="rId{k}"/>' for k, n in enumerate(sheets, 1)) + '</sheets><calcPr calcId="191029" fullCalcOnLoad="1"/></workbook>')
        put("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + "".join(f'<Relationship Id="rId{k}" Type="{rel}/worksheet" Target="worksheets/sheet{k}.xml"/>' for k in range(1, len(sheets) + 1))
            + f'<Relationship Id="rId{len(sheets) + 1}" Type="{rel}/styles" Target="styles.xml"/></Relationships>')
        put("xl/styles.xml", f'<styleSheet {ns}><fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><name val="Calibri"/></font></fonts><fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>'
            '<borders count="1"><border/></borders><cellStyleXfs count="1"><xf/></cellStyleXfs><cellXfs count="2"><xf xfId="0"/><xf xfId="0" fontId="1" applyFont="1"/></cellXfs></styleSheet>')
        for k, rows in enumerate(sheets.values(), 1):
            widths = [min(40, max(9, *(len(f"{r[c]:.6g}" if isinstance(r[c], float) else str(r[c])) + 2 for r in rows[:200] if c < len(r) and r[c] is not None and not isinstance(r[c], Formula)), 9)) for c in range(max(map(len, rows)))]
            body = "".join(f'<row r="{i}">' + "".join(_cell(f"{column(j)}{i}", v, i == 1) for j, v in enumerate(r)) + "</row>" for i, r in enumerate(rows, 1))
            put(f"xl/worksheets/sheet{k}.xml", f'<worksheet {ns}><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews><cols>'
                + "".join(f'<col min="{c}" max="{c}" width="{w}" customWidth="1"/>' for c, w in enumerate(widths, 1)) + f"</cols><sheetData>{body}</sheetData></worksheet>")
    return out.getvalue()


# Un tirage de la loi, écrit avec les fonctions du tableur ; {x} : la case du réglage x. RAND() peut valoir 0, jamais 1.
SAMPLERS = {
    "constant": "{value}", "die": "INT(RAND()*{sides})+1", "bernoulli": "IF(RAND()<{p},1,0)", "binomial": "CRITBINOM({n},{p},RAND())", "normal": "NORMINV(1-RAND(),{mu},{sigma})", "uniform": "{a}+({b}-{a})*RAND()",
    "exponential": "-{mean}*LN(1-RAND())", "lognormal": "LOGINV(1-RAND(),{mu},{sigma})", "gamma": "GAMMAINV(RAND(),{shape},{scale})", "chi2": "GAMMAINV(RAND(),{df}/2,2)", "geometric": "INT(LN(1-RAND())/LN(1-{p}))+1", "beta": "BETAINV(RAND(),{a},{b})", "weibull": "{scale}*(-LN(1-RAND()))^(1/{shape})",
    "rayleigh": "SQRT(-{power}*LN(1-RAND()))"}
GRID = 1000


def workbook(graph, seed=0, draws=engine.DEFAULT_SAMPLES):
    """Résultats, lois réutilisables avec un tirage vivant, quantiles de chaque bloc, variables et tirages conjoints."""
    laws = graph.evaluate(seed=seed, n_samples=draws)
    rows = figures(graph, laws=laws)
    real = [(i, n, laws.get(i, laws.get(graph.real(i)))) for i, n in graph.top.items()]
    real = [(i, n, l) for i, n, l in real if l is not None and not isinstance(l, ValueError) and not graph._built[graph.real(i)].is_complex and not graph._built[graph.real(i)].dim][:60]
    sheets = {"Résultats": [HEAD, *rows]}
    # Une loi par ligne : le même tableau peut être relu par « Ajuster une loi à des mesures (CSV, Excel)… ».
    sources, wide = [], 0
    for i, n in graph.top.items():
        if is_custom(n) or BLOCKS[n["type"]].group != SOURCES:
            continue
        settings = []
        for p in BLOCKS[n["type"]].params:
            if p.name == "dim":
                continue
            raw = n.get("params", {}).get(p.name, p.default)
            try:
                settings.append((p, p.read(raw, graph.variables) if p.kind in ("int", "float") else str(raw)))
            except ValueError:
                settings.append((p, str(raw)))
        sources.append((i, n, settings))
        wide = max(wide, len(settings))
    at = {i: k for k, (i, *_) in enumerate(real)}
    lines = [["Nom", "Loi", "Un tirage", *(w for k in range(1, wide + 1) for w in (f"Réglage {k}", f"Valeur {k}"))]]
    for r, (i, n, settings) in enumerate(sources, 2):
        cells = {p.name: f"{column(4 + 2 * k)}{r}" for k, (p, v) in enumerate(settings) if not isinstance(v, str)}
        try:
            draw = Formula(SAMPLERS[n["type"]].format(**cells))
        except KeyError:
            draw = Formula(f"INDEX(Quantiles!{column(at[i] + 1)}$2:{column(at[i] + 1)}${GRID + 1},1+INT(RAND()*{GRID}))") if i in at else ""
        lines.append([n["name"], BLOCKS[n["type"]].label, draw, *(w for p, v in settings for w in (p.label, float(v) if isinstance(v, float) else int(v) if isinstance(v, int) else v))])
    if sources:
        sheets["Lois"] = lines
    if real:
        p = (np.arange(GRID) + .5) / GRID
        q = [np.asarray(l.quantile(p), float) for *_, l in real]
        sheets["Quantiles"] = [["Probabilité", *(n["name"] for _, n, _ in real)], *([float(p[k]), *(float(c[k]) for c in q)] for k in range(GRID))]
    if graph.variables:
        sheets["Variables"] = [["Nom", "Valeur (unités SI)", "Unité"], *([v["name"], graph.variables[v["name"]], v.get("unit", "")] for v in graph.data["variables"])]
    if real:
        try:
            xs = engine.sample(DRAWN, *(graph.variable(i) for i, *_ in real), seed=seed)
            sheets["Tirages"] = [["Tirage", *(n["name"] for _, n, _ in real)], *([k + 1, *map(float, r)] for k, r in enumerate(np.stack([np.broadcast_to(x, DRAWN) for x in xs], 1)))]
        except ValueError:
            pass
    sheets["À lire"] = [["distgraph " + VERSION], ["Projet", fingerprint(graph.data)], ["Résultats : les chiffres de chaque bloc."], ["Lois : chaque source, avec un tirage qui change à chaque recalcul (F9)."],
                        ["Quantiles : la valeur dépassée avec chaque probabilité. Pour tirer un bloc : =INDEX(Quantiles!B$2:B$1001;1+ENT(ALEA()*1000))."], ["Tirages : les blocs d'une même ligne ont été tirés ensemble, leurs liens sont gardés."],
                        ["La feuille « Lois » peut être relue par distgraph : « Ajuster une loi à des mesures (CSV, Excel)… », puis ce fichier."]]
    return write_xlsx(sheets)


def export(graph, kind, seed=0, draws=engine.DEFAULT_SAMPLES, title="projet"):
    """{"name", "mime", "text"} ou {"name", "mime", "data"} (base64)."""
    if kind == "xlsx":
        return {"name": title + ".xlsx", "mime": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "data": base64.b64encode(workbook(graph, seed, draws)).decode()}
    if kind == "tex":
        from .document import document
        return {"name": title + ".tex", "mime": "application/x-tex", "text": document(graph, seed, draws, title)}
    rows = figures(graph, seed, draws)
    if kind == "python":
        return {"name": title + "_resultats.py", "mime": "text/x-python", "text": to_python(rows, graph)}
    if kind not in ("csv", "csv_en"):
        raise ValueError("Format inconnu.")
    return {"name": title + "_resultats.csv", "mime": "text/csv", "text": to_csv(rows, kind == "csv")}


# --- lecture ------------------------------------------------------------------------------
LIMIT = 60_000_000


def read_xlsx(raw):
    """Octets d'un classeur -> {feuille: lignes de textes et de nombres}."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            if sum(i.file_size for i in z.infolist()) > LIMIT:
                raise ValueError("Classeur trop gros.")

            def xml(name):
                data = z.read(name)
                if b"<!DOCTYPE" in data[:2000] or b"<!ENTITY" in data:
                    raise ValueError("Classeur illisible.")
                return ElementTree.fromstring(data)

            def local(e):
                return e.tag.rsplit("}", 1)[-1]

            def text(e):
                return "".join(t.text or "" for t in e.iter() if local(t) == "t")
            shared = [text(e) for e in xml("xl/sharedStrings.xml") if local(e) == "si"] if "xl/sharedStrings.xml" in z.namelist() else []
            targets = {e.get("Id"): e.get("Target") for e in xml("xl/_rels/workbook.xml.rels")}
            out = {}
            for sheet in (e for e in xml("xl/workbook.xml").iter() if local(e) == "sheet"):
                target = targets[next(v for k, v in sheet.attrib.items() if k.endswith("}id"))].lstrip("/")
                rows = []
                for row in (e for e in xml(target if target.startswith("xl/") else "xl/" + target).iter() if local(e) == "row"):
                    line = []
                    for c in row:
                        letters = re.match(r"[A-Z]+", c.get("r") or "")
                        k = len(line)
                        if letters:
                            k = 0
                            for ch in letters[0]:
                                k = 26 * k + ord(ch) - 64
                            k -= 1
                        if k > 2000:
                            break
                        line += [""] * (k - len(line))
                        v = next((e.text or "" for e in c if local(e) == "v"), "")
                        kind = c.get("t")
                        if kind == "s":
                            v = shared[int(v)]
                        elif kind == "inlineStr":
                            v = text(c)
                        elif kind not in ("str", "e", "b") and v:
                            v = float(v)
                        line.append(v)
                    rows.append(line)
                out[sheet.get("name")] = rows
            return out
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError, IndexError, StopIteration, ValueError) as e:
        raise ValueError(str(e) if str(e).startswith("Classeur") else "Ce fichier n'est pas un classeur Excel lisible (.xlsx).") from None


GREEK = {"μ": "mu", "µ": "mu", "σ": "sigma", "ν": "nu", "λ": "lambda", "α": "alpha", "β": "beta", "θ": "theta"}


def _plain(s):
    s = "".join(GREEK.get(c, c) for c in str(s))
    return re.sub(r"[^a-z0-9²]+", " ", unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()).strip()


def laws_in(rows):
    """Blocs décrits par un tableau : une ligne d'en-tête avec « Nom » et « Loi », puis une loi par ligne ; ou des quantiles."""
    rows = [r for r in rows if any(c not in ("", None) for c in r)]
    if len(rows) < 2:
        return []
    head = [_plain(c) for c in rows[0]]
    sources = {k: b for b in BLOCKS.values() if b.group == SOURCES for k in (_plain(b.label), _plain(b.type))}
    out = []
    if "loi" in head:
        at, named = head.index("loi"), head.index("nom") if "nom" in head else None
        for r in rows[1:501]:
            r = [*r, *[""] * (len(head) - len(r))]
            block = sources.get(_plain(r[at]))
            if block is None:
                continue
            known, params = {k: p for p in block.params for k in (_plain(p.label), _plain(p.name))}, {}
            pairs = [(r[k], r[k + 1]) for k in range(len(head) - 1) if head[k].startswith("reglage")] + [(rows[0][k], r[k]) for k in range(len(head)) if k not in (at, named) and not head[k].startswith(("reglage", "valeur"))]
            for label, value in pairs:
                p = known.get(_plain(label))
                if p is None or value == "":
                    continue
                if p.kind in ("int", "float") and isinstance(value, str):
                    value = value.strip().replace(",", ".")
                value = float(value) if p.kind == "float" and not isinstance(value, str) else int(value) if p.kind == "int" and not isinstance(value, str) and value == int(value) else value
                p.read(value) if p.kind != "text" else None
                params[p.name] = value
            out.append({"name": str(r[named] if named is not None and r[named] != "" else block.label)[:60], "type": block.type, "params": params})
        return out
    if head[0] in ("probabilite", "p", "proba", "quantile", "probability"):       # une loi par colonne, donnée par ses quantiles
        def number(c):
            try:
                return float(str(c).replace(",", "."))
            except ValueError:
                return math.nan
        table = np.array([[number(c) for c in [*r, *[""] * len(head)][:min(len(head), 40)]] for r in rows[1:]])
        for k in range(1, table.shape[1]):
            t = table[np.isfinite(table[:, 0]) & np.isfinite(table[:, k])]
            p, x = t[:, 0], t[:, k]
            if len(p) < 3 or (np.diff(p) <= 0).any() or (np.diff(x) < 0).any() or p[0] < 0 or p[-1] > 1 or x[0] == x[-1]:
                continue
            # La densité entre deux quantiles est la pente ; lue en 60 points réguliers.
            edges = np.linspace(x[0], x[-1], 61)
            keep = np.append(True, np.diff(x) > 0)
            y = np.diff(np.interp(edges, x[keep], np.maximum.reduceat(p, np.flatnonzero(keep)))) / np.diff(edges)
            mid = (edges[1:] + edges[:-1]) / 2
            top = y.max()
            points = [(x[0], y[0]), *zip(mid, y), (x[-1], y[-1])]
            out.append({"name": str(rows[0][k])[:60] or f"Loi {k}", "type": "drawn", "params": {"shape": " ; ".join(f"{a:.6g}:{10 * b / top:.4g}" for a, b in points)}})
    return out


def read_table(raw, sheet=None):
    """Un classeur : ses feuilles, les lois qu'il décrit, et le texte d'une feuille pour y chercher une loi."""
    book = read_xlsx(raw)
    if not book:
        raise ValueError("Ce classeur est vide.")
    if sheet not in book:
        sheet = next((s for s, rows in book.items() if _plain(s) == "lois" and laws_in(rows)), next(iter(book)))
    text = "\n".join("\t".join(repr(c) if isinstance(c, float) else re.sub(r"[\t\n]", " ", str(c)) for c in r) for r in book[sheet])
    return {"sheets": list(book), "sheet": sheet, "laws": laws_in(book[sheet]), "text": text}
