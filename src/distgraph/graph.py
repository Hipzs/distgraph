"""Projet enregistré par l'interface : chargement, calcul, export Python."""
from __future__ import annotations

import csv
import io
import json
import keyword
import re
import unicodedata
from pathlib import Path

import numpy as np
from scipy import stats

from . import adc, engine, expression, learning, planning, processes, radar, rare, reports, rules, trials, units, versus
from .blocks import BLOCKS
from .composite import Flat, is_custom, unfold, without_panels
from .methods import method
from .formulas import between, describe, describe_component, expectation, given_probability, named
from .matrices import as_matrix
from .laws import Continuous, Samples, VectorLaw
from .nature import Nature
from .tails import Tails
from .variables import check_name, constant, keeping, variable

MORE = {"data_table": learning, "linear_fit": learning, "logistic_fit": learning, "bayes_class": learning, "hidden_groups": learning, "bootstrap": learning, "model_quality": learning, "accelerated_life": trials, "adaptive_threshold": radar, "function_of": expression, "interpolate": expression, "learned": processes, "linked": processes, "position_zone": rare, "power_of": expression,
        "queue_time": processes, "radar_echo": radar, "random_path": processes, "rare_event": rare, "schedule": planning, "state_chain": processes, "symbol_errors": radar, "value_of": expression}
API = {n: getattr(engine, n) for n in (
    "complex_normal", "complex_normal_vector", "constant", "constant_modulus", "dependence", "die", "discrete", "exponential", "from_scipy", "gamma", "k_law", "kth_largest", "kth_smallest", "maximum", "minimum",
    "detect", "given", "law_distance", "likely_first", "mixture", "nakagami", "normal", "normal_vector", "product", "quantile_match", "rayleigh", "rice", "roc_area", "student", "test_power", "threshold", "total", "uniform", "vector_of", "weibull", "where",
    "all_of", "any_of", "at_least", "best_cut", "between", "best_order", "compound_sum", "drawn_law", "estimate_precision", "expected_shortfall", "expert_law", "extreme_law", "forecast_check", "interim_risk", "none_of",
    "out_of_range", "return_level", "uptime")} | {n: getattr(m, n) for n, m in MORE.items()}
MAX_DIM = 256          # au-delà, passer par Python
INLINE_DIM = 8
LATE = "Une entrée est en erreur."
OTHER_NAMES = {"Graph", "complex", "matrix", "print", "range", "stats", "variable"}


def _is_event(law):
    """Une loi qui ne prend que les valeurs 0 et 1."""
    values = getattr(law, "samples", None) if hasattr(law, "samples") else getattr(law, "values", None)
    return values is not None and np.ndim(values) == 1 and bool(np.isin(values, (0, 1)).all())


class Graph:
    """Un projet. `Graph.load("projet.json")["dégâts"]` rend la variable du bloc nommé."""

    def __init__(self, data):
        self.data, self.drawn = data, {n["id"]: n for n in data.get("nodes", [])}
        data = unfold(data)
        self.edges = data.get("edges", [])
        scopes = {n["id"] for n in data.get("nodes", []) if n.get("type") == "scope"}
        self.scoped = {f"{e['from']}:{e['out']}" if e.get("out") else e["from"] for e in data.get("edges", []) if e["to"] in scopes}
        wired = {e["to"]: f"{e['from']}:{e['out']}" if e.get("out") else e["from"] for e in data.get("edges", [])}
        self.profiled = {n["id"]: (wired[n["id"]], n.get("params") or {}) for n in data.get("nodes", []) if n.get("type") == "profile" and n["id"] in wired}
        nodes, edges = without_panels(data.get("nodes", []), data.get("edges", []))
        self.top = {n["id"]: n for n in nodes}      # tels que dessinés, blocs composés compris
        flat = Flat(data) if any(map(is_custom, self.top.values())) else None
        self.ports, self.inside, self.problems = (flat.ports, flat.inside, flat.problems) if flat else ({}, {}, {})
        self.nodes = {}
        for n in flat.nodes if flat else nodes:
            if n.get("type") not in BLOCKS:
                raise ValueError(f"Bloc inconnu : {n.get('type')!r}")
            if n["id"] in self.nodes:
                raise ValueError(f"Identifiant en double : {n['id']!r}")
            if n["type"] == "vector" and "cov" in n.get("params", {}):
                n["params"].setdefault("corr", "matrix")        # projets d'avant ce choix
            self.nodes[n["id"]] = n
        self.wires = {i: {} for i in self.nodes}
        for e in flat.edges if flat else edges:
            if e["from"] not in self.nodes or e["to"] not in self.nodes:
                raise ValueError("Un fil est relié à un bloc absent.")
            self.wires[e["to"]].setdefault(int(e.get("port", 0)), []).append(e["from"])
        self._built, self._arrays = {}, {}
        self.variables, self.unit_of = {}, {}
        for v in data.get("variables", []):
            name = check_name(str(v.get("name", "")))
            if name in API or name in OTHER_NAMES:
                raise ValueError(f"« {name} » est réservé : choisis un autre nom de variable.")
            if name in self.variables:
                raise ValueError(f"Variable en double : {name}")
            self.variables[name] = float(variable(name, v.get("value", 0)))
            if v.get("unit"):
                if (got := units.unit(v["unit"])) is None:
                    raise ValueError(f"Unité inconnue : « {v['unit']} ».")
                self.unit_of[name] = got[1]
        # Sans aucune unité dans le projet, rien n'est vérifié : le calcul ne ralentit pas.
        self.has_units = bool(self.unit_of) or any(units.quantity(v) for n in self.nodes.values() for v in n.get("params", {}).values() if isinstance(v, str))
        self.dims = {}

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text("utf-8")))

    def names(self):
        return [n["name"] for n in self.top.values()]

    def __getitem__(self, name):
        ids = [i for i, n in self.top.items() if n["name"] == name]
        if len(ids) != 1:
            raise KeyError(f"{'Aucun bloc' if not ids else 'Plusieurs blocs'} « {name} ». "
                           f"Blocs : {', '.join(self.names())}")
        return self.variable(ids[0])

    def order(self):
        """Tri topologique ; les blocs pris dans une boucle sont laissés de côté."""
        done, left = [], dict(self.nodes)
        while True:
            ready = [i for i in left
                     if all(s not in left for srcs in self.wires[i].values() for s in srcs)]
            if not ready:
                return done
            for i in ready:
                done.append(i)
                del left[i]

    def matrix(self, key):
        """Matrice importée, ou saisie dans le bloc d'identifiant `key`."""
        if key not in self._arrays:
            if key in self.nodes:
                m = as_matrix(self.nodes[key]["params"]["cov"]["rows"])
            else:
                raw = self.data.get("matrices", {}).get(key)
                if raw is None:
                    raise ValueError("Matrice importée introuvable : importe-la à nouveau.")
                m = np.array(raw["re"], float)
                if raw.get("im"):
                    m = m + 1j * np.array(raw["im"], float)
            if max(m.shape) > MAX_DIM:
                raise ValueError(f"Au plus {MAX_DIM} éléments ici ; au-delà, utilise Python.")
            self._arrays[key] = m
        return self._arrays[key]

    def _matrix_code(self, node_id, raw, file):
        if not isinstance(raw, dict) or not ("rows" in raw or "ref" in raw):
            raise ValueError("Covariance manquante.")
        if "ref" not in raw:
            self.nodes[node_id].setdefault("params", {})["cov"] = raw
        key = node_id if "rows" in raw else str(raw["ref"])
        m = self.matrix(key)
        if file is None:
            return f"matrix({key!r})"
        if len(m) <= INLINE_DIM:
            return repr(m.tolist())
        return f"Graph.load({file!r}).matrix({key!r})"

    def expression(self, node_id, names, file=None):
        node, block = self.nodes[node_id], BLOCKS[self.nodes[node_id]["type"]]
        raw = node.get("params", {})
        params = {p.name: p.read(raw.get(p.name, p.default), self.variables) for p in block.params}
        params["_names"] = set(self.variables)
        for p in block.params:
            if p.kind == "matrix" and params["corr"] == "matrix":
                params[p.name] = self._matrix_code(node_id, params[p.name], file)
        inputs = []
        for port, (label, _) in enumerate(block.inputs):
            srcs = self.wires[node_id].get(port, [])
            if not srcs and port in block.fallback:
                inputs.append(repr(params[block.fallback[port]]))
                continue
            if not srcs and block.optional:
                inputs.append(None)
                continue
            if not srcs:
                raise ValueError("Branche au moins une entrée." if block.variadic
                                 else f"Branche l'entrée « {label} ».")
            inputs += srcs if block.variadic else srcs[:1]
        return block.code([i and names.get(i, i) for i in inputs], params)

    def variable(self, node_id):
        """La variable aléatoire d'un bloc ; ValueError si elle n'est pas calculable."""
        self._build()
        out = self._built[self.real(node_id)]
        if isinstance(out, ValueError):
            raise self._cause(node_id)
        return out

    def real(self, node_id):
        """Bloc simple derrière un bloc composé (« n5 », ou « n5:1 » pour sa deuxième sortie)."""
        return self.ports.get(node_id, node_id)

    def _cause(self, node_id):
        """L'erreur d'un bloc ; pour un bloc composé, celle du bloc fautif à l'intérieur."""
        prefix = self.inside.get(str(node_id).split(":")[0])
        for i, e in self._built.items() if prefix else ():
            if i.startswith(prefix) and isinstance(e, ValueError) and str(e) != LATE:
                return e if i in self.problems else ValueError(f"{self.nodes[i]['name']} : {e}")
        return self._built[self.real(node_id)]

    def _build(self):
        if self._built:
            return
        for i in self.nodes:
            self._built[i] = ValueError("Ce bloc est pris dans une boucle.")
        for pos, i in enumerate(self.order()):
            srcs = {s for ss in self.wires[i].values() for s in ss}
            if i in self.problems:
                self._built[i] = ValueError(self.problems[i])
                continue
            if any(isinstance(self._built[s], ValueError) for s in srcs):
                self._built[i] = ValueError(LATE)
                continue
            names = {s: f"_{n}" for n, s in enumerate(srcs)}
            try:
                # Sûr : l'expression ne contient que des noms générés ici et des
                # paramètres convertis en nombres ou choisis dans une liste.
                scope = {"__builtins__": {"range": range, "complex": complex}, "_number": constant, "stats": stats, "matrix": self.matrix, **API,
                         **{n: variable(n, v) for n, v in self.variables.items()},
                         **{names[s]: self._built[s] for s in srcs}}
                self._built[i] = eval(keeping(self.expression(i, names), self.variables), scope)
                if self.has_units:
                    self.dims[i] = units.dimensions(self, self.nodes[i], {port: [self.dims.get(s) for s in ss] for port, ss in self.wires[i].items()})
            except ValueError as e:
                self._built[i] = e

    def solve(self, block, variable, target, stat="mean", level=None):
        """Valeur de `variable` pour laquelle l'espérance du bloc vaut `target` (nom ou identifiant du bloc).
        stat : "mean", "std", "quantile" (level : probabilité), "below" ou "above" (level : seuil)."""
        from .solve import solve
        ids = [i for i, n in self.top.items() if n["name"] == block] or [i for i in self.top if i == block]
        if len(ids) != 1:
            raise KeyError(f"{'Aucun bloc' if not ids else 'Plusieurs blocs'} « {block} ».")
        return solve(self, ids[0], variable, target, stat=stat, level=level)["value"]

    def _check_events(self, out):
        """Une entrée « 0 ou 1 » attend un événement : un dé branché là donnerait un résultat faux sans rien dire."""
        for i in self.order():
            if i not in out or isinstance(out[i], ValueError):
                continue
            wires, block = self.wires[i], BLOCKS[self.nodes[i]["type"]]
            if any(isinstance(out.get(s), ValueError) for ss in wires.values() for s in ss):
                out[i] = ValueError(LATE)
                continue
            node = self._built[i]
            if getattr(node, "op", "") == "versus" and node.params["kind"] == "joint" and node.params["options"]["measure"] != "spearman":
                wild = [name for name, x in zip("XY", node.inputs) if not x.is_complex and Tails(self.solver).missing(x)[1]]
                if wild:
                    out[i] = ValueError(f"{wild[0]} a une variance infinie : cette mesure n'existe pas. Choisis la corrélation des rangs.")
            if getattr(node, "op", "") == "metric" and node.params["kind"] in ("shortfall", "order", "availability", "precision"):
                spread = node.params["kind"] == "precision" and node.params["options"].get("what", "mean") != "median"
                for x in node.inputs:
                    if not x.is_complex and Tails(self.solver).missing(x)[spread]:
                        out[i] = ValueError(f"Une entrée {'a un écart-type infini' if spread else 'na pas de moyenne'} : ce calcul n'existe pas. Lis plutôt un quantile.".replace("na pas", "n'a pas"))
            for port, (_, accepts) in enumerate(block.inputs):
                for s in wires.get(port, []) if accepts == "0 ou 1" else ():
                    if s in out and not _is_event(out[s]):
                        out[i] = ValueError(f"« {self.nodes[s]['name']} » donne des nombres, pas un oui ou non. Pose d'abord une question avec « Comparer ».")

    def evaluate(self, **options):
        """{id: Law ou ValueError} pour tous les blocs."""
        self._build()
        shown = set(self.nodes)
        if self.ports:          # le contenu d'un bloc composé n'est pas affiché : on ne calcule que ses sorties
            shown = {self.real(i) for i in [*self.top, *self.ports]}
            shown |= {s for i in shown if self.nodes[i]["type"] in ("given", "detect", "compare", "convert") or BLOCKS[self.nodes[i]["type"]].report for ss in self.wires[i].values() for s in ss}
        ok = {i: v for i, v in self._built.items() if i in shown and not isinstance(v, ValueError)}
        self.solver = engine.ExactSolver()
        self.solver.names = {v: self.nodes[i].get("name", "") for i, v in self._built.items() if isinstance(v, engine.RV)}
        laws = dict(zip(ok, engine.evaluate(ok.values(), solver=self.solver, **options)))
        out = {i: laws.get(i, self._built[i]) for i in self.nodes if i in shown}
        self._check_events(out)
        return {**out, **{p: self._cause(p) if isinstance(out[i], ValueError) else out[i] for p, i in self.ports.items()}}

    def _early(self, emit):
        """Envoie chaque bloc ordinaire dès que sa loi est connue ; le résumé complet suit, une fois tout calculé."""
        self._build()
        shown = {self.real(i) for i in [*self.top, *self.ports]} if self.ports else set(self.nodes)
        order = [i for i, v in self._built.items() if i in shown and not isinstance(v, ValueError)]

        def each(k, law):
            i = order[k]
            block, rv = BLOCKS[self.nodes[i]["type"]], self._built[i]
            if i not in self.top or block.report or rv.op in ("versus", "metric", "detect", "given", "threshold", "convert") or not law.exact and block.type in ("compare", "logic"):
                return          # ces blocs montrent plus que leur loi : ils attendent leur résumé
            unit = units.name(self.dims.get(i))
            emit(i, law.summary() | {"iid": False, "formula": [], "expectation": "", "early": True} | ({"unit": unit} if unit else {}))
        return each

    def summaries(self, emit=None, plain=False, **options):
        """Tout ce que l'interface affiche, par bloc. `emit(id, résumé)` : un aperçu de chacun au fur et à mesure.
        `plain` : sans les formules écrites avec les variables, donc sans SymPy."""
        out, literal, ink = {}, None, None
        written = self.variables and not plain
        if written:
            from .expected import Expected
            from .literal import Letters, LiteralSolver, describe_literal      # charge sympy
        self.laws = self.evaluate(**options, **({"each": self._early(emit)} if emit else {}))
        nature, tails = Nature(self.solver), Tails(self.solver)
        if written:
            literal = LiteralSolver(self.solver)
            expected = Expected(literal)
            ink = Letters(literal, expected)
        scoped = {self.real(i) for i in self.scoped}
        for i in [i for i in self.laws if i in self.nodes]:
            law = self.laws[i]
            if isinstance(law, ValueError):
                out[i] = {"error": str(law)}
            else:
                out[i] = law.summary()
                if (unit := units.name(self.dims.get(i))):
                    out[i]["unit"] = unit
                out[i]["iid"] = self.solver.iid(self._built[i])
                out[i]["nature"] = nature(self._built[i], law)
                if i in scoped and isinstance(law, VectorLaw):
                    out[i]["elements"] = law.elements(same=out[i]["iid"])
                flipped = self.nodes[i]["type"] == "compare" and str(self.nodes[i].get("params", {}).get("op", ">")).startswith("<")
                own = lambda lines, node=self._built[i], flipped=flipped: named(node, lines, flipped)
                out[i]["formula"] = own(describe(self._built[i], self.solver)) if law.exact else []
                if written and getattr(law, "rule", None) and out[i]["formula"] == rules.lines(law):
                    out[i]["formula"] = rules.lines(law, set(self.variables))
                out[i]["expectation"] = own([expectation(self._built[i], self.solver)])[0] if law.exact else ""
                if law.exact and (steps := method(self._built[i], self.solver, ink)):
                    out[i]["method"] = [{**s, "lines": own(s["lines"])} for s in steps]
                if law.exact and self.nodes[i]["type"] == "compare" and self.nodes[i].get("params", {}).get("op") in ("in", "out"):
                    out[i]["formula"] = [between(self.nodes[i]["params"]["op"], law.mean)]
                    out[i]["expectation"] = ""
                if not law.exact and self._built[i].op == "threshold" and isinstance(source := self.laws.get(self.wires[i][0][0]), Samples):
                    p = self._built[i].params
                    out[i]["stderr"] = source._quantile_error(p["p"] if p["side"] == "below" else 1 - p["p"])
                elif not law.exact and "stderr" in out[i] or isinstance(law, Continuous):
                    no_mean, no_std = tails.missing(self._built[i])
                    if no_std:
                        out[i] |= {"std": None, "no_std": True} | ({} if law.exact else {"std_error": None})
                    if no_mean:
                        out[i] |= {"mean": None, "no_mean": True} | ({"expectation": ""} if law.exact else {"stderr": None})
                form = self.solver.learnable(self._built[i])
                if form:
                    out[i]["learn"] = {"key": form[0], "values": form[1]}
                if law.exact and self.solver.numeric(self._built[i]):
                    out[i]["numeric"] = True
                if literal and law.exact and self._built[i] not in self.solver.meshed:
                    out[i]["literal"] = describe_literal(self._built[i], literal, flipped)
                    if out[i]["literal"] and self.nodes[i]["type"] == "compare" and self.nodes[i].get("params", {}).get("op") in ("in", "out"):
                        lines = out[i]["literal"]["lines"]
                        ask = out[i]["formula"][0].split(" = ")[0]
                        lines[:] = [t.replace("P(Y=1)", ask) for t in lines if t.startswith("P(Y=1)")] or [out[i]["formula"][0], *lines[1:]]
                if literal and (line := expected.line(self._built[i], law)):
                    out[i]["expected"] = line
                if literal and out[i]["nature"] != "point" and (lines := expected.spread(self._built[i], law, out[i])):
                    out[i]["spread"] = lines
                out[i]["glossary"] = self._glossary(i, out[i], literal, flipped) if law.exact else []
                if self._built[i].op == "convert" and not self._built[i].dim:
                    out[i]["adc"] = adc.report(self.laws[self.wires[i][0][0]], **self._built[i].params)
                if self.nodes[i]["type"] == "given":
                    c, (x, cond) = self.laws[self.wires[i][1][0]], self._built[i].inputs
                    if out[i]["nature"] != "point" and not engine._reaches(x, ())[0] & engine._reaches(cond, ())[0]:
                        out[i]["unrelated"] = True          # la condition ne dit rien sur X
                    out[i]["given"] = given_probability(self._built[i], self.solver) if c.exact else float(np.mean(c.samples != 0))
                if self.nodes[i]["type"] == "detect":
                    out[i]["detection"] = self._detection(i, law)
                if self._built[i].op == "versus" and self.nodes[i]["type"] in (*versus.KINDS, "joint"):
                    out[i]["versus"] = self._built[i].detail[1]
                if BLOCKS[self.nodes[i]["type"]].report:
                    out[i]["report"] = self._report(i, law)
                    if self.nodes[i]["type"] == "dataset":
                        out[i]["raw"] = True          # des données : ni « Analytique » ni « Monte Carlo »
                if len(wired := [s for ss in self.wires[i].values() for s in ss]) > 1:
                    out[i]["shared"] = self._shared(wired)
                if self._built[i].op == "metric":
                    out[i]["metric"] = float(self._built[i].detail[1]["value"])
                if self.nodes[i]["type"] == "compare" and (cut := self._cut(i)) is not None:
                    out[i]["cut"] = cut
                if not law.exact and self._built[i].dim:
                    out[i]["marginal"] = describe_component(self._built[i], self.solver)
                    if out[i]["marginal"]:
                        out[i]["expectation"] = expectation(self._built[i][0], self.solver)
        for p, i in self.ports.items():
            out[p] = {"error": str(self.laws[p])} if isinstance(self.laws[p], ValueError) else out[i]
        return {i: r for i, r in out.items() if i in self.top or i in self.ports} | {i: self._profile(*p, nature, options) for i, p in self.profiled.items()}

    def _glossary(self, i, seen, literal, flipped):
        """Le sens des fonctions citées dans les formules du bloc."""
        from .glossary import glossary
        written, spread = seen.get("literal") or {}, seen.get("spread") or {}
        lines = [*seen["formula"], seen["expectation"], *written.get("lines", []), written.get("expectation", "")]
        lines += [t for s in seen.get("method", []) for t in s["lines"]]
        for part in [seen.get("expected"), *(spread.get(k) for k in ("std", "var", "median")), *(spread.get("quantiles") or [])]:
            if part and part.get("tex"):
                lines += [part["tex"], *(part.get("notes") or ([part["note"]] if part.get("note") else []))]
        return glossary(self._built[i], self.solver, [t for t in lines if t], literal, self.variables, flipped)

    def _report(self, i, law):
        """Explications d'un bloc : tableaux, courbes et phrases, prêts à afficher."""
        rv, how = self._built[i], BLOCKS[self.nodes[i]["type"]].report
        laws = [self.laws[s] for port in sorted(self.wires[i]) for s in self.wires[i][port]]
        try:
            if rv.op == "metric":
                parts = rv.detail[1]["report"]
            elif any(isinstance(l, ValueError) for l in laws):
                parts = []
            elif how == "own":
                parts = rv.params["spec"].report(laws, law) if rv.op == "made" else []
            else:
                raw = self.nodes[i].get("params", {})
                params = {p.name: p.read(raw.get(p.name, p.default), self.variables) for p in BLOCKS[self.nodes[i]["type"]].params}
                if how is reports.system:
                    raw = [self.nodes[s]["name"] for port in sorted(self.wires[i]) for s in self.wires[i][port]]
                    params["names"] = raw if len(set(raw)) == len(raw) else ()
                parts = how(laws, law, **{k: int(v) if isinstance(v, int) else float(v) if isinstance(v, float) else v for k, v in params.items()})
        except (ValueError, ArithmeticError, IndexError) as e:
            parts = [{"text": str(e)}]
        return reports.tidy(parts)

    def _profile(self, source, params, nature, options):
        """Les courbes et nombres clés de la loi branchée sur un bloc « Scope d'une loi »."""
        from .profile import PARTS, profile
        law, rv = self.laws.get(source), self._built.get(self.real(source))
        if law is None or isinstance(law, ValueError) or isinstance(rv, ValueError):
            return {"error": LATE}
        try:
            if rv.dim:
                i = int(params.get("element", 1))
                if not 1 <= i <= rv.dim:
                    raise ValueError(f"Élément : un numéro de 1 à {rv.dim}.")
                rv = rv[i - 1]
            if rv.is_complex:
                part = params.get("part", "abs")
                rv = rv.apply(part if part in PARTS else "abs")
            if rv is not self._built.get(self.real(source)):
                law, = engine.evaluate([rv], solver=self.solver, **options)
                if isinstance(law, ValueError):
                    raise law
            return {"exact": law.exact, "profile": profile(law, nature(rv, law))}
        except (ValueError, TypeError) as e:
            return {"error": str(e)}

    def _shared(self, wired):
        """Blocs dont le tirage arrive par plusieurs fils à la fois : ces entrées ne sont pas indépendantes."""
        seen, twice = set(), set()
        for s in wired:
            mine = engine._reaches(self._built[s], ())[0] if isinstance(self._built.get(s), engine.RV) else set()
            twice |= seen & mine
            seen |= mine
        return [n["name"] for i, n in self.nodes.items() if isinstance(self._built.get(i), engine.RV) and self._built[i] in twice][:4] if twice else []

    def _cut(self, node_id):
        """La valeur fixe à laquelle un bloc « Comparer A et B » compare A, ou None : le Scope y trace un seuil."""
        node, wired = self.nodes[node_id], self.wires[node_id].get(1)
        params = {p.name: p.read(node.get("params", {}).get(p.name, p.default), self.variables) for p in BLOCKS["compare"].params}
        if params["op"] in ("==", "in", "out"):
            return None
        if not wired:
            return float(params["value"])
        law = self.laws.get(wired[0])
        if law is None or isinstance(law, ValueError):
            return None
        s = law.summary()
        return float(s["mean"]) if s.get("std") == 0 and isinstance(s["mean"], float) else None

    def _detection(self, node_id, law):
        """Seuil, probabilités et courbe COR (Pd en fonction de Pfa)."""
        h0, h1 = (self.laws[self.wires[node_id][p][0]] for p in (0, 1))
        pfa = self._built[node_id].params["pfa"]
        low = min(1e-6, pfa / 10) if h0.exact else max(20 / len(h0.samples), 1e-9)
        x = np.unique(np.append(np.geomspace(low, 1 - 1e-9, 80), pfa))
        roc = 1 - h1.cdf(h0.quantile(1 - x))
        s = float(h0.quantile(np.array(1 - pfa)))
        return {"threshold": s, "pfa": float(h0.sf(s)), "target": pfa, "pd": law.mean,
                "h0_exact": h0.exact, "h1_exact": h1.exact,
                "roc": {"x": x.tolist(), "y": np.clip(roc, 0, 1).tolist()}}

    def sample_csv(self, ids, n, seed=None):
        """CSV de n tirages conjoints ; un bloc complexe donne deux colonnes."""
        rvs = [self.variable(i) for i in ids]
        if n * sum((r.dim or 1) * (1 + r.is_complex) for r in rvs) > 5_000_000:
            raise ValueError("Fichier trop gros : réduis le nombre de points.")
        head, cols = [], []
        for i, r, x in zip(ids, rvs, engine.sample(n, *rvs, seed=seed)):
            name = self.nodes[self.real(i)]["name"]
            for j in range(r.dim or 1):
                label, c = (f"{name}[{j + 1}]", x[:, j]) if r.dim else (name, x)
                head += [f"{label} (re)", f"{label} (im)"] if r.is_complex else [label]
                cols += [c.real, c.imag] if r.is_complex else [c]
        out = io.StringIO()
        w = csv.writer(out, lineterminator="\n")
        w.writerow(head)
        w.writerows(zip(*(c.tolist() for c in cols)))
        return out.getvalue()

    def to_python(self, file="projet.json"):
        """Script équivalent. Les grandes matrices y sont relues depuis `file`."""
        self._build()
        names, taken, lines = {}, set(self.variables) | set(API) | OTHER_NAMES, []
        for i in self.order():
            names[i] = _identifier(self.nodes[i]["name"], taken)
            taken.add(names[i])
            if isinstance(self._built[i], ValueError):
                lines.append(f"# {names[i]} : {' '.join(str(self._built[i]).split())}")     # une seule ligne, sinon la suite serait du code
            else:
                lines.append(f"{names[i]} = {self.expression(i, names, file)}")
        body = "\n".join(lines)
        lines = [f"{n} = variable({n!r}, {v!r})" for n, v in self.variables.items()] + lines
        used = ["Graph"] * ("Graph.load(" in body) + ["variable"] * bool(self.variables) + [n for n in API if re.search(rf"\b{n}\(", body)]
        head = ["from scipy import stats"] if "stats." in body else []
        head += [f"from distgraph import {', '.join(used)}"] if used else []
        used_ids = {s for w in self.wires.values() for ss in w.values() for s in ss}
        tail = [f"print({names[i]!r}, {names[i]}.mean(), {names[i]}.std())" for i in names
                if i not in used_ids and not isinstance(self._built[i], ValueError)]
        return "\n".join(head + [""] * bool(head) + lines + [""] + tail) + "\n"


def _identifier(name, taken):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\W+", "_", s).strip("_") or "x"
    if s[0].isdigit() or keyword.iskeyword(s):
        s = "x_" + s
    base, n = s, 2
    while s in taken:
        s, n = f"{base}_{n}", n + 1
    return s
