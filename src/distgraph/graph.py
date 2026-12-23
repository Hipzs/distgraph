"""Projet enregistré par l'interface : chargement, calcul, export Python."""
from __future__ import annotations

import csv
import io
import json
import keyword
import re
import unicodedata
from pathlib import Path

from scipy import stats

from . import engine
from .blocks import BLOCKS

API = {n: getattr(engine, n) for n in (
    "complex_normal", "constant", "discrete", "exponential", "from_scipy", "gamma", "kth_largest", "kth_smallest", "maximum", "minimum",
    "mixture", "normal", "product", "total", "where")}


class Graph:
    """Un projet. `Graph.load("projet.json")["dégâts"]` rend la variable du bloc nommé."""

    def __init__(self, data):
        self.data = data
        self.nodes = {}
        for n in data.get("nodes", []):
            if n.get("type") not in BLOCKS:
                raise ValueError(f"Bloc inconnu : {n.get('type')!r}")
            if n["id"] in self.nodes:
                raise ValueError(f"Identifiant en double : {n['id']!r}")
            self.nodes[n["id"]] = n
        self.wires = {i: {} for i in self.nodes}
        for e in data.get("edges", []):
            if e["from"] not in self.nodes or e["to"] not in self.nodes:
                raise ValueError("Un fil est relié à un bloc absent.")
            self.wires[e["to"]].setdefault(int(e.get("port", 0)), []).append(e["from"])
        self._built = {}

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text("utf-8")))

    def names(self):
        return [n["name"] for n in self.nodes.values()]

    def __getitem__(self, name):
        ids = [i for i, n in self.nodes.items() if n["name"] == name]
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

    def expression(self, node_id, names):
        node, block = self.nodes[node_id], BLOCKS[self.nodes[node_id]["type"]]
        raw = node.get("params", {})
        params = {p.name: p.read(raw.get(p.name, p.default)) for p in block.params}
        if block.type == "uniform" and params["a"] >= params["b"]:
            raise ValueError("Le minimum doit être inférieur au maximum.")
        inputs = []
        for port, label in enumerate(block.inputs):
            srcs = self.wires[node_id].get(port, [])
            if not srcs:
                raise ValueError("Branche au moins une entrée." if block.variadic
                                 else f"Branche l'entrée « {label} ».")
            inputs += srcs if block.variadic else srcs[:1]
        return block.code([names[i] for i in inputs], params)

    def variable(self, node_id):
        """La variable aléatoire d'un bloc ; ValueError si elle n'est pas calculable."""
        self._build()
        out = self._built[node_id]
        if isinstance(out, ValueError):
            raise out
        return out

    def _build(self):
        if self._built:
            return
        for i in self.nodes:
            self._built[i] = ValueError("Ce bloc est pris dans une boucle.")
        for pos, i in enumerate(self.order()):
            srcs = {s for ss in self.wires[i].values() for s in ss}
            if any(isinstance(self._built[s], ValueError) for s in srcs):
                self._built[i] = ValueError("Une entrée est en erreur.")
                continue
            names = {s: f"v{n}" for n, s in enumerate(srcs)}
            try:
                # Sûr : l'expression ne contient que des noms générés ici et des
                # paramètres convertis en nombres ou choisis dans une liste.
                scope = {"__builtins__": {"range": range, "complex": complex}, "stats": stats, **API,
                         **{names[s]: self._built[s] for s in srcs}}
                self._built[i] = eval(self.expression(i, names), scope)
            except ValueError as e:
                self._built[i] = e

    def evaluate(self, **options):
        """{id: Law ou ValueError} pour tous les blocs."""
        self._build()
        ok = {i: v for i, v in self._built.items() if not isinstance(v, ValueError)}
        laws = dict(zip(ok, engine.evaluate(ok.values(), **options)))
        return {i: laws.get(i, self._built[i]) for i in self.nodes}

    def sample_csv(self, ids, n, seed=None):
        """CSV de n tirages conjoints ; un bloc complexe donne deux colonnes."""
        rvs = [self.variable(i) for i in ids]
        if n * sum(1 + r.is_complex for r in rvs) > 5_000_000:
            raise ValueError("Fichier trop gros : réduis le nombre de points.")
        head, cols = [], []
        for i, r, x in zip(ids, rvs, engine.sample(n, *rvs, seed=seed)):
            name = self.nodes[i]["name"]
            head += [f"{name} (re)", f"{name} (im)"] if r.is_complex else [name]
            cols += [x.real, x.imag] if r.is_complex else [x]
        out = io.StringIO()
        w = csv.writer(out, lineterminator="\n")
        w.writerow(head)
        w.writerows(zip(*(c.tolist() for c in cols)))
        return out.getvalue()

    def to_python(self):
        """Script équivalent, qui ne dépend que de la bibliothèque."""
        self._build()
        names, taken, lines = {}, set(API) | {"stats", "range", "print"}, []
        for i in self.order():
            names[i] = _identifier(self.nodes[i]["name"], taken)
            taken.add(names[i])
            if isinstance(self._built[i], ValueError):
                lines.append(f"# {names[i]} : {self._built[i]}")
            else:
                lines.append(f"{names[i]} = {self.expression(i, names)}")
        body = "\n".join(lines)
        used = [n for n in API if re.search(rf"\b{n}\(", body)]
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
