"""Petit serveur local : sert l'interface et calcule les graphes."""
from __future__ import annotations

import argparse
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path

from .blocks import catalog
from .graph import Graph
from .laws import ComplexLaw

STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}
MAX_BODY = 5_000_000

EXAMPLE = {
    "nodes": [
        {"id": "n1", "type": "die", "name": "Dé", "x": 40, "y": 60, "params": {"sides": 6}},
        {"id": "n2", "type": "repeat", "name": "4 dés, garder 3", "x": 330, "y": 40,
         "params": {"n": 4, "agg": "sum_top", "k": 3}},
        {"id": "n3", "type": "normal", "name": "Adversaire", "x": 40, "y": 400,
         "params": {"mu": 11, "sigma": 2.5}},
        {"id": "n4", "type": "compare", "name": "Victoire", "x": 620, "y": 250, "params": {"op": ">"}},
    ],
    "edges": [{"from": "n1", "to": "n2", "port": 0}, {"from": "n2", "to": "n4", "port": 0},
              {"from": "n3", "to": "n4", "port": 1}],
}


def evaluate(body):
    graph = Graph(body["graph"])
    laws = graph.evaluate()
    out = {i: {"error": str(l)} if isinstance(l, ValueError) else l.summary() for i, l in laws.items()}
    q = body.get("query")
    if q and q["node"] in laws and not isinstance(laws[q["node"]], (ValueError, ComplexLaw)):
        law, x = laws[q["node"]], float(q["x"])
        out[q["node"]]["query"] = {"x": x, "le": float(law.cdf(x)), "ge": law.sf_ge(x)}
    return {"results": out, "python": graph.to_python()}


class Handler(BaseHTTPRequestHandler):
    path_file: Path
    hosts: set
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def _send(self, status, body, mime="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _allowed(self):
        # Empêche une page web ouverte ailleurs de lire ou modifier le projet.
        if self.headers.get("Host") in self.hosts:
            return True
        self._send(403, {"error": "Hôte refusé."})
        return False

    def do_GET(self):
        if not self._allowed():
            return
        if self.path in STATIC:
            name, mime = STATIC[self.path]
            self._send(200, (files("distgraph") / "static" / name).read_bytes(), mime)
        elif self.path == "/api/project":
            graph = json.loads(self.path_file.read_text("utf-8")) if self.path_file.exists() else EXAMPLE
            self._send(200, {"file": self.path_file.name, "graph": graph, "blocks": catalog()})
        else:
            self._send(404, {"error": "Introuvable."})

    def do_POST(self):
        if not self._allowed():
            return
        # Un type JSON impose une vérification préalable du navigateur (CORS).
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self._send(415, {"error": "JSON attendu."})
        size = int(self.headers.get("Content-Length") or 0)
        if size > MAX_BODY:
            return self._send(413, {"error": "Projet trop volumineux."})
        try:
            body = json.loads(self.rfile.read(size))
            if self.path == "/api/evaluate":
                self._send(200, evaluate(body))
            elif self.path == "/api/sample":
                csv = Graph(body["graph"]).sample_csv(body["nodes"], int(body["n"]), body.get("seed"))
                self._send(200, csv.encode(), "text/csv")
            elif self.path == "/api/save":
                Graph(body["graph"])
                self._save(body["graph"])
                self._send(200, {"ok": True})
            else:
                self._send(404, {"error": "Introuvable."})
        except (ValueError, KeyError, TypeError) as e:
            self._send(400, {"error": str(e) or "Requête invalide."})
        except OSError as e:
            self._send(500, {"error": f"Enregistrement impossible : {e.strerror}"})

    def _save(self, graph):
        with self.lock:
            tmp = self.path_file.with_name(self.path_file.name + ".tmp")
            tmp.write_text(json.dumps(graph, ensure_ascii=False, indent=2), "utf-8")
            os.replace(tmp, self.path_file)


def make_server(path, port=8765):
    handler = type("ProjectHandler", (Handler,), {"path_file": Path(path)})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    handler.hosts = {f"{h}:{server.server_port}" for h in ("127.0.0.1", "localhost")}
    return server


def main():
    ap = argparse.ArgumentParser(prog="distgraph", description="Éditeur de distributions en blocs.")
    ap.add_argument("projet", nargs="?", default="projet.json", help="fichier du projet (créé si absent)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="ne pas ouvrir le navigateur")
    args = ap.parse_args()
    path = Path(args.projet)
    if path.exists():
        try:
            Graph.load(path)
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            ap.error(f"{path} n'est pas un projet valide : {e}")
    elif not path.absolute().parent.is_dir():
        ap.error(f"le dossier {path.parent} n'existe pas")
    try:
        server = make_server(path, args.port)
    except OSError as e:
        ap.error(f"port {args.port} indisponible ({e.strerror}) ; essaie --port 8766")
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"{path} ouvert sur {url}  (Ctrl+C pour arrêter)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
