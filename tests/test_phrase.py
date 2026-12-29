"""Le résultat dit en une phrase (static/phrase.js)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from distgraph.graph import Graph

SCRIPT = Path(__file__).parent.parent / "src" / "distgraph" / "static" / "phrase.js"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node absent")


def node(code, data=None):
    code = (f"import {{ phrase, times }} from {json.dumps(SCRIPT.as_uri())}; const D = {json.dumps(data)};"
            f"const say = x => x.toLocaleString('fr-FR', {{ maximumSignificantDigits: 4 }}); console.log(JSON.stringify({code}))")
    r = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, timeout=30, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout).replace("\u202f", " ").replace("\xa0", " ")


def said(kind, event=False, **params):
    r = Graph({"nodes": [{"id": "x", "type": kind, "name": "x", "params": params}], "edges": []}).summaries()["x"]
    return node(f"phrase(D, {json.dumps(event)}, say)", {k: r[k] for k in ("exact", "mean", "nature", "plot", "quantiles", "vector", "n") if k in r})


@pytest.mark.parametrize("p, text", [
    (0, "jamais"), (1, "toujours"), (.5, "environ 1 fois sur 2"), (.667, "environ 2 fois sur 3"), (.31, "environ 3 fois sur 10"),
    (.8, "environ 4 fois sur 5"), (.05, "environ 1 fois sur 20"), (.0013, "environ 1 fois sur 770"), (1e-9, "moins de 1 fois sur 10 millions"),
    (.99, "presque toujours, sauf environ 1 fois sur 100"), (1 - 1e-12, "presque toujours")])
def test_times(p, text):
    assert node(f"times({p})") == text


def test_whole_values():
    assert said("die") == "2 fois sur 3, tu obtiens entre 2 et 5."
    assert said("bernoulli", True, p=.5) == "Cela arrive 1 fois sur 2."


def test_curve_holds_two_thirds():
    assert said("normal", mu=10, sigma=2) == "Environ 2 fois sur 3, tu obtiens entre 8,1 et 11,9."


def test_nothing_to_say():
    assert said("constant") == "" and said("normal", dim=3) == ""


def test_event_never_seen():
    r = {"exact": False, "mean": 0, "n": 50000, "nature": "point"}
    assert node("phrase({ ...D, nature: 'discrete' }, true, say)", r) == "Cela n'est jamais arrivé en 50 000 tirages."
