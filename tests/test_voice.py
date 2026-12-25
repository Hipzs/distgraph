"""Dictée dans la page : fin de phrase, texte remis en forme, et rien qui parte vers un service de dictée."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

STATIC = Path(__file__).parent.parent / "src" / "distgraph" / "static"
needs_node = pytest.mark.skipif(not shutil.which("node"), reason="node absent")


def node(code, data):
    code = f"import * as V from {json.dumps((STATIC / 'voice.js').as_uri())}; import {{ Fbank }} from {json.dumps((STATIC / 'fbank.js').as_uri())};" \
           "const D = JSON.parse(await new Promise(ok => { let s = ''; process.stdin.on('data', c => s += c).on('end', () => ok(s)); }));" \
           f"const out = x => console.log(JSON.stringify(x)); {code}"
    r = subprocess.run(["node", "--input-type=module", "-e", code], input=json.dumps(data), capture_output=True, text=True, timeout=30, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_text_is_tidied():
    cases = {
        "entre zéro et deux virgule cinq": "entre 0 et 2,5",
        "d’écart type zéro virgule zéro cinq": "d'écart type 0,05",
        "une probabilité de trente pour cent": "une probabilité de 30 %",
        "quatre-vingt-dix-sept et vingt et un": "97 et 21",
        "quatre vingts, cent vingt-trois, deux mille cinq cents": "80, 123, 2500",
        "Ajoute un dé et une loi": "Ajoute un dé et une loi",
        "uniforme entre zéro et un": "uniforme entre 0 et 1",
        "soixante et onze puis dix-huit": "71 puis 18",
        "deux et trois": "2 et 3",
        "Une source caussienne": "Une source gaussienne",
        "Mais l’écart type du bruit à cinq": "Mets l'écart type du bruit à 5",
        "Il est grand mais il plaît": "Il est grand mais il plaît",
        "Supprime le bruit et": "Supprime le bruit",
        "centre, dixième, sixte": "centre, dixième, sixte",
        "": "",
    }
    got = node("out(D.map(V.tidy));", list(cases))
    assert dict(zip(cases, got)) == cases


@needs_node
def test_stops_after_the_sentence_only():
    code = """const run = (plan, noise) => { const end = V.ending(); let t = 0;
        for (const [loud, n] of plan) for (let i = 0; i < n; i++, t++) { const s = end(Float32Array.from({ length: 1600 }, (_, k) => (loud ? .1 : noise) * Math.sin(k))); if (s) return [s, t]; }
        return ["", t]; };
        out([run([[0, 20], [1, 20], [0, 8], [1, 10], [0, 40]], .0005), run([[0, 20], [1, 20], [0, 8], [1, 10], [0, 40]], .01), run([[0, 200]], .0005), run([[1, 400]], 0)]);"""
    calm, noisy, silent, endless = node(code, 0)
    assert calm == ["fin", 72] and noisy == ["fin", 72]       # la pause de 0,8 s ne coupe pas la phrase
    assert silent == ["rien", 79] and endless == ["fin", 299]


@needs_node
def test_sound_features_do_not_depend_on_packet_size():
    x = (np.sin(np.arange(4800) * .3) * .3).round(5).tolist()
    a, b = node("""const run = n => { const f = new Fbank(), x = Float32Array.from(D); for (let i = 0; i < x.length; i += n) f.add(x.subarray(i, i + n)); return f.frames.map(v => [...v]); };
        out([run(1600), run(777)]);""", x)
    assert np.allclose(a, b) and np.array(a).shape == (29, 80)
    peak = np.array(a).mean(0).argmax()                       # 764 Hz : la bande attendue
    mel = lambda f: 1127 * np.log(1 + f / 700)
    assert abs(peak - ((mel(764) - mel(20)) / ((mel(7600) - mel(20)) / 81) - 1)) <= 1


def test_nothing_is_sent_to_a_speech_service():
    code = "\n".join(f.read_text("utf-8") for f in STATIC.glob("*.js"))
    assert not re.search(r"SpeechRecognition", code)          # dictée du navigateur : Chrome envoie le son à Google
    assert "v.localService" in code                           # lecture : voix de l'appareil seulement
    voice = "".join((STATIC / f).read_text("utf-8") for f in ("voice.js", "voice.worker.js", "fbank.js"))
    assert re.findall(r"\bfetch\(.*?\)", voice) == ["fetch(MODEL + name)"]
    assert not re.search(r"XMLHttpRequest|sendBeacon|WebSocket|\bbody:|method:", voice)


def test_local_server_has_the_files():
    from distgraph.server import STATIC as served
    assert {"/voice.js", "/voice.worker.js", "/fbank.js"} <= set(served)
