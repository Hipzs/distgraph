"""Les règles vérifiables de LISIBILITE.md : un nouveau bloc au nom obscur fait échouer ce test."""
import re

import pytest

from distgraph.blocks import catalog

BLOCKS = [b for b in catalog() if not b["old"]]
LINK_WORDS = {"et", "ou", "non", "si", "sinon", "alors", "que", "sachant", "pas", "oui"}
VAGUE = {"fonction", "seuil", "mélange", "table", "test", "écart", "différence", "quotient", "système", "zone", "tolérances", "comparer", "valeur", "calcul", "résultat"}
SETTLED = {"dim", "α", "β"}         # lettres et mots consacrés


@pytest.mark.parametrize("b", BLOCKS, ids=lambda b: b["type"])
def test_names_speak_for_themselves(b):
    words = re.findall(r"[\w'’]+", b["label"].lower())
    assert set(words) - LINK_WORDS, "un nom fait seulement de mots de liaison"
    assert not (len(words) == 1 and words[0] in VAGUE), "un mot abstrait seul"
    assert len(b["label"]) <= 34 and len(b["help"]) <= 170 and b["help"].endswith((".", "?", "»."))
    for p in b["params"]:
        assert p["label"] in SETTLED or len(re.sub(r"\W", "", p["label"])) >= 2, f"réglage obscur : {p['label']}"


def test_names_are_unique():
    labels = [b["label"].lower() for b in BLOCKS]
    assert len(labels) == len(set(labels))


def test_every_block_has_an_icon():
    from pathlib import Path
    import re
    text = (Path(__file__).parent.parent / "src/distgraph/static/icons.js").read_text("utf-8")
    drawn = set(re.findall(r"(?:^  |, )(\w+): ", text, re.M))
    assert {b["type"] for b in catalog() if not b["old"]} | {"scope", "profile", "curve", "map"} <= drawn


def test_hidden_file_fields_stay_in_their_button():
    """Un champ caché placé sans repère sort de la barre et élargit la page sur un téléphone."""
    from pathlib import Path
    css = (Path(__file__).parent.parent / "src/distgraph/static/style.css").read_text("utf-8")
    assert ".file input { position: absolute" in css and re.search(r"^\.file \{[^}]*position: relative", css, re.M)
