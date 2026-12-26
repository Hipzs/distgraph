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
