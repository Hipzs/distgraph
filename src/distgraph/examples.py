"""Les projets d'exemple du menu « Exemples », du plus simple au plus avancé.

`look` est ce qu'il faut regarder une fois l'exemple ouvert.
"""
from __future__ import annotations


def _graph(nodes, wires, **variables):
    """nodes : (id, type, nom, x, y, réglages) ; wires : « a>b » ou « a>b:1 » pour la deuxième entrée."""
    edges, slots = [], {}
    shown = {n[0] for n in nodes if n[1] in ("scope", "curve")}
    for w in wires.split():
        a, b = w.split(">")
        b, _, port = b.partition(":")
        edges.append({"from": a, "to": b, "port": int(port or 0)})
        if b in shown:
            edges[-1]["slot"] = slots[b] = slots.get(b, -1) + 1
    return {"variables": [{"name": k, "value": v} for k, v in variables.items()],
            "nodes": [{"id": i, "type": t, "name": n, "x": x, "y": y, "params": p} for i, t, n, x, y, p in nodes], "edges": edges}


START, COMPARE, RADAR = "Pour débuter", "Comprendre et comparer", "Signal et radar"

EXAMPLES = [
    {"id": "deux-des", "title": "Lancer deux dés", "group": START, "select": "p",
     "text": "Pourquoi 7 sort plus souvent que 2 ou 12.",
     "look": "La somme de deux dés plats donne un triangle : il y a six façons de faire 7, une seule de faire 12. Change le nombre de faces pour voir la suite.",
     "graph": _graph([("a", "die", "Dé rouge", 0, 0, {}), ("b", "die", "Dé bleu", 0, 360, {}), ("s", "add", "Somme", 300, 120, {}),
                      ("c", "compare", "Au moins 10", 600, 0, {"op": ">=", "value": 10}), ("p", "profile", "La somme en détail", 900, 0, {"view": "pdf"})], "a>s b>s s>c s>p")},
    {"id": "meilleurs-des", "title": "Lancer 4 dés, garder les 3 meilleurs", "group": START, "select": "s",
     "text": "Un classique du jeu de rôle, comparé à 3 dés simples.",
     "look": "Garder les 3 meilleurs décale tout vers le haut : la moyenne passe de 10,5 à 12,2.",
     "graph": _graph([("a", "die", "Dé", 0, 100, {}), ("t", "repeat", "4 dés, garder 3", 300, 0, {"n": 4, "agg": "sum_top", "k": 3}), ("u", "repeat", "3 dés simples", 300, 400, {"n": 3, "agg": "sum"}),
                      ("s", "scope", "Les deux façons", 620, 100, {"view": "y"})], "a>t a>u t>s u>s")},
    {"id": "discret-continu", "title": "Discret ou continu ?", "group": START, "select": "s",
     "text": "Un dé, une gaussienne, et leur somme.",
     "look": "Le dé est en bâtons et son port est carré ; la gaussienne est une courbe et son port est rond. Leur somme devient continue : le bruit lisse les bâtons. Baisse l'écart-type du bruit pour voir réapparaître les six valeurs.",
     "graph": _graph([("d", "die", "Dé", 0, 0, {}), ("b", "normal", "Bruit", 0, 380, {"sigma": "bruit"}), ("a", "add", "Dé + bruit", 300, 150, {}), ("s", "scope", "Avant et après", 620, 60, {"view": "y"}), ("k", "sliders", "Réglage", 300, 480, {"vars": ["bruit"]})],
                     "d>a b>a d>s a>s", bruit=0.4)},
    {"id": "vers-la-cloche", "title": "D'où vient la courbe en cloche", "group": START, "select": "s",
     "text": "La moyenne de tirages plats devient une gaussienne.",
     "look": "Un seul tirage est plat, la moyenne de 2 est un triangle, et celle de n ressemble déjà à une cloche, de plus en plus étroite. Bouge n avec le curseur.",
     "graph": _graph([("u", "uniform", "Tirage plat", 0, 120, {}), ("m2", "repeat", "Moyenne de 2", 300, 0, {"n": 2, "agg": "mean"}), ("mn", "repeat", "Moyenne de n", 300, 400, {"n": "n", "agg": "mean"}),
                      ("s", "scope", "Vers la cloche", 620, 60, {"view": "y"}), ("k", "sliders", "Combien de tirages", 0, 520, {"vars": ["n"]})], "u>m2 u>mn u>s m2>s mn>s", n=6)},
    {"id": "test-medical", "title": "Test médical : que vaut un résultat positif ?", "group": START, "select": "g",
     "text": "Le piège des maladies rares.",
     "look": "Le test se trompe peu (95 % de malades détectés, 5 % de fausses alertes), et pourtant un positif n'est malade que dans environ 16 % des cas : les bien-portants sont bien plus nombreux. Augmente « frequence » pour voir le résultat changer.",
     "graph": _graph([("m", "bernoulli", "Malade", 0, 0, {"p": "frequence"}), ("v", "bernoulli", "Test si malade", 0, 330, {"p": 0.95}), ("f", "bernoulli", "Test si sain", 0, 660, {"p": 0.05}),
                      ("t", "where", "Test positif", 320, 250, {}), ("g", "given", "Malade, sachant positif", 640, 120, {}), ("k", "sliders", "Fréquence de la maladie", 640, 520, {"vars": ["frequence"]})],
                     "m>t:0 v>t:1 f>t:2 m>g:0 t>g:1", frequence=0.01)},

    {"id": "liees-sans-correlation", "title": "Corrélation nulle, et pourtant liées", "group": COMPARE, "select": "j",
     "text": "Ce que la corrélation ne voit pas.",
     "look": "Y est le carré de X : connaître X donne exactement Y. Mais la corrélation est nulle, car elle ne mesure que les droites. « Y expliqué par X » voit le lien.",
     "graph": _graph([("x", "normal", "X", 0, 0, {}), ("y", "apply", "Y = X²", 300, 150, {"f": "square"}), ("j", "joint", "X et Y ensemble", 600, 0, {"measure": "explained"})], "x>y x>j:0 y>j:1")},
    {"id": "valeurs-extremes", "title": "Valeurs extrêmes : gaussienne ou Student", "group": COMPARE, "select": "qs",
     "text": "Deux courbes presque pareilles, sauf très loin du centre.",
     "look": "Au centre, les deux se ressemblent. Sur l'échelle logarithmique, la gaussienne plonge et la Student reste haute : les valeurs extrêmes y sont bien plus fréquentes.",
     "graph": _graph([("n", "normal", "Gaussienne", 0, 0, {}), ("t", "student", "Student", 0, 400, {"df": 3}), ("s", "scope", "Presque pareilles", 300, 100, {"view": "y"}),
                      ("qn", "profile", "Queue de la gaussienne", 720, 0, {"view": "tail"}), ("qs", "profile", "Queue de la Student", 720, 470, {"view": "tail"})], "n>s t>s n>qn t>qs")},
    {"id": "combien-de-mesures", "title": "Combien de mesures faut-il ?", "group": COMPARE, "select": "c",
     "text": "Pour être sûr de voir une petite différence.",
     "look": "Avec peu de mesures, on rate souvent la différence. La courbe monte avec n : lis où elle passe 90 %. Plus l'écart est petit, plus il faut de mesures.",
     "graph": _graph([("a", "normal", "Avant", 0, 0, {}), ("b", "normal", "Après", 0, 400, {"mu": "ecart"}), ("p", "power", "Chance de voir la différence", 300, 100, {"n": "n"}),
                      ("c", "curve", "Selon le nombre de mesures", 620, 60, {"x": "n", "from": 5, "to": 200, "by": "ecart", "values": "0,3 ; 0,5 ; 1", "goal": 0.9})], "a>p:0 b>p:1 p>c", n=30, ecart=0.5)},
    {"id": "service-le-plus-lent", "title": "Attendre le plus lent", "group": COMPARE, "select": "s",
     "text": "Une page qui attend cinq serveurs à la fois.",
     "look": "Chaque serveur répond en 1 seconde en moyenne, mais la page attend le plus lent : environ 2,3 secondes. Le seuil montre le délai dépassé par 5 % des pages.",
     "graph": _graph([("a", "exponential", "Un serveur", 0, 100, {}), ("m", "repeat", "Le plus lent de 5", 300, 0, {"n": 5, "agg": "max"}), ("q", "threshold", "Dépassé par 5 %", 300, 420, {"p": 0.05}),
                      ("s", "scope", "Un serveur ou cinq", 620, 60, {"view": "y"})], "a>m m>q a>s m>s q>s")},

    {"id": "detection-snr", "title": "Détecter un signal dans le bruit", "group": RADAR, "select": "n6",
     "text": "La probabilité de détection selon le SNR.",
     "look": "Chaque courbe tient une fausse alarme différente : plus elle est rare, plus il faut de SNR. Dans le panneau de détail, touche la courbe à la hauteur voulue pour lire le SNR.",
     "graph": None},
    {"id": "psk-bruitee", "title": "Une constellation PSK dans le bruit", "group": RADAR, "select": "s",
     "text": "Quatre phases possibles, brouillées par le bruit.",
     "look": "Les quatre points deviennent des nuages. Monte le bruit : quand les nuages se touchent, le récepteur se trompe de symbole.",
     "graph": _graph([("p", "modulus", "Symboles", 0, 0, {"phase": "psk", "m": 4}), ("b", "complex_normal", "Bruit", 0, 450, {"var": "bruit"}), ("r", "add", "Signal reçu", 300, 150, {}), ("s", "scope", "Plan complexe", 620, 40, {"view": "y"}),
                      ("k", "sliders", "Puissance du bruit", 300, 480, {"vars": ["bruit"]})], "p>r b>r r>s p>s", bruit=0.08)},
    {"id": "convertisseur", "title": "Numériser un signal", "group": RADAR, "select": "c",
     "text": "Combien de bits, et quelle pleine échelle ?",
     "look": "Trop petite, la pleine échelle A coupe les grandes valeurs ; trop grande, elle gaspille les niveaux. Le graphique du panneau montre le meilleur réglage. Bouge A et le nombre de bits.",
     "graph": _graph([("x", "normal", "Signal", 0, 0, {}), ("c", "convert", "Convertisseur", 300, 0, {"full": "A", "bits": "bits"}), ("s", "scope", "Avant et après", 620, 0, {"view": "y"}), ("k", "sliders", "Réglages", 0, 400, {"vars": ["A", "bits"]})], "x>c x>s c>s", A=2.3, bits=3)},
    {"id": "signal-ou-bruit", "title": "Signal ou bruit : peut-on les distinguer ?", "group": RADAR, "select": "r",
     "text": "Dans le plan complexe, où décider « signal ».",
     "look": "Le fond montre la meilleure décision en chaque point : bleu pour le bruit, orange pour le signal. Monte l'amplitude A : les deux nuages se séparent et l'aire approche 1.",
     "graph": _graph([("b", "complex_normal", "Bruit", 0, 0, {}), ("s", "complex_normal", "Signal", 0, 430, {"re": "A"}), ("r", "roc", "Séparabilité", 320, 0, {}), ("l", "likelihood", "D'où vient z = 1 ?", 640, 0, {"x": 1}),
                      ("k", "sliders", "Amplitude", 320, 480, {"vars": ["A"]})], "b>r:0 s>r:1 b>l:0 s>l:1", A=1.5)},
    {"id": "fouillis", "title": "Une cible dans du fouillis de mer", "group": RADAR, "select": "s",
     "text": "Pourquoi un fouillis impulsif demande un seuil plus haut.",
     "look": "Les deux bruits ont la même puissance, mais le fouillis (loi K) a des pics. Pour la même fausse alarme, son seuil est plus haut, et la cible est moins souvent vue. Simplification : la cible a la même loi dans les deux cas.",
     "graph": _graph([("r", "rayleigh", "Bruit simple", 0, 0, {}), ("f", "k_law", "Fouillis", 0, 330, {"shape": 1}), ("c", "rice", "Cible", 0, 700, {"amplitude": 3}),
                      ("d1", "detect", "Dans le bruit simple", 320, 0, {"pfa": 0.001}), ("d2", "detect", "Dans le fouillis", 320, 450, {"pfa": 0.001}), ("s", "scope", "Lois et seuils", 640, 100, {"view": "y"})],
                     "r>d1:0 c>d1:1 f>d2:0 c>d2:1 r>s f>s c>s d1>s d2>s")},
]
