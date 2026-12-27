"""Mesure l'effort réel à partir des journaux : python tools/essai/bilan.py <dossier>"""
import json
import sys
from collections import defaultdict
from pathlib import Path

EFFORT = {"clic", "double", "glisser", "ecrire", "touche", "choisir", "defiler", "vider"}
for log in sorted(Path(sys.argv[1]).glob("*.jsonl")):
    acts, failed, errors, when = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(list)
    for line in log.read_text("utf-8").splitlines():
        d = json.loads(line)
        k = d["exercise"] or "(avant)"
        when[k].append(d["t"])
        if "error" in d:
            errors[k] += 1
        elif d["what"] in EFFORT:
            acts[k] += 1
            failed[k] += "failed" in d
    print(log.stem)
    for k in when:
        print(f"  {k[:32]:32} {acts[k]:4} gestes  {failed[k]:3} ratés  {errors[k]:2} erreurs du site  {(max(when[k]) - min(when[k])) / 60:5.1f} min")
