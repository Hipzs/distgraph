"""Un projet fait de tâches incertaines : durée totale, coût, et tâches qui retardent la fin.

Une tâche par ligne : « nom ; optimiste ; probable ; pessimiste ; coût par jour ; après ». Les deux dernières cases sont facultatives.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .engine import Sampler, constant, expert_law, maximum, total
from .metrics import _num, chart, curve, line, pct

SAMPLE = "Étude ; 3 ; 5 ; 10 ; 400\nAchats ; 5 ; 8 ; 20 ; 100 ; Étude\nLogiciel ; 8 ; 12 ; 25 ; 500 ; Étude\nMontage ; 2 ; 4 ; 7 ; 600 ; Achats, Logiciel"
DRAWS = 40_000


def parse(text):
    tasks = {}
    for row in str(text).splitlines():
        if not row.strip():
            continue
        cells = [c.strip() for c in row.split(";")]
        name = cells[0]
        if len(cells) < 4 or not name:
            raise ValueError(f"« {row.strip()} » : écris nom ; optimiste ; probable ; pessimiste ; coût par jour ; après.")
        if name.lower() in tasks:
            raise ValueError(f"Deux tâches s'appellent « {name} ».")
        try:
            low, mode, high = (float(c.replace(",", ".")) for c in cells[1:4])
            rate = float(cells[4].replace(",", ".")) if len(cells) > 4 and cells[4] else 0.0
        except ValueError:
            raise ValueError(f"« {name} » : les durées et le coût doivent être des nombres.") from None
        if not 0 <= low <= mode <= high:
            raise ValueError(f"« {name} » : range les durées dans l'ordre, de la plus courte à la plus longue.")
        after = [a.strip() for cell in cells[5:] for a in cell.split(",") if a.strip()]          # « A, B » ou « A ; B »
        for a in after:
            if a.lower() not in tasks:
                raise ValueError(f"« {name} » vient après « {a} », qui n'est pas dans une ligne au-dessus.")
        tasks[name.lower()] = (name, low, mode, high, rate, [a.lower() for a in after])
    if not tasks:
        raise ValueError("Écris au moins une tâche.")
    if len(tasks) > 60:
        raise ValueError("Au plus 60 tâches.")
    return tasks


@lru_cache(32)
def _build(text):
    """Les mêmes lignes rendent les mêmes tirages : le bloc de la durée et celui du coût restent liés."""
    tasks, days, ends = parse(text), {}, {}
    for key, (_, low, mode, high, _, after) in tasks.items():
        days[key] = expert_law(low, mode, high) if high > low else constant(low)
        start = maximum(*(ends[a] for a in after)) if len(after) > 1 else ends[after[0]] if after else None
        ends[key] = days[key] if start is None else start + days[key]
    last = [k for k in tasks if not any(k in t[5] for t in tasks.values())]
    span = maximum(*(ends[k] for k in last)) if len(last) > 1 else ends[last[0]]
    costs = [days[k] * t[4] for k, t in tasks.items() if t[4]]
    return tasks, days, ends, span, total(*costs) if costs else constant(0), last


def schedule(text, what="time"):
    """Durée totale (what="time") ou coût (what="cost") d'un projet décrit tâche par tâche."""
    if what not in ("time", "cost"):
        raise ValueError('Planning : choisis "time" ou "cost".')
    built = _build(str(text).strip())
    return built[3] if what == "time" else built[4]


def report(laws, out, text, what, share, **_):
    tasks, days, ends, span, cost, last = _build(str(text).strip())
    s = Sampler(DRAWS, 0)
    d, e = ({k: np.broadcast_to(s.sample(v), DRAWS) for k, v in part.items()} for part in (days, ends))
    final = np.broadcast_to(s.sample(span), DRAWS)
    critical = {k: np.zeros(DRAWS, bool) for k in tasks}
    for k in last:
        critical[k] = e[k] >= final - 1e-9
    for k in reversed(list(tasks)):         # on remonte depuis la fin : qui a fait attendre la tâche suivante ?
        after = tasks[k][5]
        for a in after:
            critical[a] = critical[a] | critical[k] & (e[a] >= e[k] - d[k] - 1e-9)
    held = float(out.quantile(np.array(share)))
    plain = {}
    for k, t in tasks.items():
        plain[k] = max((plain[a] for a in t[5]), default=0) + t[2]
    naive = max(plain.values()) if what == "time" else sum(t[2] * t[4] for t in tasks.values())
    unit = "La date calculée" if what == "time" else "Le budget calculé"
    rows = sorted(([t[0], pct(critical[k].mean()), float(d[k].mean()), float(np.corrcoef(d[k], final)[0, 1]) if d[k].std() > 0 and final.std() > 0 else 0.0] for k, t in tasks.items()), key=lambda r: -r[1]["p"])
    q = np.linspace(.02, .98, 60)
    return [{"stats": [[f"Tenu {_num(10 * share)} fois sur 10", held], ["En moyenne", out.mean], ["Avec les durées probables" if what == "time" else "Avec les coûts probables", naive]]},
            {"text": f"{unit} avec les seules valeurs probables, {_num(naive)}, n'est tenu{'e' if what == 'time' else ''} que {_num(100 * float(out.cdf(np.array(naive))))} fois sur 100."},
            chart([line(out.quantile(q), q, "chance de tenir")], "durée" if what == "time" else "coût", unit="%", marks=[[held, _num(held)]]),
            {"title": "Quelle tâche retarde la fin ?"},
            {"table": {"head": ["Tâche", "Retarde la fin", "Durée moyenne", "Lien avec la fin"], "rows": rows}},
            {"text": "« Retarde la fin » : part des cas où un jour de plus sur cette tâche décale tout le projet. Commence par celles du haut."}]
