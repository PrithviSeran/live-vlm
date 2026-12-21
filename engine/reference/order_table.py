"""Lays the four ways of the `order` stage side by side: python order_table.py results/order

Only moments after the first screen can differ between the ways. The first screen is given whole in all of them, so
its answers have to be the same in all four files: where they are not, that is how much a run differs from itself.
"""

import json
import sys
from pathlib import Path

WAYS = (("rows", "squares in rows"), ("engine", "squares, engine's order"), ("rows-placed", "rows, encoded in the whole screen"), ("whole", "whole screens"))
folder = Path(sys.argv[1])
got = {key: {(x["case"], x["step"]): x for x in json.loads((folder / f"{key}.judged.json").read_text())["answers"]} for key, _ in WAYS if (folder / f"{key}.judged.json").exists()}
moments = sorted(set.intersection(*(set(g) for g in got.values())))
groups = (
    ("clicks inside the squares given last", lambda x: x["step"] > 0 and x["inside"] is True),
    ("clicks outside the squares given last", lambda x: x["step"] > 0 and x["inside"] is False),
    ("everything else after the first screen", lambda x: x["step"] > 0 and x["inside"] is None),
    ("the first screen", lambda x: x["step"] == 0),
)
first = next(iter(got.values()))
print(f"{'':42}" + "".join(f"{name:>36}" for key, name in WAYS if key in got))
for title, belongs in groups:
    chosen = [m for m in moments if belongs(first[m])]
    print(f"{title:42}" + "".join(f"{f'{sum(g[m]['right'] for m in chosen)} of {len(chosen)}':>36}" for g in got.values()))
start = [m for m in moments if m[1] == 0]
same = sum(len({(tuple(g[m]["thought"]), tuple(g[m]["answer"] or ())) for g in got.values()}) == 1 for m in start)
print(f"\nFirst screens answered the same in every way: {same} of {len(start)}.")
print("\nEach click inside the squares given last:")
for m in (m for m in moments if groups[0][1](first[m])):
    print(f"  {m[0]} {m[1]}: wanted {first[m]['wanted']}")
    for (key, name) in WAYS:
        if key in got:
            print(f"      {'right' if got[key][m]['right'] else 'WRONG':5} {name}: {got[key][m]['says'][:110]}")
