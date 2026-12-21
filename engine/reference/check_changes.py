"""Checks the lessons of `make_changes.py` against what the engine made of them.

    python3 -I reference/check_changes.py assets/changes/train train.json
    python3 -I reference/check_changes.py assets/changes/test test.json

The second file is what `real export` wrote for the folder. Three things:

1. The squares the engine gave the model are exactly the squares in which the pictures differ, counted here from the
   picture files by other code, and they come in reading order.
2. Whether the place to click can be guessed without understanding the squares. Each guess below knows less than the
   model should: the middle of the picture, the middle of the newest squares, the middle of one clump of them picked
   without looking, the first square given. A lesson set on
   which one of them does well would teach that guess instead.
3. What is asked last is asked of every lesson, once, and the model is given nothing of its own from the moments at
   which it kept quiet.

Exits with an error if 1 or 3 fails. 2 is printed to be read.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

UNIT = 32


def differ(a, b):
    d = (a != b).any(axis=2)
    rows, cols = d.shape[0] // UNIT, d.shape[1] // UNIT
    return np.flatnonzero(d.reshape(rows, UNIT, cols, UNIT).any(axis=(1, 3))).tolist()


def clump_middles(squares, cols):
    """The middle of each group of squares that touch side to side."""
    left, out = set(squares), []
    while left:
        todo, clump = [left.pop()], []
        while todo:
            s = todo.pop()
            clump.append(s)
            for near in (s - cols, s + cols, s - 1 if s % cols else -1, s + 1 if (s + 1) % cols else -1):
                if near in left:
                    left.remove(near)
                    todo.append(near)
        xs, ys = [c % cols for c in clump], [c // cols for c in clump]
        out.append(((min(xs) + max(xs) + 1) * UNIT // 2, (min(ys) + max(ys) + 1) * UNIT // 2))
    return out


def main():
    folder, exported = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
    about = {a["name"]: a for a in json.loads((folder / "about.json").read_text())}
    guesses, wrong, asked = Counter(), [], Counter()
    for case in exported["cases"]:
        a = about[case["name"]]
        last = case["squares"][-1]
        pieces = last["pieces"]
        pictures = [p for p in pieces if "p" in p]
        loaded = {i: np.asarray(Image.open(folder / case["screens"][i]).convert("RGB")) for i in {p["p"] for p in pictures}}
        cols = case["width"] // UNIT
        # 1. The first picture whole, and after it exactly the squares that differ from the picture before, in order.
        if pictures[0]["s"] is not None:
            wrong.append(f"{case['name']}: the first picture is not given whole")
        for before, after in zip(pictures, pictures[1:]):
            mine = differ(loaded[before["p"]], loaded[after["p"]])
            if after["s"] != mine:
                wrong.append(f"{case['name']}: the engine gave {len(after['s'] or [])} squares of picture {after['p']} and {len(mine)} differ")
        if [len(p["s"]) for p in pictures[1:]] != a["sent"]:
            wrong.append(f"{case['name']}: the maker counted {a['sent']} squares and the engine gave {[len(p['s']) for p in pictures[1:]]}")
        # 3. One question at the end; nothing of the model's own unless something was asked of the first picture.
        thoughts = sum("thought" in p for p in pieces)
        if thoughts != (1 if a["first"] else 0):
            wrong.append(f"{case['name']}: {thoughts} of the model's own turns stand before the last question")
        asked[a["asked"]] += 1
        # 2. Guesses at the place to click.
        if "click" not in str(last["expect"]) or isinstance(last["expect"], str):
            continue
        x0, y0, x1, y1 = last["expect"]["click"]
        inside = lambda x, y: x0 <= x <= x1 and y0 <= y <= y1
        newest = pictures[-1]["s"]
        xs, ys = [s % cols * UNIT + UNIT // 2 for s in newest], [s // cols * UNIT + UNIT // 2 for s in newest]
        kind = f"{a['from']} {a['kind']}"
        guesses[kind, "asked"] += 1
        guesses[kind, "the box's share of the picture"] += (x1 - x0 + 1) * (y1 - y0 + 1) / (case["width"] * case["height"])
        guesses[kind, "the middle of the picture"] += inside(case["width"] // 2, case["height"] // 2)
        guesses[kind, "the middle of the newest squares' box"] += inside((min(xs) + max(xs)) // 2, (min(ys) + max(ys)) // 2)
        guesses[kind, "the average place of the newest squares"] += inside(sum(xs) // len(xs), sum(ys) // len(ys))
        middles = clump_middles(newest, cols)
        mine = sum(inside(x, y) for x, y in middles) / len(middles)
        guesses[kind, "the middle of one clump of them, any one"] += mine
        if a.get("blind") is not None and abs(mine - a["blind"]) > 1e-9:
            wrong.append(f"{case['name']}: the maker put a blind click at {a['blind']:.2f} and it is {mine:.2f}")
        guesses[kind, "the first square given"] += inside(xs[0], ys[0])
        guesses[kind, "the last square given"] += inside(xs[-1], ys[-1])
    print(f"{len(exported['cases'])} lessons; the last question comes {dict(asked)}")
    print(f"1 and 3: {'hold for every lesson' if not wrong else f'{len(wrong)} FAIL'}")
    for line in wrong[:20]:
        print("  " + line)
    print("2. How often a guess lands in the place to click:")
    for kind in sorted({k for k, _ in guesses}):
        n = guesses[kind, "asked"]
        print(f"  {kind} ({n} lessons)")
        for guess in ("the box's share of the picture", "the middle of the picture", "the middle of the newest squares' box", "the average place of the newest squares", "the middle of one clump of them, any one", "the first square given", "the last square given"):
            print(f"    {guess:<42} {100 * guesses[kind, guess] / n:>4.0f}%")
    if wrong:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
