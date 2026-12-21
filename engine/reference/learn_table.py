"""Lays out what the `learn` stage found, and says whether it passed by the rule fixed before the run.

    python3 reference/learn_table.py results/learn --about assets/changes/test/about.json --order results/order

Every number is on lessons and screens the training never saw, except the last line. A run that a gate stopped has
only some of the files: what is not there is left out.

The model was trained twice, from the same start, on the same lessons in the same order. "words" learned from the
teacher's words alone. "words and states" also pulled its states towards the model's own given whole pictures.

What each row shows. A click on a named thing in the newest change needs the newest squares put in their place in
the picture and read; it does not need what the picture held before. A click on a thing in an older change needs
the updates to add up. A click on a thing that never changed, and the open questions, need the first picture to
have stayed.

The rule. The main number is clicks on a named thing in the newest change, on held-out photographs. Whole pictures
set the ceiling. The floor is what can be had without reading the newest squares at all: the model as it comes given
squares, or a click on the middle of one clump of the newest squares picked without looking, whichever lands more
often. Training passes if it closes at least half of what lies between floor and ceiling, fails if it closes under a
fifth, and is between otherwise. Each training is held to the rule on its own. Which of the two did better is said
only if the lessons they disagree on could not have fallen that way by chance.
"""

import argparse
import json
import math
import re
from pathlib import Path


def judged(path):
    if not path.exists():
        return None
    return [x for x in json.loads(path.read_text())["answers"] if x.get("right") is not None]


def of(answers, keep):
    if answers is None:
        return None
    some = [x for x in answers if keep(x)]
    return sum(x["right"] for x in some), len(some)


def cell(pair):
    return "-  " if pair is None or pair[1] == 0 else f"{pair[0]:>3} of {pair[1]:<3}"


def share(pair):
    return pair[0] / pair[1] if pair and pair[1] else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("--about", type=Path, required=True, help="about.json of the held-out lessons")
    p.add_argument("--order", type=Path, help="the folder of the `order` stage, for the hand-written screens as the model comes")
    p.add_argument("--name", default="adapter")
    a = p.parse_args()
    t = a.results
    # The two trainings, by what each learned from, and the start of its files' names.
    first_label = a.name if a.name != "adapter" else "words"
    arms = [(first_label, str(t / a.name)), ("words and states", str(t / f"{a.name}-states"))]
    about = {x["name"]: x for x in json.loads(a.about.read_text())}
    named = lambda part: lambda x: part in x["case"]
    first_head = ("trained on", f"{first_label},", "squares") if a.name != "adapter" else ("trained on", "words,", "squares")
    heads = [("as it comes,", "squares", ""), first_head, ("trained on", "words and", "states, squares"), ("whole", "pictures", "")]
    for line in range(3):
        print(f"{'':<50}" + "".join(f"{x[line]:>17}" for x in heads))

    def row(label, four, keep, right=None):
        """One row: the model as it comes, the two trainings, and whole pictures."""
        if right:
            four = [x and [{**y, "right": right(y)} for y in x if keep(y)] for x in four]
        cells = [of(x, keep) for x in four]
        print(f"{label:<50}" + "".join(f"{cell(c):>17}" for c in cells))
        return cells

    def in_any(x):
        """Whether an answer clicked on any of the things the newest change brought, named or not."""
        made, click = about[x["case"]], re.search(r"click (\d+) (\d+)", x.get("says", ""))
        if not click:
            return False
        px, py = int(click[1]) * made["size"][0] / 1000, int(click[2]) * made["size"][1] / 1000
        return any(b[0] <= px <= b[2] and b[1] <= py <= b[3] for b in made["newest"])

    both = lambda end: [judged(Path(f"{start}.{end}.judged.json")) for _, start in arms]
    print("Held-out lessons: photographs")
    held = [judged(t / "stock-test.judged.json"), *both("test"), judged(t / "teacher-test.judged.json")]
    main_row = row("  click the named thing in the newest change", held, named("photo-newest"))
    row("    ... or any thing the newest change brought", held, named("photo-newest"), in_any)
    lessons = [x for x in about.values() if x["from"] == "photo" and x["kind"] == "newest"]
    blind = sum(x["blind"] for x in lessons) / len(lessons)
    print(f"    a click on one clump of the newest squares, picked without looking, lands in {100 * blind:.0f} of 100")
    row("  click a thing in an older change", held, named("photo-older"))
    untouched = row("  click a thing that never changed", held, named("photo-untouched"))

    print("Screens, never trained on: made-up pages")
    pages = [judged(t / "stock-pages.judged.json"), *both("pages"), judged(t / "teacher-pages.judged.json")]
    row("  click inside what appeared, placed freely", pages, lambda x: x["case"].endswith("-free"))
    row("  click outside what appeared", pages, lambda x: x["case"].endswith("-outside"))

    print("Screens, never trained on: hand-written cases")
    order = a.order
    cases = [judged(order / "rows.judged.json") if order else None, *both("cases-squares"), judged(order / "whole.judged.json") if order else None]
    row("  clicks inside the changed squares", cases, lambda x: x.get("inside") is True)
    row("  clicks outside them", cases, lambda x: x.get("inside") is False)
    row("  every moment", cases, lambda x: True)
    harms = [of(x, lambda y: True) for x in both("cases-whole")]
    row("  every moment, the trained one given whole screens", [None, *both("cases-whole"), None], lambda x: True)

    files = [("as it comes, squares", t / "stock.loss.json")] + [(f"trained on {what}, squares", Path(f"{start}.loss.json")) for what, start in arms] + [("whole pictures", t / "whole.loss.json")]
    files = [(label, json.loads(path.read_text())["losses"]) for label, path in files if path.exists()]
    mean = lambda xs: f"{sum(xs) / len(xs):.3f}" if xs else "-"
    print("Open questions, held out: how far from the teacher's own words (lower is nearer)")
    for label, losses in files:
        losses = [x for x in losses if "-open" in x["case"]]
        by = lambda part: [x["loss"] for x in losses if part in x["case"]]
        print(f"  {label:<38} all {mean(by('')):>6}   edited photographs {mean(by('edit-')):>6}   film {mean(by('film-')):>6}   ({len(losses)} lessons)")
    print("All held-out lessons: how far the model's states are from its own given whole pictures (0 is the same)")
    print("  The whole-pictures row is the model against itself: what rounding alone makes. Training on words and states")
    print("  was told to lower this number, so its row shows that the lowering carries to lessons it never saw, not more.")
    for label, losses in files:
        losses = [x for x in losses if "apart" in x]
        if losses:
            # A third of the layers at a time, from the first to the last.
            layers = [sum(x["apart"][i] for x in losses) / len(losses) for i in range(len(losses[0]["apart"]))]
            third = len(layers) // 3
            parts = [layers[:third], layers[third : len(layers) - third], layers[len(layers) - third :]]
            print(f"  {label:<38} all layers {sum(layers) / len(layers):.4f}   first third {sum(parts[0]) / len(parts[0]):.4f}   middle {sum(parts[1]) / len(parts[1]):.4f}   last third {sum(parts[2]) / len(parts[2]):.4f}   ({len(losses)} lessons)")

    print("During training: held-out clicks on the named thing in the newest change")
    for what, start in arms:
        for path in sorted(Path(start).parent.glob(f"{Path(start).name}.held-*.judged.json"), key=lambda q: int(q.name.split("held-")[1].split(".")[0])):
            mid = judged(path)
            same = {x["case"] for x in mid}
            ends = [of(x, lambda y: y["case"] in same) for x in (held[0], held[-1])]
            print(f"  {what}, after {path.name.split('held-')[1].split('.')[0]:>4} lessons: {cell(of(mid, lambda x: True)).strip()}; on the same lessons, as it comes {cell(ends[0]).strip()}, whole pictures {cell(ends[1]).strip()}")
    taught = judged(t / "teacher-train.judged.json")
    for what, start in arms:
        seen = judged(Path(f"{start}.train.judged.json"))
        if taught and seen:
            kept = {x["case"] for x in taught if x["right"]}
            print(f"Lessons it trained on, {what}, clicks on the named thing in the newest change: {cell(of(seen, lambda x: x['case'] in kept)).strip()}")
        log = Path(f"{start}.log.json")
        if log.exists() and (rows := [x for x in json.loads(log.read_text()) if "pulls" in x]):
            weight, last = rows[-1]["weight"], rows[-1]
            denom = weight * last["pulls"][1]
            if denom > 0:
                print(f"In training on {what}, the states were weighed {weight:.3g}, which made them pull as hard as the words at the start. At lesson {last['lesson']} the words pulled {last['pulls'][0] / denom:.2f} times as hard as the states.")

    for what, start in arms:
        probe_path = Path(f"{start}.probe.json")
        if probe_path.exists():
            pr = json.loads(probe_path.read_text())
            print(f"\nTrigger head probe ({what}, 3-class quiet/act/speak on frozen last-token hidden states):")
            for split in ("train", "held", "extra"):
                if split in pr:
                    m = pr[split]
                    q = m["quiet_vs_respond"]
                    roc = f"{q['auroc']:.3f}" if q["auroc"] is not None else "-"
                    q95 = f"{100 * q['quiet_recall_at_95_respond']:.1f}%" if q["quiet_recall_at_95_respond"] is not None else "-"
                    print(f"  {split:<6} {m['n']:>4} moments: 3-class acc {100 * m['accuracy']:.1f}%, quiet AUROC {roc}, quiet skip @95% respond {q95}")

    stock, whole = share(main_row[0]), share(main_row[-1])
    print()
    # A training whose answers were cut short by the time limit is not held to the rule.
    whole_there = lambda pair: bool(pair) and bool(main_row[-1]) and pair[1] == main_row[-1][1]
    for (what, _), pair, harm in zip(arms, main_row[1:3], harms):
        tuned = share(pair)
        if None in (stock, tuned, whole):
            continue
        if not whole_there(pair):
            print(f"Trained on {what}: only {pair[1]} of the {main_row[-1][1]} lessons of the main number were answered, so it is not held to the rule.")
            continue
        floor = max(stock, blind)
        print(f"Trained on {what}. Floor {100 * floor:.0f} ({'the blind click' if blind > stock else 'the model as it comes'}), ceiling {100 * whole:.0f}, trained {100 * tuned:.0f}, of 100.")
        if whole - floor < 0.2:
            print("  Floor and ceiling are under 20 apart: too little room to say anything.")
        else:
            closed = (tuned - floor) / (whole - floor)
            print(f"  It closed {100 * closed:.1f}% of what lies between. By the rule fixed before the run: {'PASS' if closed >= 0.5 else 'FAIL' if closed < 0.2 else 'BETWEEN'}.")
        if harm:
            print(f"  No harm, whole screens: {harm[0]} of {harm[1]} with the training on, where 73 or more of 92 was the line.")
    for (what, _), pair in zip(arms, untouched[1:3]):
        if untouched[0] and pair:
            print(f"No harm, clicks on what never changed, trained on {what}: {pair[0]} of {pair[1]}, and {untouched[0][0]} as it comes, where 3 below was the line.")

    one, two = ({x["case"]: x["right"] for x in h if "photo-newest" in x["case"]} if h else None for h in held[1:3])
    if one and two and whole_there(main_row[1]) and whole_there(main_row[2]):
        shared = one.keys() & two.keys()
        first, second = sum(one[c] and not two[c] for c in shared), sum(two[c] and not one[c] for c in shared)
        n, k = first + second, max(first, second)
        # If neither were better, each lesson they disagree on would fall either way like a coin.
        chance = min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n) if n else 1.0
        print(f"\nThe two trainings, on the main number's {len(shared)} lessons: only {arms[0][0]} right in {first}, only {arms[1][0]} right in {second}.")
        print(f"A split at least this uneven comes by chance {100 * chance:.0f} times in 100: {'so one did better: ' + arms[first < second][0] if chance < 0.05 else 'too often to say that either did better'}.")
        print("Each was trained once. This allows for luck in which lessons were held out, not for luck in the training itself.")


if __name__ == "__main__":
    main()
