"""Where the engine and the official code part, when they are given the same and do not pick the same next token.

    target/release/real export --model MODEL --cases CASES --out T/test.json --values 6 --device cuda --dtype bf16
    .venv/bin/python reference/where.py --model MODEL --samples T/test.json --screens CASES \
        --values T/test.values.safetensors --layers NAME.WAY.STEP,... --out T --device cuda --dtype bf16
    target/release/real where --model MODEL --cases CASES --moments NAME.WAY.STEP,... --gold T --device cuda --dtype bf16

The two codes differ in three things, and each is tried by itself here, at every moment the engine wrote its scores for:

- **the pictures' values.** Each code encodes the pictures with its own encoder. The official code is also given the
  engine's values in place of its own.
- **reading in pieces.** The engine reads a run of text, then a picture, then text, as a stream arrives. The official
  code reads it all at once. Here the official code also reads in the engine's pieces, and the engine's file holds its
  scores read at once.
- **the layers themselves.** What is left when both are given the same values and read the same way.

For the moments named with `--layers`, what every part of every layer makes is kept as well, at once and in pieces,
with the values the official code was given: `real where` holds the engine against that layer by layer.

Nothing here is a pass or a fail. It says where the difference is.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import DynamicCache

import tune
from make_real import Layers

READINGS = ["official, at once", "official, in pieces", "official, the engine's pictures", "engine, at once", "engine, in pieces"]
# Which two are held against each other, and what the two differ in.
PAIRS = [
    ("engine, in pieces", "official, at once", "everything (what the check before training compared)"),
    ("engine, at once", "official, at once", "the pictures' values and the layers"),
    ("engine, at once", "official, the engine's pictures", "the layers alone"),
    ("official, the engine's pictures", "official, at once", "the pictures' values alone, in the official code"),
    ("official, in pieces", "official, at once", "reading in pieces alone, in the official code"),
    ("engine, in pieces", "engine, at once", "reading in pieces alone, in the engine"),
    ("engine, in pieces", "official, in pieces", "the pictures' values and the layers, both in pieces"),
]


cuts, in_pieces = tune.cuts, tune.in_pieces


def lay(r, case, moment, pictures=None):
    """A moment as the model reads it, with no thought at the earlier moments, as the engine's file has it. With
    `pictures`, those values stand in place of the official encoder's, in the order the pictures come."""
    if pictures is None:
        return r.lay(case, moment, [[]] * moment["step"])
    given = iter(pictures)
    r.see = lambda name, squares: next(given).to(r.device)
    try:
        laid = r.lay(case, moment, [[]] * moment["step"])
    finally:
        del r.see
    assert next(given, None) is None, "more pictures were given than the moment has"
    return laid


def far(got, want):
    """How far `got` is from `want`, as a share of the size of `want`. The engine's `off`."""
    got, want = got.double(), want.double()
    return ((got - want).norm() / want.norm().clamp_min(1e-30)).item()


def moments(r, key):
    for case in r.cases:
        for way in ("whole", "squares"):
            for moment in case[way]:
                name = f"{case['name']}.{way}.{moment['step']}"
                if f"{name}.scores" in key:
                    yield name, case, moment


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--samples", required=True, help="what `real export` wrote")
    p.add_argument("--screens", required=True, help="the folder with the cases' screens")
    p.add_argument("--values", required=True, help="the engine's values, written beside the samples")
    p.add_argument("--layers", default="", help="moments to keep every layer of, as NAME.WAY.STEP with commas between")
    p.add_argument("--out", required=True, help="a folder for the table")
    p.add_argument("--gold", help="a folder for the layers, which are large; the table's folder if not given")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="f32", choices=list(tune.DTYPES))
    p.add_argument("--rank", type=int, default=1)
    p.add_argument("--attention-rank", type=int, default=16)
    p.add_argument("--max-thought", type=int)
    a = p.parse_args()
    out, kept = Path(a.out), Path(a.gold or a.out)
    out.mkdir(parents=True, exist_ok=True)
    kept.mkdir(parents=True, exist_ok=True)
    r = tune.Reader(a)
    r.use(a.samples, a.screens)
    r.strips_from(None)
    key = load_file(a.values)
    # The tiny model knows fewer tokens than the tokenizer has, and the mark that closes a thought is folded into its
    # range as every other token is.
    close, image = r.fold([r.marks["close"]])[0], r.marks["image"]
    # Tokens are given by number, except the one that closes a thought: `real where` and the table's reader have
    # the tokenizer, and this needs nothing the training does not.
    say = lambda t: "</think>" if t == close else f"#{t}"

    table, official = [], {}
    for name, case, moment in moments(r, key):
        laid = lay(r, case, moment)
        theirs = [key[f"{name}.picture.{n}"] for n in range(sum("p" in piece for piece in moment["pieces"]))]
        mask = torch.tensor([t == image for t in laid.ids])
        assert len(cuts(laid.ids, image)) >= 2 * len(theirs), f"{name}: a picture does not stand between text"
        scores = {
            "official, at once": r.read(laid)[-1],
            "official, in pieces": in_pieces(r, laid),
            "official, the engine's pictures": r.read(lay(r, case, moment, theirs))[-1],
            "engine, at once": key[f"{name}.once"],
            "engine, in pieces": key[f"{name}.scores"],
        }
        scores = {k: v.float().cpu() for k, v in scores.items()}
        official[name] = scores
        row = {"name": name, "first": moment["step"] == 0, "tokens": len(laid.ids), "pictures": len(theirs), "pictures_far": far(torch.cat(theirs).float(), laid.values[mask.to(laid.values.device)].float().cpu()), "read": {}}
        for who, s in scores.items():
            chance, best = s.softmax(-1), s.topk(3).indices.tolist()
            row["read"][who] = {"top": best, "chances": [round(chance[t].item(), 4) for t in best], "close": round(chance[close].item(), 4), "far": far(s, scores["official, at once"])}
        # `far` is a share of the size of the second, which is the one the first is held against.
        row["apart"] = [far(scores[one], scores[other]) for one, other, _ in PAIRS]
        table.append(row)
        print(f"{name}: {row['tokens']} tokens, {row['pictures']} pictures, the engine's {row['pictures_far']:.1e} from the official code's", flush=True)
        for who in READINGS:
            one = row["read"][who]
            print(f"    {who:<34} {', '.join(f'{say(t)} {c:.3f}' for t, c in zip(one['top'], one['chances'])):<60} scores {one['far']:.1e} from the official code at once", flush=True)
    (out / "table.json").write_text(json.dumps(table, indent=1))

    def count(rows, one, other):
        return f"{sum(row['read'][one]['top'][0] == row['read'][other]['top'][0] for row in rows)} of {len(rows)}"

    first, later = [row for row in table if row["first"]], [row for row in table if not row["first"]]
    print(f"\nThe same most likely next token, at {len(table)} moments: {len(first)} are a case's first moment and {len(later)} come later.")
    middle = lambda rows, n: sorted(row["apart"][n] for row in rows)[len(rows) // 2] if rows else float("nan")
    print(f"{'':<70} {'all':>9} {'first':>9} {'later':>9}   scores apart, first and later (median)")
    for n, (one, other, what) in enumerate(PAIRS):
        print(f"{one + '  |  ' + other:<70} {count(table, one, other):>9} {count(first, one, other):>9} {count(later, one, other):>9}   {middle(first, n):.1e} {middle(later, n):.1e}   differ in: {what}")
    print("\nThe chance each gives to closing its thought at once, averaged over the later moments:")
    for who in READINGS:
        print(f"    {who:<34} {sum(row['read'][who]['close'] for row in later) / max(len(later), 1):.3f}")
    print("\nHow far the scores are from the official code at once, median over all moments:")
    for who in READINGS[1:]:
        fars = sorted(row["read"][who]["far"] for row in table)
        print(f"    {who:<34} {fars[len(fars) // 2]:.1e}")

    # Every layer, for the moments asked for.
    named = {name: (case, moment) for name, case, moment in moments(r, key)}
    for name in filter(None, a.layers.split(",")):
        assert name in named, f"{name} is not one of the moments the engine wrote its scores for"
        case, moment = named[name]
        laid = lay(r, case, moment)
        gold = {"x": laid.values.float().cpu()}
        layers = Layers(r.model, 8, whole=True)
        gold["last"] = r.read(laid)[-1].float().cpu()
        for k, v in layers.take().items():
            gold[k if k.startswith("whole.") else f"part.{k}"] = v
        layers = Layers(r.model, 8)
        gold["pieces_last"] = in_pieces(r, laid).float().cpu()
        gold.update({f"pieces.{k}": v for k, v in layers.take().items()})
        theirs = [key[f"{name}.picture.{n}"] for n in range(sum("p" in piece for piece in moment["pieces"]))]
        gold["pictures_last"] = r.read(lay(r, case, moment, theirs))[-1].float().cpu()
        save_file({k: v.contiguous().clone() for k, v in gold.items()}, str(kept / f"{name}.safetensors"))
        print(f"kept every layer of {name}: {len(laid.ids)} tokens, read in {len(cuts(laid.ids, image))} pieces", flush=True)

    # Last, because it is untried on a GPU and nothing above depends on it. On a GPU the official code computes some
    # layers with kernels of its own, and without them with plain formulas, which is what it does on the Mac and what
    # the engine was written from. If the engine is nearer to the plain reading than to the one with kernels, part of
    # what looks like the engine being off is the official code being off from itself.
    try:
        r.model.reset_kernels()
        plain, rows = "official, plain, at once", []
        for name, case, moment in moments(r, key):
            s = r.read(lay(r, case, moment))[-1].float().cpu()
            rows.append({"name": name, "top": s.topk(3).indices.tolist(), "close": round(s.softmax(-1)[close].item(), 4), "far": {who: far(s, other) for who, other in official[name].items()}, "same": {who: s.argmax().item() == other.argmax().item() for who, other in official[name].items()}})
        (out / "plain.json").write_text(json.dumps(rows, indent=1))
        print(f"\nThe official code without its kernels, at once, at {len(rows)} moments, held against each of the others:")
        for who in READINGS:
            fars = sorted(row["far"][who] for row in rows)
            print(f"    {who:<34} the same next token at {sum(row['same'][who] for row in rows)} of {len(rows)}, scores {fars[len(fars) // 2]:.1e} apart (median)")
        print(f"    its chance of closing the thought at once, averaged over the later moments: {sum(row['close'] for row, t in zip(rows, table) if not t['first']) / max(len(later), 1):.3f}")
    except Exception as wrong:
        print(f"\nThe official code without its kernels could not be read: {type(wrong).__name__}: {wrong}", flush=True)


if __name__ == "__main__":
    main()
