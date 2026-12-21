"""Makes lessons for teaching the model that the squares it is given after a whole picture are what changed in it.

    python3 -I reference/make_changes.py assets/sources assets/changes --seed 1

After its first whole picture the model is only given the 32-pixel squares that changed. As it comes, it takes those
squares for another, smaller picture. These lessons are for teaching it to lay them on the picture it already has,
and for testing whether it learned. None of them is a screen: the pictures are photographs, real edits of
photographs, and frames of films. Whether what is learned carries to screens is tested on screens it never trained on.

Every lesson has one shape: a whole picture, then one to three later pictures, then a question whose answer depends
on the picture as it is now. The answer to learn is not written here. It is what the model itself writes when it is
given every picture whole, and `tune.py` gets it from the model.

Where the pictures come from, all in SOURCES:

- `coco/val2017.zip` and `coco/annotations_trainval2017.zip`: photographs with the outline and name of each thing in
  them. The change is made here: a thing cut out of another photograph appears, moves or goes away. Where it is and
  what it is called are known exactly, so the question can be "click the dog" and the answer can be checked.
- `magicbrush/dev-*.parquet`: a photograph and the same photograph edited by a person with an image editor. Only
  second and later edits are used: there, everything outside the edit is the same to the last pixel.
- `films/*.mov`: frames of a film a twelfth of a second to a second apart. A square counts as changed when it differs
  from the model's copy by more than the grain of the film, as a camera would be sent. The later picture is the
  earlier one with those squares replaced: that is the picture the model has once it has been sent them.

The questions:

- to click a named thing that is in the newest change, in an older change, or in a part that never changed;
- to click what changed, for an edit that is in one place;
- an open question about the picture as it is now.

No open question asks what changed. The answer to learn is the model's own when it is given whole pictures, and to
say what changed it would have to tell two whole pictures apart, which nothing here can check.

The newest change of a photograph always brings two to four named things, so that the place to click cannot be had
from where the newest squares are alone: `blind` in `about.json` is how often a click on the middle of one clump of
the newest squares, picked without looking, would land.

In three lessons out of four the question comes once, and before it nothing is asked and the right thing is to keep
quiet. In the others something is asked of the first picture too, and that answer stands in the history: either the
same thing is clicked before it moves, or the picture is described in a sentence, which is a caption a person wrote
for the photograph. In two lessons out of three the last question comes after the last change has arrived, and in
the third it is typed just before it.

Photographs, things to paste, edited photographs and stretches of film are each split in two, and the test lessons
use only the side that training never sees. The same seed gives the same lessons.

Writes, in `OUT/train` and `OUT/test`: `cases.json` in the form `behave.rs` reads, the pictures as PNGs, `about.json`
saying how each lesson was made, and `sheet.png` with the last picture of some lessons, the squares that changed
outlined and the place to click boxed.
"""

import argparse
import io
import json
import math
import random
import subprocess
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

UNIT = 32
MOST = 480  # the most squares one change may hold: more does not fit in the GPU's memory while learning
GRAIN = 8.0  # for film: how far a square has to be from the model's copy to be sent, as the engine measures it
TRAIN = {"photo": {"newest": 120, "older": 30, "untouched": 30, "open": 60}, "edit": {"point": 40, "open": 40}, "film": {"open": 80}}
TEST = {"photo": {"newest": 90, "older": 20, "untouched": 20}, "edit": {"open": 20}, "film": {"open": 20}}

CLICK = ["Click the {x}.", "Click on the {x}.", "Where is the {x}? Click it.", "Point to the {x} by clicking it."]
AGAIN = ["Click the {x} again.", "Now click the {x} where it is now.", "It moved. Click the {x} again."]
CHANGED = ["Click on the part of the picture that changed.", "Something in the picture changed. Click on it."]
OPEN = [
    "Describe the picture as it is now in one sentence.",
    "What do you see in the picture now?",
    "What is in the picture now? Answer in one sentence.",
    "Say in a sentence what the picture shows now.",
    "Name the main things in the picture as it is now.",
]
DESCRIBE = ["Describe this picture in one sentence.", "What is in this picture? One sentence.", "Say in a sentence what this picture shows."]


def ask(steps, pictures, asked, expect, rnd):
    """Puts the last question in: after the last change has arrived, or typed just before it arrives."""
    if rnd.random() < 2 / 3:
        steps.append({"typed": asked, "expect": expect})
        pictures.append(pictures[-1])
        return "after"
    steps[-1] = {"typed": asked, "expect": expect}
    return "with"


def squares_changed(a, b):
    """Which squares differ at all between two pictures, counted row by row: what the engine sends."""
    d = (a != b).any(axis=2)
    rows, cols = d.shape[0] // UNIT, d.shape[1] // UNIT
    return np.flatnonzero(d.reshape(rows, UNIT, cols, UNIT).any(axis=(1, 3)))


def distance(a, b):
    """For each square, the engine's own measure of how far it is from the same square of the other picture."""
    d = (a.astype(np.int32) - b.astype(np.int32)) ** 2
    rows, cols = d.shape[0] // UNIT, d.shape[1] // UNIT
    return np.sqrt(d.reshape(rows, UNIT, cols, UNIT, 3).sum(axis=(1, 3, 4)) / (UNIT * UNIT * 3))


def box_squares(box, cols):
    """The squares a box touches."""
    x0, y0, x1, y1 = box
    return {r * cols + c for r in range(y0 // UNIT, y1 // UNIT + 1) for c in range(x0 // UNIT, x1 // UNIT + 1)}


def clumps(squares, cols):
    """The squares in groups that touch side to side, each as the box around it, in pixels."""
    left, out = set(int(s) for s in squares), []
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
        out.append([min(xs) * UNIT, min(ys) * UNIT, (max(xs) + 1) * UNIT - 1, (max(ys) + 1) * UNIT - 1])
    return out


def blind(squares, cols, box):
    """How often a click on the middle of one clump of the newest squares, picked without looking at what is in
    them, lands in the place to click."""
    found = clumps(squares, cols)
    return sum(box[0] <= (c[0] + c[2]) // 2 <= box[2] and box[1] <= (c[1] + c[3]) // 2 <= box[3] for c in found) / len(found)


def apart(a, b, gap=UNIT):
    """Whether two boxes keep at least a square between them."""
    return a[2] + gap < b[0] or b[2] + gap < a[0] or a[3] + gap < b[1] or b[3] + gap < a[1]


# ---------------------------------------------------------------- photographs


class Photos:
    """COCO's validation photographs, with what is outlined in each and what people wrote about each."""

    def __init__(self, sources):
        self.zip = zipfile.ZipFile(sources / "coco/val2017.zip")
        with zipfile.ZipFile(sources / "coco/annotations_trainval2017.zip") as z:
            things = json.loads(z.read("annotations/instances_val2017.json"))
            said = json.loads(z.read("annotations/captions_val2017.json"))
        self.names = {c["id"]: c["name"] for c in things["categories"]}
        self.images = {i["id"]: i for i in things["images"]}
        self.things, self.captions = defaultdict(list), defaultdict(list)
        for t in things["annotations"]:
            self.things[t["image_id"]].append(t)
        for c in said["annotations"]:
            self.captions[c["image_id"]].append(" ".join(c["caption"].split()))
        ids = sorted(self.images)
        cut = len(ids) * 4 // 5
        self.sides = {"train": ids[:cut], "test": ids[cut:]}

    def open(self, image_id):
        return Image.open(io.BytesIO(self.zip.read("val2017/" + self.images[image_id]["file_name"]))).convert("RGB")

    def cutouts(self, side):
        """Things worth pasting: whole, single unbroken polygon, unoccluded by other objects, and big enough to recognise."""
        out = []
        # COCO labels lemon wedges as "orange", and isolated flat furniture slabs are often ambiguous.
        skip = {"orange", "dining table", "bed", "bench"}
        for image_id in self.sides[side]:
            image = self.images[image_id]
            ann = self.things[image_id]
            for t in ann:
                if self.names[t["category_id"]] in skip:
                    continue
                x, y, w, h = t["bbox"]
                whole = x > 6 and y > 6 and x + w < image["width"] - 6 and y + h < image["height"] - 6
                if t["iscrowd"] or not isinstance(t["segmentation"], list) or len(t["segmentation"]) != 1:
                    continue
                if not (whole and min(w, h) >= 64 and t["area"] >= 5000 and t["area"] >= 0.45 * w * h):
                    continue
                # Reject objects significantly overlapped by another annotation in the source photo (often half-occluded).
                occluded = False
                for o in ann:
                    if o["id"] == t["id"]:
                        continue
                    ox, oy, ow, oh = o["bbox"]
                    ix = max(0.0, min(x + w, ox + ow) - max(x, ox))
                    iy = max(0.0, min(y + h, oy + oh) - max(y, oy))
                    if (ix * iy) / max(1.0, w * h) > 0.05:
                        occluded = True
                        break
                if not occluded:
                    out.append(t)
        return out

    def cut(self, thing, longer):
        """A thing cut out along its outline and scaled so its longer side is `longer` pixels: the picture and its mask."""
        x, y, w, h = thing["bbox"]
        x0, y0, x1, y1 = math.floor(x), math.floor(y), math.ceil(x + w), math.ceil(y + h)
        photo = self.open(thing["image_id"]).crop((x0, y0, x1, y1))
        mask = Image.new("L", (photo.width * 4, photo.height * 4), 0)
        draw = ImageDraw.Draw(mask)
        for shape in thing["segmentation"]:
            if len(shape) >= 6:
                draw.polygon([((px - x0) * 4, (py - y0) * 4) for px, py in zip(shape[::2], shape[1::2])], fill=255)
        scale = longer / max(photo.size)
        size = (max(8, round(photo.width * scale)), max(8, round(photo.height * scale)))
        return photo.resize(size, Image.LANCZOS), mask.resize(size, Image.LANCZOS)


def photo_lesson(photos, side, cutouts, kind, first, rnd):
    """One lesson made of a photograph and things pasted into it. `first` is what is asked of the first picture:
    nothing, a click on the thing that then moves, or a description. Returns nothing if this draw did not work out."""
    image_id = rnd.choice(photos.sides[side])
    base = photos.open(image_id)
    # As it is, twice the size, or three times the size and cut to the shape of a screen: 1920 by 1056 at most.
    grow = rnd.choice([1, 2, 3])
    width, height = base.width // UNIT * UNIT, base.height // UNIT * UNIT
    if width < 480 or height < 352 or (first == "describe" and not photos.captions[image_id]):
        return None
    if grow == 3:
        height = 352
    left, top = (base.width - width) // 2, rnd.randint(0, base.height - height)
    base = base.crop((left, top, left + width, top + height))
    if grow > 1:
        base = base.resize((width * grow, height * grow), Image.LANCZOS)
        width, height = base.size
    cols = width // UNIT
    there = Counter(t["category_id"] for t in photos.things[image_id])

    # A thing of the photograph itself to ask for: the only one of its kind, whole, and big enough.
    own = None
    if kind == "untouched":
        fits = []
        for t in photos.things[image_id]:
            x, y, w, h = t["bbox"]
            box = [round((x - left) * grow), round((y - top) * grow), round((x - left + w) * grow) - 1, round((y - top + h) * grow) - 1]
            inside = box[0] >= 0 and box[1] >= 0 and box[2] < width and box[3] < height
            if there[t["category_id"]] == 1 and not t["iscrowd"] and inside and min(w, h) * grow >= 48 and w * h * grow * grow <= 0.4 * width * height:
                fits.append((photos.names[t["category_id"]], box))
        if not fits:
            return None
        own = rnd.choice(fits)

    now = base.copy()
    placed = []  # what has been pasted and is still there: name, box, picture, mask, which change put it there
    left_behind = []  # where things were taken from in the change being made

    def paste(name, picture, mask, change):
        for _ in range(40):
            x, y = rnd.randint(0, width - picture.width), rnd.randint(0, height - picture.height)
            box = [x, y, x + picture.width - 1, y + picture.height - 1]
            if all(apart(box, p["box"]) for p in placed) and (own is None or apart(box, own[1])) and all(apart(box, b) for b in left_behind):
                now.paste(picture, (x, y), mask)
                placed.append({"name": name, "box": box, "picture": picture, "mask": mask, "change": change})
                return True
        return False

    # Visually near-synonymous COCO categories that should not appear together in one lesson.
    confusable = [
        {"chair", "couch", "bench"},
        {"car", "truck", "bus"},
        {"cake", "donut"},
        {"cup", "bowl", "wine glass", "bottle"},
        {"cat", "dog"},
        {"sheep", "cow", "horse"},
        {"backpack", "handbag", "suitcase"},
    ]

    def conflicts(name, present):
        if name in present:
            return True
        return any(name in g and (present & g) for g in confusable)

    base_names = {photos.names[cid] for cid in there}

    def fresh(change):
        """Pastes one more thing, of a kind neither the photograph nor anything pasted has."""
        present = base_names | {p["name"] for p in placed}
        for _ in range(40):
            thing = rnd.choice(cutouts)
            name = photos.names[thing["category_id"]]
            if thing["image_id"] == image_id or conflicts(name, present):
                continue
            # Big enough to tell what it is: from an eighth to a half of the picture's shorter side.
            low, high = max(72, 0.15 * min(width, height)), 0.5 * min(width, height)
            longer = math.exp(rnd.uniform(math.log(low), math.log(high)))
            x, y, w, h = thing["bbox"]
            if not 0.3 <= longer / max(w, h) <= 3:
                continue
            picture, mask = photos.cut(thing, longer)
            # Not a sliver: its shorter side is at least a tenth of the picture's.
            if min(picture.size) < max(56, min(width, height) // 10):
                continue
            return paste(name, picture, mask, change)
        return False

    def lift(p):
        """Takes a pasted thing away: the photograph shows through again."""
        x0, y0, x1, y1 = p["box"]
        now.paste(base.crop((x0, y0, x1 + 1, y1 + 1)), (x0, y0))
        placed.remove(p)
        left_behind.append(p["box"])

    changes = rnd.choices([1, 2, 3], [0.6, 0.25, 0.15])[0]
    # The newest change brings two to four named things. One of them alone would give the place to click away.
    newest_things = rnd.choice([2, 3, 4])
    if kind == "older":
        changes = max(changes, 2)
    # A thing that is there from the start and moves in the last change.
    if first == "click" and not fresh(0):
        return None
    mover = placed[0] if first == "click" else None
    first_box = mover and list(mover["box"])
    pictures = [np.asarray(now).copy()]
    for change in range(1, changes + 1):
        left_behind.clear()
        last = change == changes
        if last and mover:
            lift(mover)
            if not paste(mover["name"], mover["picture"], mover["mask"], change):
                return None
        # A change before the last may also take away what an earlier one brought.
        elif not last and kind != "older" and rnd.random() < 0.2:
            gone = [p for p in placed if p is not mover]
            if gone:
                lift(rnd.choice(gone))
        count = newest_things - (1 if mover else 0) if last else rnd.choice([1, 2])
        for _ in range(count):
            if not fresh(change):
                return None
        pictures.append(np.asarray(now).copy())
    sent = [squares_changed(a, b) for a, b in zip(pictures, pictures[1:])]
    if any(len(s) == 0 or len(s) > MOST for s in sent):
        return None

    # What is asked at the end, and where the answer is.
    target = None
    if kind == "newest":
        pool = [p for p in placed if p["change"] == changes and (mover is None or p["name"] == mover["name"])]
        target = rnd.choice(pool)
        target = (target["name"], target["box"])
    elif kind == "older":
        pool = [p for p in placed if 0 < p["change"] < changes]
        if not pool:
            return None
        target = rnd.choice(pool)
        target = (target["name"], target["box"])
    elif kind == "untouched":
        target = own
    newest = set(sent[-1].tolist())
    brought = [p for p in placed if p["change"] == changes]
    if len(brought) != newest_things:
        return None
    if target:
        middle = ((target[1][1] + target[1][3]) // 2 // UNIT) * cols + (target[1][0] + target[1][2]) // 2 // UNIT
        if (middle in newest) != (kind == "newest"):
            return None
        asked = rnd.choice(AGAIN if mover else CLICK).format(x=target[0])
        expect = {"click": target[1]}
    else:
        asked, expect = rnd.choice(OPEN), {"speaks": ""}

    steps = [{"expect": "quiet"} for _ in pictures]
    task = ""
    if first == "click":
        task, steps[0]["expect"] = rnd.choice(CLICK).format(x=mover["name"]), {"click": first_box}
    elif first == "describe":
        task, steps[0]["expect"] = rnd.choice(DESCRIBE), {"speaks": rnd.choice(photos.captions[image_id])}
    about = {"asked": ask(steps, pictures, asked, expect, rnd), "from": "photo", "kind": kind, "first": first, "photo": image_id, "grown": grow, "size": [width, height], "sent": [len(s) for s in sent], "pasted": [p["name"] for p in placed], "target": target and target[0], "box": target and target[1], "newest": [p["box"] for p in brought], "blind": target and blind(sent[-1], cols, target[1])}
    return task, steps, pictures, about


# ---------------------------------------------------------------- real edits


def edits(sources):
    """MagicBrush's second and later edits: the photograph before, the photograph after, and what the editor was
    asked to do. Everything outside the edit is the same to the last pixel."""
    import pyarrow.parquet as pq

    out = []
    for path in sorted((sources / "magicbrush").glob("*.parquet")):
        for row in pq.ParquetFile(path).read().to_pylist():
            if row["turn_index"] >= 2:
                out.append(row)
    return out


def edit_lesson(row, kind, rnd):
    before = np.asarray(Image.open(io.BytesIO(row["source_img"]["bytes"])).convert("RGB"))
    after = np.asarray(Image.open(io.BytesIO(row["target_img"]["bytes"])).convert("RGB"))
    if before.shape != after.shape or before.shape[0] % UNIT or before.shape[1] % UNIT:
        return None
    sent = squares_changed(before, after)
    if len(sent) == 0 or len(sent) > MOST:
        return None
    cols = before.shape[1] // UNIT
    rows_hit, cols_hit = sent // cols, sent % cols
    box = [int(cols_hit.min()) * UNIT, int(rows_hit.min()) * UNIT, int(cols_hit.max() + 1) * UNIT - 1, int(rows_hit.max() + 1) * UNIT - 1]
    filled = len(sent) / ((rows_hit.max() - rows_hit.min() + 1) * (cols_hit.max() - cols_hit.min() + 1))
    middle = ((box[1] + box[3]) // 2 // UNIT) * cols + (box[0] + box[2]) // 2 // UNIT
    if kind == "point" and (filled < 0.6 or middle not in set(sent.tolist())):
        return None
    asked, expect = (rnd.choice(CHANGED), {"click": box}) if kind == "point" else (rnd.choice(OPEN), {"speaks": ""})
    steps, pictures = [{"expect": "quiet"}, {"expect": "quiet"}], [before, after]
    about = {"asked": ask(steps, pictures, asked, expect, rnd), "from": "edit", "kind": kind, "first": None, "photo": row["img_id"], "turn": row["turn_index"], "asked_of_the_editor": row["instruction"], "size": [before.shape[1], before.shape[0]], "sent": [len(sent)], "box": box if kind == "point" else None, "blind": blind(sent, cols, box) if kind == "point" else None}
    return "", steps, pictures, about


# ---------------------------------------------------------------- films

# Each film, and the stretch of it between the titles and the credits, in seconds.
FILMS = {"big_buck_bunny_1080p_h264.mov": (12.0, 480.0), "tears_of_steel_1080p.mov": (20.0, 580.0)}


def burst(path, at, frames=25):
    """A second of a film from `at`, as pictures cut to whole squares."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{at:.3f}", "-i", str(path), "-frames:v", str(frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    height = len(raw) // (1920 * 3 * frames)
    a = np.frombuffer(raw, np.uint8)[: frames * height * 1920 * 3].reshape(frames, height, 1920, 3)
    keep = height // UNIT * UNIT
    top = (height - keep) // 2
    return a[:, top : top + keep]


def film_lesson(sources, side, rnd):
    name = rnd.choice(list(FILMS))
    start, end = FILMS[name]
    split = start + (end - start) * 0.75
    at = rnd.uniform(start, split - 6) if side == "train" else rnd.uniform(split, end - 2)
    frames = burst(sources / "films" / name, at)
    if len(frames) < 25:
        return None
    gaps = sorted(rnd.sample([2, 6, 12, 24], rnd.choices([1, 2], [0.7, 0.3])[0]))
    pictures, sent = [frames[0].copy()], []
    for gap in gaps:
        # Compared with what the model has, and not with the frame before, as the engine compares.
        far = distance(pictures[-1], frames[gap])
        owed = np.flatnonzero(far.flatten() > GRAIN)
        if not 0.02 * far.size <= len(owed) <= min(MOST, 0.3 * far.size):
            return None
        after, cols = pictures[-1].copy(), far.shape[1]
        for s in owed:
            y, x = s // cols * UNIT, s % cols * UNIT
            after[y : y + UNIT, x : x + UNIT] = frames[gap][y : y + UNIT, x : x + UNIT]
        if not np.array_equal(squares_changed(pictures[-1], after), owed):
            return None
        pictures.append(after)
        sent.append(owed)
    steps = [{"expect": "quiet"} for _ in pictures]
    about = {"asked": ask(steps, pictures, rnd.choice(OPEN), {"speaks": ""}, rnd), "from": "film", "kind": "open", "first": None, "film": name, "at": round(at, 3), "frames_later": gaps, "size": [1920, pictures[0].shape[0]], "sent": [len(s) for s in sent], "box": None}
    return "", steps, pictures, about


# ---------------------------------------------------------------- putting it together


def sheet(folder, cases, abouts, most=48):
    """The last picture of some lessons, small: the squares given last outlined, the place to click boxed."""
    step = max(1, len(cases) // most)
    chosen = list(range(0, len(cases), step))[:most]
    across, w, h = 6, 480, 300
    out = Image.new("RGB", (across * w, math.ceil(len(chosen) / across) * h), "#202020")
    for n, i in enumerate(chosen):
        case, about = cases[i], abouts[i]
        names = list(dict.fromkeys(step["screen"] for step in case["steps"]))
        last = Image.open(folder / names[-1]).convert("RGB")
        before = np.asarray(Image.open(folder / names[-2]).convert("RGB"))
        draw = ImageDraw.Draw(last)
        cols = last.width // UNIT
        for s in squares_changed(before, np.asarray(last)):
            x, y = s % cols * UNIT, s // cols * UNIT
            draw.rectangle([x, y, x + UNIT - 1, y + UNIT - 1], outline="#00e0ff")
        if about["box"]:
            draw.rectangle(about["box"], outline="#ff2020", width=max(2, last.width // 300))
        scale = min(w / last.width, (h - 34) / last.height)
        small = last.resize((round(last.width * scale), round(last.height * scale)), Image.LANCZOS)
        x, y = n % across * w, n // across * h
        out.paste(small, (x, y + 34))
        text = ImageDraw.Draw(out)
        text.text((x + 4, y + 2), f"{case['name']}  sent {about['sent']}", fill="#ffffff")
        text.text((x + 4, y + 17), case["steps"][-1]["typed"][:76], fill="#ffd060")
    out.save(folder / "sheet.png")


def build(sources, out, side, wanted, seed, photos):
    rnd = random.Random(f"{seed}-{side}")
    folder = out / side
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    cutouts = photos.cutouts(side)
    rows = edits(sources)
    # Edited photographs are split by photograph, so that no test lesson shows a photograph training has seen.
    by_photo = sorted({r["img_id"] for r in rows})
    random.Random(f"{seed}-edits").shuffle(by_photo)
    test_photos = set(by_photo[: len(by_photo) // 4])
    rows = [r for r in rows if (r["img_id"] in test_photos) == (side == "test")]
    rnd.shuffle(rows)
    cases, abouts, tries = [], [], Counter()

    def keep(made, short):
        task, steps, pictures, about = made
        name = f"{side}-{len(cases):04d}-{short}"
        for i, (step, picture) in enumerate(zip(steps, pictures)):
            # A step on which the picture did not change names the picture of the step before.
            if i and picture is pictures[i - 1]:
                step["screen"] = steps[i - 1]["screen"]
                continue
            step["screen"] = f"{name}-{i}.png"
            Image.fromarray(picture).save(folder / step["screen"])
        cases.append({"name": name, "task": task, "steps": [{"screen": s["screen"], **{k: v for k, v in s.items() if k != "screen"}} for s in steps]})
        abouts.append({"name": name, **about})

    for kind, count in wanted.get("photo", {}).items():
        # One lesson in four asks something of the first picture too: a click on what then moves, or a description.
        firsts = [None] * count
        asked_first = round(count * (5 / 12))
        clicks = round(count * 0.25) if kind == "newest" else 0
        for i in range(asked_first):
            firsts[i] = "click" if i < clicks else "describe"
        rnd.shuffle(firsts)
        for first in firsts:
            while True:
                tries[f"photo {kind}"] += 1
                made = photo_lesson(photos, side, cutouts, kind, first, rnd)
                if made:
                    keep(made, f"photo-{kind}")
                    break
    for kind, count in wanted.get("edit", {}).items():
        made_now = 0
        while made_now < count:
            assert rows, f"{side}: not enough edited photographs for {count} lessons that {kind}"
            tries[f"edit {kind}"] += 1
            made = edit_lesson(rows.pop(), kind, rnd)
            if made:
                keep(made, f"edit-{kind}")
                made_now += 1
    for kind, count in wanted.get("film", {}).items():
        for _ in range(count):
            while True:
                tries[f"film {kind}"] += 1
                made = film_lesson(sources, side, rnd)
                if made:
                    keep(made, f"film-{kind}")
                    break
    order = list(range(len(cases)))
    rnd.shuffle(order)
    cases, abouts = [cases[i] for i in order], [abouts[i] for i in order]
    (folder / "cases.json").write_text(json.dumps(cases, indent=1))
    (folder / "about.json").write_text(json.dumps(abouts, indent=1))
    sheet(folder, cases, abouts)
    return cases, abouts, tries


def report(side, cases, abouts, tries):
    print(f"\n{side}: {len(cases)} lessons")
    for key, count in sorted(Counter((a["from"], a["kind"]) for a in abouts).items()):
        print(f"  {key[0]:<6} {key[1]:<10} {count:>4}   ({tries[' '.join(key)]} draws)")
    sent = sorted(a["sent"][-1] for a in abouts)
    print(f"  squares in the newest change: least {sent[0]}, middle {sent[len(sent) // 2]}, most {sent[-1]}")
    print(f"  pictures in a lesson: {dict(sorted(Counter(len(a['sent']) + 1 for a in abouts).items()))}")
    print(f"  asked of the first picture too: {sum(1 for a in abouts if a['first'])}; asked after the last change: {sum(1 for a in abouts if a['asked'] == 'after')}")
    print(f"  sizes: {dict(sorted(Counter('%dx%d' % tuple(a['size']) for a in abouts).most_common(6)))}")
    # Can the place to click be guessed without reading what is in the newest squares?
    for kind in ("newest", "older", "untouched", "point"):
        some = [a for a in abouts if a["kind"] == kind and a["box"]]
        if not some:
            continue
        share = sum((a["box"][2] - a["box"][0] + 1) * (a["box"][3] - a["box"][1] + 1) / (a["size"][0] * a["size"][1]) for a in some) / len(some)
        centre = sum(a["box"][0] <= a["size"][0] // 2 <= a["box"][2] and a["box"][1] <= a["size"][1] // 2 <= a["box"][3] for a in some) / len(some)
        print(f"  click, {kind:<9}: the box covers {share:.0%} of the picture; a click on the middle of the picture lands in {centre:.0%}, on the middle of a clump of the newest squares in {sum(a['blind'] for a in some) / len(some):.0%}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sources", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--small", action="store_true", help="a twentieth of the lessons, for trying it out")
    a = p.parse_args()
    photos = Photos(a.sources)
    for side, wanted in (("train", TRAIN), ("test", TEST)):
        if a.small:
            wanted = {source: {kind: max(1, count // 20) for kind, count in kinds.items()} for source, kinds in wanted.items()}
        report(side, *build(a.sources, a.out, side, wanted, a.seed, photos))


if __name__ == "__main__":
    main()
