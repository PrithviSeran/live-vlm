#!/usr/bin/env python3
"""Builds Phase E8 Clean-Zoom + Full E6 Backbone + [silent] SFT dataset (`engine/assets/train-e8-clean`).

Fixes both failure causes diagnosed in Phase E7 (`106/220` vs `E6+Zoom` `114/220`):
  1. Preserves ~100% of E6's proven real grounding backbone (`694` real crops, `450` full-screen, `214` recovery,
     `150` active train-v2 anchors).
  2. Supervises ONLY the final click inside `Zoomed region 1/2` (`--only-last-axes "e8_real_zoom,e8_real_crop"`),
     completely eliminating noisy Step-0 random zoom-box gradients (`ce=0.502`), and includes `40` 2-zoom
     zoom-limit cases (`zoom1 -> zoom2 -> click(region=2)`) so the model obeys the engine's zoom-limit cue.
  3. Keeps the proven `50` single-step deduped `[silent]`-sentinel ambient/benign cases (`1/18 -> 11/18`).

Places `e8_real_zoom` FIRST (index 0 = 1-zoom, index 1 = 2-zoom, index 2 = 1-zoom) so `--values 3` verifies
bit-exact PyTorch vs Rust parity on both 1-zoom and 2-zoom `zoom_crops/*.png` before SFT begins.

Usage:
    python3 engine/reference/make_train_e8_clean.py engine/assets/train-e8-clean
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
E6_DIR = ROOT / "engine" / "assets" / "train-e6-real"
E7_DIR = ROOT / "engine" / "assets" / "train-e7-zoom"
FIREWALL_DIRS = [
    ROOT / "engine" / "assets" / "eval-real-v1",
    ROOT / "engine" / "assets" / "eval-v2",
    ROOT / "engine" / "assets" / "cases",
]
ESCAPE_PREFIX = "Press escape to reveal the masked panel, then "


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_rgb(path: Path) -> str:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        return hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode("ascii") + rgb.tobytes()).hexdigest()


def norm_text(s: str) -> str:
    t = s.strip()
    if t.startswith(ESCAPE_PREFIX):
        t = t[len(ESCAPE_PREFIX):]
    return " ".join(t.strip().lower().split())


def load_firewall() -> tuple[set[str], set[str]]:
    forbidden_imgs: set[str] = set()
    forbidden_prompts: set[str] = set()
    for d in FIREWALL_DIRS:
        if not d.exists():
            continue
        for png in d.rglob("*.png"):
            forbidden_imgs.add(sha256_file(png))
            forbidden_imgs.add(sha256_rgb(png))
        cj = d / "cases.json"
        if cj.is_file():
            for c in json.loads(cj.read_text()):
                if c.get("task"):
                    forbidden_prompts.add(norm_text(c["task"]))
                for st in c.get("steps", []):
                    for k in ("typed", "heard"):
                        if st.get(k):
                            forbidden_prompts.add(norm_text(st[k]))
    return forbidden_imgs, forbidden_prompts


def min_box_side_at_1280(box: list[int], w: int) -> float:
    sc = min(1.0, 1280.0 / max(1, w))
    return min(abs(box[2] - box[0]), abs(box[3] - box[1])) * sc


def sample_zoom_box_1000(
    box: list[int],
    w: int,
    h: int,
    rng: random.Random,
    span_lo: int,
    span_hi: int,
) -> list[int]:
    """Samples a realistic normalized zoom box `[zx0, zy0, zx1, zy1]` containing `box` at a randomized
    off-center position (`20%..80%` inside the box) so Step-1/Step-2 click supervision teaches genuine
    visual localization inside `Zoomed region 1/2`."""
    bx0, by0, bx1, by1 = box
    cx = (bx0 + bx1) / 2.0 * 1000.0 / max(1, w)
    cy = (by0 + by1) / 2.0 * 1000.0 / max(1, h)
    bw_n = max(10.0, (bx1 - bx0) * 1000.0 / max(1, w))
    bh_n = max(10.0, (by1 - by0) * 1000.0 / max(1, h))

    span_w = min(560, max(int(bw_n * 2.2), rng.randint(span_lo, span_hi)))
    span_h = min(560, max(int(bh_n * 2.2), rng.randint(span_lo, span_hi)))

    rel_x = rng.uniform(0.20, 0.80)
    rel_y = rng.uniform(0.20, 0.80)
    zx0 = int(round(cx - rel_x * span_w))
    zy0 = int(round(cy - rel_y * span_h))
    zx1 = zx0 + span_w
    zy1 = zy0 + span_h

    if zx0 < 0:
        zx1 -= zx0
        zx0 = 0
    if zx1 > 1000:
        zx0 -= zx1 - 1000
        zx1 = 1000
    if zy0 < 0:
        zy1 -= zy0
        zy0 = 0
    if zy1 > 1000:
        zy0 -= zy1 - 1000
        zy1 = 1000
    zx0, zy0 = max(0, zx0), max(0, zy0)
    zx1, zy1 = min(1000, max(zx0 + 160, zx1)), min(1000, max(zy0 + 160, zy1))

    t_x0 = int(bx0 * 1000.0 / max(1, w))
    t_y0 = int(by0 * 1000.0 / max(1, h))
    t_x1 = int(bx1 * 1000.0 / max(1, w))
    t_y1 = int(by1 * 1000.0 / max(1, h))
    zx0 = min(zx0, max(0, t_x0 - 12))
    zy0 = min(zy0, max(0, t_y0 - 12))
    zx1 = max(zx1, min(1000, t_x1 + 12))
    zy1 = max(zy1, min(1000, t_y1 + 12))
    if zx1 <= zx0:
        zx1 = min(1000, zx0 + 1)
    if zy1 <= zy0:
        zy1 = min(1000, zy0 + 1)
    return [int(zx0), int(zy0), int(zx1), int(zy1)]


def copy_png(src: Path, dst: Path) -> None:
    if not dst.exists():
        shutil.copy2(src, dst)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: make_train_e8_clean.py <out_dir>")
    out_dir = Path(sys.argv[1])
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(202608)
    forbidden_imgs, forbidden_prompts = load_firewall()
    print(f"Loaded airtight firewall: {len(forbidden_imgs)} forbidden image/pixel SHA-256s, {len(forbidden_prompts)} forbidden prompts")

    e6_cases = json.loads((E6_DIR / "cases.json").read_text())
    e7_cases = json.loads((E7_DIR / "cases.json").read_text())

    e6_crop = [c for c in e6_cases if c.get("axis") == "e6_real_crop"]
    e6_full = [c for c in e6_cases if c.get("axis") == "e6_real_full"]
    e6_rec = [c for c in e6_cases if c.get("axis") == "e6_real_recovery"]
    e6_v2 = [c for c in e6_cases if c.get("axis") == "e6_anchor_v2"]
    e7_sil = [c for c in e7_cases if c.get("axis") == "e7_silent_sentinel"]

    def check_firewall(case_obj: dict[str, Any], png_copies: list[tuple[Path, str]]) -> bool:
        for src, _ in png_copies:
            if sha256_file(src) in forbidden_imgs or sha256_rgb(src) in forbidden_imgs:
                return False
        if case_obj.get("task") and norm_text(case_obj["task"]) in forbidden_prompts:
            return False
        for st in case_obj["steps"]:
            for k in ("typed", "heard"):
                if st.get(k) and norm_text(st[k]) in forbidden_prompts:
                    return False
        return True

    def emit(bucket: list[dict[str, Any]], case_obj: dict[str, Any], png_copies: list[tuple[Path, str]]) -> bool:
        if not check_firewall(case_obj, png_copies):
            return False
        for src, dst_name in png_copies:
            copy_png(src, out_dir / dst_name)
        bucket.append(case_obj)
        return True

    # 1. Build 200 `e8_real_zoom` cases (160 1-zoom + 40 2-zoom zoom-limit) from the smallest real hitboxes
    #    in `e6_real_full` (multi-scale augmentation on already firewall-verified training screenshots; Step 0/1
    #    zoom boxes are SKIPPED during SFT via `--only-last-axes "e8_real_zoom,e8_real_crop"`!).
    zoom_candidates: list[dict[str, Any]] = []
    for c in e6_full:
        st = c["steps"][0]
        ex = st.get("expect")
        if not isinstance(ex, dict) or "click" not in ex:
            continue
        src_png = E6_DIR / st["screen"]
        with Image.open(src_png) as im:
            w, h = im.size
        box = ex["click"]
        prompt = st.get("heard") or c.get("task", "")
        if not prompt or norm_text(prompt) in forbidden_prompts:
            continue
        zoom_candidates.append({
            "tags": [t for t in c.get("tags", []) if t in ("osatlas_macos", "waveui")],
            "src_png": src_png,
            "w": w,
            "h": h,
            "box": box,
            "min_side_1280": min_box_side_at_1280(box, w),
            "prompt": prompt,
            "use_heard": bool(st.get("heard")),
        })

    zoom_candidates.sort(key=lambda x: x["min_side_1280"])
    chosen_zoom = zoom_candidates[:200]
    # Pick 40 evenly distributed (including index 1 so `--values 3` checks BOTH 1-zoom and 2-zoom parity!)
    two_zoom_indices = {1}
    extra_two = [i for i in range(3, len(chosen_zoom)) if i % 5 == 0][:39]
    two_zoom_indices.update(extra_two)

    zoom_cases: list[dict[str, Any]] = []
    for idx, item in enumerate(chosen_zoom):
        name = f"e8_zoom_{idx:03d}"
        png_name = f"{name}-0.png"
        is_two = idx in two_zoom_indices
        if is_two:
            z1 = sample_zoom_box_1000(item["box"], item["w"], item["h"], rng, 300, 440)
            z2 = sample_zoom_box_1000(item["box"], item["w"], item["h"], rng, 180, 280)
            step0: dict[str, Any] = {"screen": png_name, "expect": {"zoom": z1}}
            step1: dict[str, Any] = {"screen": png_name, "expect": {"zoom": z2}}
            step2: dict[str, Any] = {"screen": png_name, "expect": {"click": item["box"]}}
            if item["use_heard"]:
                step0["heard"] = item["prompt"]
                task = ""
            else:
                task = item["prompt"]
            steps = [step0, step1, step2]
            tags = ["e8", "real", "foveated_zoom", "two_zoom_limit"] + item["tags"]
        else:
            z1 = sample_zoom_box_1000(item["box"], item["w"], item["h"], rng, 180, 300)
            step0 = {"screen": png_name, "expect": {"zoom": z1}}
            step1 = {"screen": png_name, "expect": {"click": item["box"]}}
            if item["use_heard"]:
                step0["heard"] = item["prompt"]
                task = ""
            else:
                task = item["prompt"]
            steps = [step0, step1]
            tags = ["e8", "real", "foveated_zoom"] + item["tags"]
        emit(
            zoom_cases,
            {"name": name, "axis": "e8_real_zoom", "tags": tags, "task": task, "steps": steps},
            [(item["src_png"], png_name)],
        )

    # 2. Preserve 100% of E6 `e6_real_crop` (694 cases, `only_last_axes` -> 694 Step-1 real crop moments)
    crop_cases: list[dict[str, Any]] = []
    for idx, c in enumerate(e6_crop):
        name = f"e8_crop_{idx:03d}"
        png_copies = []
        steps = []
        for si, st in enumerate(c["steps"]):
            dst_png = f"{name}-{si}.png"
            png_copies.append((E6_DIR / st["screen"], dst_png))
            ns = dict(st)
            ns["screen"] = dst_png
            steps.append(ns)
        emit(
            crop_cases,
            {
                "name": name,
                "axis": "e8_real_crop",
                "tags": ["e8", "real", "crop_local"] + [t for t in c.get("tags", []) if t in ("osatlas_macos", "waveui")],
                "task": c.get("task", ""),
                "steps": steps,
            },
            png_copies,
        )

    # 3. Preserve 450 of E6's 474 `e6_real_full` cases (direct full-screen `region=0` clicks)
    full_src = list(e6_full)
    rng.shuffle(full_src)
    full_cases: list[dict[str, Any]] = []
    for idx, c in enumerate(full_src[:450]):
        name = f"e8_full_{idx:03d}"
        st = dict(c["steps"][0])
        dst_png = f"{name}-0.png"
        src_png = E6_DIR / st["screen"]
        st["screen"] = dst_png
        emit(
            full_cases,
            {
                "name": name,
                "axis": "e8_real_full",
                "tags": ["e8", "real", "full_screen"] + [t for t in c.get("tags", []) if t in ("osatlas_macos", "waveui")],
                "task": c.get("task", ""),
                "steps": [st],
            },
            [(src_png, dst_png)],
        )

    # 4. Preserve 100% of E6 `e6_real_recovery` (214 cases -> 214 recovery moments)
    rec_cases: list[dict[str, Any]] = []
    for idx, c in enumerate(e6_rec):
        name = f"e8_rec_{idx:03d}"
        png_copies = []
        steps = []
        src_map: dict[str, str] = {}
        for si, st in enumerate(c["steps"]):
            orig_s = st["screen"]
            if orig_s not in src_map:
                dst_png = f"{name}-{len(src_map)}.png"
                src_map[orig_s] = dst_png
                png_copies.append((E6_DIR / orig_s, dst_png))
            ns = dict(st)
            ns["screen"] = src_map[orig_s]
            steps.append(ns)
        emit(
            rec_cases,
            {
                "name": name,
                "axis": "e8_real_recovery",
                "tags": ["e8", "real", "recovery"] + [t for t in c.get("tags", []) if t in ("osatlas_macos", "waveui")],
                "task": c.get("task", ""),
                "steps": steps,
            },
            png_copies,
        )

    # 5. Preserve 100% of E6 `e6_anchor_v2` (150 active curated train-v2 anchors)
    anchor_cases: list[dict[str, Any]] = []
    for idx, c in enumerate(e6_v2):
        name = f"e8_v2_{idx:03d}"
        png_copies = []
        src_map = {}
        steps = []
        for st in c["steps"]:
            ns = dict(st)
            orig_s = st["screen"]
            if orig_s not in src_map:
                dst_png = f"{name}-{len(src_map)}.png"
                src_map[orig_s] = dst_png
                png_copies.append((E6_DIR / orig_s, dst_png))
            ns["screen"] = src_map[orig_s]
            if st.get("pre_frames"):
                new_pf = []
                for pf in st["pre_frames"]:
                    if pf not in src_map:
                        dst_pf = f"{name}-pf{len(src_map)}.png"
                        src_map[pf] = dst_pf
                        png_copies.append((E6_DIR / pf, dst_pf))
                    new_pf.append(src_map[pf])
                ns["pre_frames"] = new_pf
            steps.append(ns)
        emit(
            anchor_cases,
            {
                "name": name,
                "axis": "e8_anchor_v2",
                "tags": ["e8", "anchor_v2"] + [t for t in c.get("tags", []) if t != "e6"],
                "task": c.get("task", ""),
                "steps": steps,
            },
            png_copies,
        )

    # 6. Preserve 100% of E7's proven deduped single-step `[silent]`-sentinel cases (50 cases)
    silent_cases: list[dict[str, Any]] = []
    for idx, c in enumerate(e7_sil):
        name = f"e8_sil_{idx:03d}"
        st = dict(c["steps"][0])
        dst_png = f"{name}-0.png"
        src_png = E7_DIR / st["screen"]
        st["screen"] = dst_png
        emit(
            silent_cases,
            {
                "name": name,
                "axis": "e8_silent_sentinel",
                "tags": ["e8", "silent_sentinel"],
                "task": c.get("task", ""),
                "steps": [st],
            },
            [(src_png, dst_png)],
        )

    # Place `zoom_cases` FIRST so `--values 3` verifies both 1-zoom (idx 0, 2) and 2-zoom (idx 1) parity!
    all_cases = zoom_cases + crop_cases + full_cases + rec_cases + anchor_cases + silent_cases
    (out_dir / "cases.json").write_text(json.dumps(all_cases, indent=2) + "\n")

    n_two = sum(1 for c in zoom_cases if len(c["steps"]) == 3)
    total_steps = sum(len(c["steps"]) for c in all_cases)
    print(f"\nWrote {len(all_cases)} cases ({total_steps} raw steps) to {out_dir}")
    print(f"  e8_real_zoom:       {len(zoom_cases)} ({len(zoom_cases) - n_two} 1-zoom + {n_two} 2-zoom; ONLY final click supervised!)")
    print(f"  e8_real_crop:       {len(crop_cases)} (ONLY Step-1 real crop supervised!)")
    print(f"  e8_real_full:       {len(full_cases)}")
    print(f"  e8_real_recovery:   {len(rec_cases)} (refuse_action Step-0 skipped)")
    print(f"  e8_anchor_v2:       {len(anchor_cases)}")
    print(f"  e8_silent_sentinel: {len(silent_cases)}")


if __name__ == "__main__":
    main()
