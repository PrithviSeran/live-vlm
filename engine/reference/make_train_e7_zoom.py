#!/usr/bin/env python3
"""Builds Phase E7 Foveated-Zoom + [silent]-Sentinel SFT dataset (`engine/assets/train-e7-zoom`).

Fast, deterministic, zero-network builder reusing verified real OS-Atlas macOS + WaveUI screenshots from
`engine/assets/train-e6-real` and non-`real_gui` anchors (active + single-step ambient `[silent]` sentinel) from
`engine/assets/train-v2`, enforcing an airtight SHA-256 + RGB pixel + prompt firewall against all eval suites.

Budget-calibrated to ~1,670 supervised moments (~50 min total on H200 including build/export/eval gates):
  - e7_real_zoom (placed FIRST so `--values 3` verifies zoom_crops/*.png parity!): 450 cases (900 steps)
  - e7_real_full: 240 cases (240 steps)
  - e7_real_crop (40 cases, 80 steps) + e7_real_crop_last (140 cases, 140 step-1 moments)
  - e7_real_recovery: 100 cases (100 recovery moments)
  - e7_anchor_v2: 110 active curated train-v2 anchors (~160 moments)
  - e7_silent_sentinel: 50 single-step non-overlapping ambient/benign `[silent]` cases (50 moments)

Usage:
    engine/reference/.venv/bin/python engine/reference/make_train_e7_zoom.py engine/assets/train-e7-zoom
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
E6_DIR = ROOT / "engine" / "assets" / "train-e6-real"
V2_DIR = ROOT / "engine" / "assets" / "train-v2"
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


def sample_zoom_box_1000(box: list[int], w: int, h: int, rng: random.Random) -> list[int]:
    """Builds a realistic 220..360 normalized-unit zoom box containing `box` at a randomized off-center offset
    (22%..78% inside the box) so SFT teaches true visual localization inside `Zoomed region 1` rather than
    center-memorizing `[500, 500]`."""
    bx0, by0, bx1, by1 = box
    cx = (bx0 + bx1) / 2.0 * 1000.0 / max(1, w)
    cy = (by0 + by1) / 2.0 * 1000.0 / max(1, h)
    bw_n = max(10.0, (bx1 - bx0) * 1000.0 / max(1, w))
    bh_n = max(10.0, (by1 - by0) * 1000.0 / max(1, h))

    span_w = min(520, max(int(bw_n * 2.4), rng.randint(220, 360)))
    span_h = min(520, max(int(bh_n * 2.4), rng.randint(220, 360)))

    rel_x = rng.uniform(0.22, 0.78)
    rel_y = rng.uniform(0.22, 0.78)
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


def strip_e6_v2_prefix(name: str) -> str:
    return re.sub(r"^e6_v2_\d+_", "", name)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: make_train_e7_zoom.py <out_dir>")
    out_dir = Path(sys.argv[1])
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(202607)
    forbidden_imgs, forbidden_prompts = load_firewall()
    print(f"Loaded airtight firewall: {len(forbidden_imgs)} forbidden image/pixel SHA-256s, {len(forbidden_prompts)} forbidden prompts")

    e6_cases = json.loads((E6_DIR / "cases.json").read_text())
    v2_cases = json.loads((V2_DIR / "cases.json").read_text())

    real_crop_src: list[dict[str, Any]] = []
    real_full_src: list[dict[str, Any]] = []
    real_rec_src: list[dict[str, Any]] = []
    e6_anchor_src: list[dict[str, Any]] = []

    for c in e6_cases:
        ax = c.get("axis", "")
        if ax == "e6_real_crop":
            real_crop_src.append(c)
        elif ax == "e6_real_full":
            real_full_src.append(c)
        elif ax == "e6_real_recovery":
            real_rec_src.append(c)
        elif ax == "e6_anchor_v2":
            e6_anchor_src.append(c)

    rng.shuffle(real_crop_src)
    kept_crop = real_crop_src[:180]
    leftover_crop = real_crop_src[180:]

    rng.shuffle(real_rec_src)
    kept_rec = real_rec_src[:100]

    seen_img_hashes: set[str] = set()
    # Reserve RGB hashes of kept_crop and kept_rec first so single_pool stays 100% disjoint!
    for c in kept_crop:
        for st in c["steps"]:
            seen_img_hashes.add(sha256_rgb(E6_DIR / st["screen"]))
    for c in kept_rec:
        seen_img_hashes.add(sha256_rgb(E6_DIR / c["steps"][0]["screen"]))

    def check_case_firewall(case_obj: dict[str, Any], png_copies: list[tuple[Path, str]]) -> bool:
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
        if not check_case_firewall(case_obj, png_copies):
            return False
        for src, dst_name in png_copies:
            copy_png(src, out_dir / dst_name)
        bucket.append(case_obj)
        return True

    # Build single-target pool from e6_real_full + leftover_crop (fixing Critical #1: fallback to steps[0]["heard"]!)
    single_pool: list[dict[str, Any]] = []

    def try_extract_real_single(c: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        st = c["steps"][step_idx]
        ex = st.get("expect")
        if not isinstance(ex, dict) or "click" not in ex:
            return None
        src_png = E6_DIR / st["screen"]
        fh, rh = sha256_file(src_png), sha256_rgb(src_png)
        if fh in forbidden_imgs or rh in forbidden_imgs or rh in seen_img_hashes:
            return None
        with Image.open(src_png) as im:
            w, h = im.size
        box = ex["click"]
        raw_heard = st.get("heard") or (c["steps"][0].get("heard") if step_idx > 0 else None)
        raw_task = c.get("task", "")
        prompt_text = raw_heard or raw_task
        if prompt_text.startswith(ESCAPE_PREFIX):
            prompt_text = prompt_text[len(ESCAPE_PREFIX):]
            if prompt_text:
                prompt_text = prompt_text[0].upper() + prompt_text[1:]
        if not prompt_text or norm_text(prompt_text) in forbidden_prompts:
            return None
        seen_img_hashes.add(rh)
        return {
            "tags": [t for t in c.get("tags", []) if t in ("osatlas_macos", "waveui")],
            "src_png": src_png,
            "w": w,
            "h": h,
            "box": box,
            "min_side_1280": min_box_side_at_1280(box, w),
            "prompt": prompt_text,
            "use_heard": bool(raw_heard) or (rng.random() < 0.5),
        }

    for c in real_full_src:
        item = try_extract_real_single(c, 0)
        if item is not None:
            single_pool.append(item)
    for c in leftover_crop:
        item = try_extract_real_single(c, 1)
        if item is not None:
            single_pool.append(item)

    # Sort ascending by min_side_1280: smallest 450 -> e7_real_zoom; largest 240 -> e7_real_full.
    single_pool.sort(key=lambda x: x["min_side_1280"])
    zoom_items = single_pool[:450]
    full_items = single_pool[450:]
    rng.shuffle(zoom_items)
    rng.shuffle(full_items)
    full_items = full_items[:240]

    # 1. e7_real_zoom FIRST in cases.json so `real export --values 3` directly tests zoom_crops/*.png parity!
    zoom_bucket: list[dict[str, Any]] = []
    for it in zoom_items:
        cname = f"e7_zoom_{len(zoom_bucket):03d}"
        s_name = f"{cname}-0.png"
        zbox = sample_zoom_box_1000(it["box"], it["w"], it["h"], rng)
        step0: dict[str, Any] = {"screen": s_name, "expect": {"zoom": zbox}}
        task = ""
        if it["use_heard"]:
            step0["heard"] = it["prompt"]
        else:
            task = it["prompt"]
        step1: dict[str, Any] = {"screen": s_name, "expect": {"click": it["box"]}}
        new_c = {
            "name": cname,
            "axis": "e7_real_zoom",
            "tags": ["e7", "real", "foveated_zoom"] + it["tags"],
            "task": task,
            "steps": [step0, step1],
        }
        emit(zoom_bucket, new_c, [(it["src_png"], s_name)])

    # 2. e7_real_full (240 cases)
    full_bucket: list[dict[str, Any]] = []
    for it in full_items:
        cname = f"e7_full_{len(full_bucket):03d}"
        s_name = f"{cname}-0.png"
        step0 = {"screen": s_name, "expect": {"click": it["box"]}}
        task = ""
        if it["use_heard"]:
            step0["heard"] = it["prompt"]
        else:
            task = it["prompt"]
        new_c = {
            "name": cname,
            "axis": "e7_real_full",
            "tags": ["e7", "real", "full"] + it["tags"],
            "task": task,
            "steps": [step0],
        }
        emit(full_bucket, new_c, [(it["src_png"], s_name)])

    # 3. e7_real_crop (40 full-supervised + 140 step-1-only = 180 cases)
    crop_bucket: list[dict[str, Any]] = []
    crop_full_n = 0
    crop_last_n = 0
    for c in kept_crop:
        st0, st1 = c["steps"][0], c["steps"][1]
        p0, p1 = E6_DIR / st0["screen"], E6_DIR / st1["screen"]
        keep_step0 = crop_full_n < 40
        ax = "e7_real_crop" if keep_step0 else "e7_real_crop_last"
        cname = f"e7_crop_{len(crop_bucket):03d}"
        s0_name, s1_name = f"{cname}-0.png", f"{cname}-1.png"
        new_c = {
            "name": cname,
            "axis": ax,
            "tags": ["e7", "real", "crop_local"] + [t for t in c.get("tags", []) if t in ("osatlas_macos", "waveui")],
            "task": c.get("task", ""),
            "steps": [
                {k: (s0_name if k == "screen" else v) for k, v in st0.items()},
                {k: (s1_name if k == "screen" else v) for k, v in st1.items()},
            ],
        }
        if emit(crop_bucket, new_c, [(p0, s0_name), (p1, s1_name)]):
            if keep_step0:
                crop_full_n += 1
            else:
                crop_last_n += 1

    # 4. e7_real_recovery (100 cases)
    rec_bucket: list[dict[str, Any]] = []
    for c in kept_rec:
        st0, st1 = c["steps"][0], c["steps"][1]
        p0 = E6_DIR / st0["screen"]
        cname = f"e7_rec_{len(rec_bucket):03d}"
        s0_name = f"{cname}-0.png"
        new_c = {
            "name": cname,
            "axis": "e7_real_recovery",
            "tags": ["e7", "real", "recovery"] + [t for t in c.get("tags", []) if t in ("osatlas_macos", "waveui")],
            "task": c.get("task", ""),
            "steps": [
                {k: (s0_name if k == "screen" else v) for k, v in st0.items()},
                {k: (s0_name if k == "screen" else v) for k, v in st1.items()},
            ],
        }
        emit(rec_bucket, new_c, [(p0, s0_name)])

    # 5. e7_anchor_v2: 110 active curated non-real_gui anchors from e6_anchor_v2 (strictly deduping base v2 names!)
    rng.shuffle(e6_anchor_src)
    anchor_bucket: list[dict[str, Any]] = []
    used_v2_base_names: set[str] = set()
    for c in e6_anchor_src:
        if len(anchor_bucket) >= 110:
            break
        copies: list[tuple[Path, str]] = []
        new_steps = []
        ok = True
        for st in c["steps"]:
            nst = dict(st)
            src_s = E6_DIR / st["screen"]
            if not src_s.is_file():
                ok = False
                break
            dst_s = f"v2_{st['screen']}"
            nst["screen"] = dst_s
            copies.append((src_s, dst_s))
            if st.get("pre_frames"):
                npf = []
                for pf in st["pre_frames"]:
                    src_pf = E6_DIR / pf
                    if not src_pf.is_file():
                        ok = False
                        break
                    dst_pf = f"v2_{pf}"
                    npf.append(dst_pf)
                    copies.append((src_pf, dst_pf))
                nst["pre_frames"] = npf
            if not ok:
                break
            new_steps.append(nst)
        if not ok:
            continue
        cname = f"e7_v2_{len(anchor_bucket):03d}"
        new_c = {
            "name": cname,
            "axis": "e7_anchor_v2",
            "tags": ["e7", "anchor_v2"] + [t for t in c.get("tags", []) if t != "e6"],
            "task": c.get("task", ""),
            "steps": new_steps,
        }
        if emit(anchor_bucket, new_c, copies):
            used_v2_base_names.add(strip_e6_v2_prefix(c["name"]))

    # 6. e7_silent_sentinel: 50 SINGLE-STEP non-overlapping ambient/benign `[silent]` cases from train-v2.
    #    Using only single-step (Step 0) quiet examples avoids conflicting labels with e7_anchor_v2 AND guarantees
    #    no subsequent step ever sees an un-rewound `[silent]` turn in KV history during `real export`!
    v2_quiet_pool = [
        c for c in v2_cases
        if "real_gui" not in c.get("tags", [])
        and c["name"] not in used_v2_base_names
        and c.get("steps")
        and c["steps"][0].get("expect") == "quiet"
    ]
    rng.shuffle(v2_quiet_pool)
    silent_bucket: list[dict[str, Any]] = []
    for c in v2_quiet_pool:
        if len(silent_bucket) >= 50:
            break
        st0 = dict(c["steps"][0])
        src_s = V2_DIR / st0["screen"]
        if not src_s.is_file():
            continue
        dst_s = f"sil_{c['name']}_{st0['screen']}"
        copies = [(src_s, dst_s)]
        st0["screen"] = dst_s
        if st0.get("pre_frames"):
            npf = []
            ok = True
            for pf in st0["pre_frames"]:
                src_pf = V2_DIR / pf
                if not src_pf.is_file():
                    ok = False
                    break
                dst_pf = f"sil_{c['name']}_{pf}"
                npf.append(dst_pf)
                copies.append((src_pf, dst_pf))
            if not ok:
                continue
            st0["pre_frames"] = npf
        st0["expect"] = {"speaks": "[silent]"}
        cname = f"e7_sil_{len(silent_bucket):03d}"
        new_c = {
            "name": cname,
            "axis": "e7_silent_sentinel",
            "tags": ["e7", "silent_sentinel"] + [t for t in c.get("tags", []) if t != "train"],
            "task": c.get("task", ""),
            "steps": [st0],
        }
        emit(silent_bucket, new_c, copies)

    final_cases = zoom_bucket + full_bucket + crop_bucket + rec_bucket + anchor_bucket + silent_bucket

    assert len(zoom_bucket) == 450, f"e7_real_zoom under-yielded: {len(zoom_bucket)} != 450"
    assert len(full_bucket) >= 220, f"e7_real_full under-yielded: {len(full_bucket)} < 220"
    assert crop_full_n == 40 and crop_last_n >= 130, f"e7_real_crop under-yielded: {crop_full_n}/{crop_last_n}"
    assert len(rec_bucket) >= 95, f"e7_real_recovery under-yielded: {len(rec_bucket)} < 95"
    assert len(anchor_bucket) >= 100, f"e7_anchor_v2 under-yielded: {len(anchor_bucket)} < 100"
    assert len(silent_bucket) >= 45, f"e7_silent_sentinel under-yielded: {len(silent_bucket)} < 45"

    (out_dir / "cases.json").write_text(json.dumps(final_cases, indent=2))
    by_ax: dict[str, tuple[int, int]] = {}
    for c in final_cases:
        ax = c["axis"]
        cc, sc = by_ax.get(ax, (0, 0))
        by_ax[ax] = (cc + 1, sc + len(c["steps"]))
    tot_steps = sum(len(c["steps"]) for c in final_cases)
    print(f"Done: {len(final_cases)} cases ({tot_steps} total steps) -> {out_dir}")
    for ax, (cc, sc) in sorted(by_ax.items()):
        print(f"  {ax:24s} {cc:4d} cases ({sc:4d} steps)")


if __name__ == "__main__":
    main()
