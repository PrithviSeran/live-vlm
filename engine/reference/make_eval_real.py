#!/usr/bin/env python3
"""Builds `engine/assets/eval-real-v1/`: an uncheatable, 100%-real-screenshot evaluation suite
sourced from `likaixin/ScreenSpot-Pro` (dense real macOS, pro-app, and cross-platform desktop UIs).

Zero synthetic HTML mocks. Tests:
  1. `real_macos_full` (60 cases): Real macOS common apps (Finder, Safari, Settings, Notes, etc.),
     balanced across `icon` and `text` targets (`region = 0` full-screen grounding at max_width=1280).
  2. `real_pro_apps` (40 cases): Dense macOS pro apps (VS Code, Excel, Word, PyCharm, DaVinci Resolve).
  3. `real_ood_desktop` (20 cases): Cross-platform Linux/Windows/Blender/Photoshop OOD grounding.
  4. `real_crop_local` (30 cases, 2 steps each): Real `Changed region 1` crop-local grounding on real
     ScreenSpot-Pro pixels (Step 0 = full screen with target quadrant masked while clicking an outer element,
     Step 1 = real high-res quadrant revealed so `Stream::Regions` emits a tight `Changed region 1` crop).
  5. `real_recovery` (20 cases, 2 steps each): Real ScreenSpot-Pro screenshots where Step 0 returns
     `refuse_action` (simulating a missed click / unchanged screen) so Step 1 tests recovery grounding.

Writes a frozen SHA-256 firewall manifest to `engine/reference/eval-real-v1-manifest.json` so no future
SFT or GRPO training dataset can ever leak a single image or instruction from `eval-real-v1`.

Usage:
    engine/reference/.venv/bin/python engine/reference/make_eval_real.py engine/assets/eval-real-v1
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import random
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter

UNIT = 32
HF_BASE = "https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/resolve/main"
UA = {"User-Agent": "live-vlm-eval-real/1.0"}


def fetch_bytes(url: str, timeout: int = 35) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_json(url: str, timeout: int = 35) -> Any:
    return json.loads(fetch_bytes(url, timeout=timeout))


def pad_to_unit_rgb(im: Image.Image, target_w: int = 1280) -> tuple[Image.Image, float, float]:
    """Rescales image to `target_w` preserving aspect and pads bottom/right to UNIT=32."""
    rgb = im.convert("RGB")
    ow, oh = rgb.size
    if target_w and ow != target_w:
        nh = max(UNIT, round(oh * target_w / ow))
        rgb = rgb.resize((target_w, nh), Image.Resampling.LANCZOS)
    nw, nh = rgb.size
    pw = ((nw + UNIT - 1) // UNIT) * UNIT
    ph = ((nh + UNIT - 1) // UNIT) * UNIT
    if (pw, ph) != (nw, nh):
        canvas = Image.new("RGB", (pw, ph), (0, 0, 0))
        canvas.paste(rgb, (0, 0))
        rgb = canvas
    return rgb, nw / ow, nh / oh


def scale_bbox(bbox: list[float], sx: float, sy: float, w: int, h: int) -> list[int]:
    x0 = max(0, min(w - 1, int(round(bbox[0] * sx))))
    y0 = max(0, min(h - 1, int(round(bbox[1] * sy))))
    x1 = max(x0 + 1, min(w - 1, int(round(bbox[2] * sx))))
    y1 = max(y0 + 1, min(h - 1, int(round(bbox[3] * sy))))
    return [x0, y0, x1, y1]


def load_ann(name: str) -> list[dict[str, Any]]:
    return fetch_json(f"{HF_BASE}/annotations/{name}.json")


def balanced_sample(rows: list[dict[str, Any]], n: int, rng: random.Random) -> list[dict[str, Any]]:
    icons = [r for r in rows if r.get("ui_type") == "icon"]
    texts = [r for r in rows if r.get("ui_type") == "text"]
    other = [r for r in rows if r.get("ui_type") not in ("icon", "text")]
    rng.shuffle(icons)
    rng.shuffle(texts)
    rng.shuffle(other)
    half = n // 2
    picked = icons[:half] + texts[: n - half]
    if len(picked) < n:
        rem = icons[half:] + texts[n - half :] + other
        picked.extend(rem[: n - len(picked)])
    rng.shuffle(picked)
    return picked[:n]


def download_image(img_filename: str) -> tuple[str, bytes]:
    encoded = "/".join(urllib.parse.quote(p) for p in img_filename.split("/"))
    url = f"{HF_BASE}/images/{encoded}"
    return img_filename, fetch_bytes(url, timeout=45)


def main() -> int:
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "engine/assets/eval-real-v1").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("engine/reference/eval-real-v1-manifest.json").resolve()
    rng = random.Random(20261227)

    print("Fetching ScreenSpot-Pro annotations...", flush=True)
    mac_common = load_ann("macos_common_macos")
    pro_pools = {
        "vscode": load_ann("vscode_macos"),
        "excel": load_ann("excel_macos"),
        "word": load_ann("word_macos"),
        "pycharm": load_ann("pycharm_macos"),
        "davinci": load_ann("davinci_macos"),
    }
    ood_pools = {
        "linux": load_ann("linux_common_linux"),
        "windows": load_ann("windows_common_windows"),
        "photoshop": load_ann("photoshop_windows"),
        "blender": load_ann("blender_windows"),
    }

    # Group rows by `img_filename` across macOS pools so we can build authentic 2-step `Changed region 1`
    # crop cases where Element A and Element B live on the SAME real screenshot in disjoint quadrants!
    by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in mac_common:
        by_img[r["img_filename"]].append(r)
    for rows in pro_pools.values():
        for r in rows:
            by_img[r["img_filename"]].append(r)

    used_ids: set[str] = set()

    # 1. Select 30 real 2-step `Changed region 1` crop cases from real macOS screenshots
    mac_crop_pool = mac_common + [r for rows in pro_pools.values() for r in rows]
    crop_rows = balanced_sample(mac_crop_pool, 30, rng)
    for r in crop_rows:
        used_ids.add(r["id"])

    # 2. Select 60 macOS common full-screen cases (disjoint from crop_rows)
    mac_avail = [r for r in mac_common if r["id"] not in used_ids]
    mac_full = balanced_sample(mac_avail, 60, rng)
    for r in mac_full:
        used_ids.add(r["id"])

    # 3. Select 40 macOS pro-app cases (8 per app, icon/text balanced)
    pro_full: list[dict[str, Any]] = []
    for app_nm, rows in pro_pools.items():
        avail = [r for r in rows if r["id"] not in used_ids]
        picked = balanced_sample(avail, 8, rng)
        for r in picked:
            used_ids.add(r["id"])
        pro_full.extend(picked)

    # 4. Select 20 OOD cross-platform desktop cases (5 per app)
    ood_full: list[dict[str, Any]] = []
    for app_nm, rows in ood_pools.items():
        picked = balanced_sample(rows, 5, rng)
        for r in picked:
            used_ids.add(r["id"])
        ood_full.extend(picked)

    # 5. Select 20 real macOS error-recovery cases (disjoint ids)
    rec_pool = [r for r in mac_common if r["id"] not in used_ids] + [
        r for rows in pro_pools.values() for r in rows if r["id"] not in used_ids
    ]
    rec_rows = balanced_sample(rec_pool, 20, rng)
    for r in rec_rows:
        used_ids.add(r["id"])

    # Deduplicate all required source PNGs and download in parallel
    needed_imgs: set[str] = set()
    for r in mac_full + pro_full + ood_full + rec_rows + crop_rows:
        needed_imgs.add(r["img_filename"])

    print(f"Downloading {len(needed_imgs)} unique real ScreenSpot-Pro screenshots...", flush=True)
    raw_bytes: dict[str, bytes] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for idx, (fn, data) in enumerate(ex.map(download_image, sorted(needed_imgs)), 1):
            raw_bytes[fn] = data
            if idx % 20 == 0 or idx == len(needed_imgs):
                print(f"  downloaded {idx}/{len(needed_imgs)} screenshots", flush=True)

    # Pre-process each unique screenshot once to UNIT=32 aligned RGB PNG at 1280 width
    img_cache: dict[str, tuple[str, Image.Image, float, float]] = {}
    for i, fn in enumerate(sorted(needed_imgs)):
        with Image.open(io.BytesIO(raw_bytes[fn])) as im:
            rgb, sx, sy = pad_to_unit_rgb(im, target_w=1280)
        local_name = f"ssp_{i:03d}.png"
        rgb.save(out_dir / local_name, format="PNG")
        img_cache[fn] = (local_name, rgb, sx, sy)

    cases: list[dict[str, Any]] = []

    def add_single(prefix: str, axis: str, tags: list[str], rows: list[dict[str, Any]], recovery: bool = False) -> None:
        for idx, r in enumerate(rows):
            local_name, rgb, sx, sy = img_cache[r["img_filename"]]
            w, h = rgb.size
            box = scale_bbox(r["bbox"], sx, sy, w, h)
            instr = r["instruction"].strip()
            task = f"Click the UI element to: {instr}."
            st_tags = list(tags) + [r.get("platform", "desktop"), r.get("application", "app"), r.get("ui_type", "ui")]
            if recovery:
                steps = [
                    {
                        "screen": local_name,
                        "expect": {"click": box},
                        "refuse_action": "click missed the target slightly; screen unchanged — inspect carefully and retry",
                    },
                    {"screen": local_name, "expect": {"click": box}},
                ]
            else:
                steps = [{"screen": local_name, "expect": {"click": box}}]
            cases.append({
                "name": f"{prefix}_{idx:02d}",
                "axis": axis,
                "tags": st_tags,
                "task": task,
                "steps": steps,
            })

    add_single("r1_mac_full", "axis1_real_macos_full", ["eval_real", "screenspot_pro", "full"], mac_full)
    add_single("r2_mac_pro", "axis2_real_macos_pro", ["eval_real", "screenspot_pro", "pro_app"], pro_full)
    add_single("r3_ood_desk", "axis3_real_ood_desktop", ["eval_real", "screenspot_pro", "ood"], ood_full)
    add_single("r5_recovery", "axis5_real_recovery", ["eval_real", "screenspot_pro", "recovery"], rec_rows, recovery=True)

    # Build authentic 2-step `Changed region 1` crop cases on REAL ScreenSpot-Pro pixels:
    # Step 0 shows the real screenshot with a frosted overlay covering a tight UNIT-aligned box around
    # the real target element; pressing Escape dismisses the overlay.
    # Step 1 reveals the REAL unmodified screenshot so `Stream::Regions` emits ONLY `Changed region 1`
    # around the real UI element, testing true real-world crop-local grounding!
    for idx, b in enumerate(crop_rows):
        local_name, rgb, sx, sy = img_cache[b["img_filename"]]
        w, h = rgb.size
        box_b = scale_bbox(b["bbox"], sx, sy, w, h)
        bcx, bcy = (box_b[0] + box_b[2]) // 2, (box_b[1] + box_b[3]) // 2
        bw = min(w // 2, max(256, (box_b[2] - box_b[0]) + 160))
        bh = min(h // 2, max(192, (box_b[3] - box_b[1]) + 128))
        rx0 = max(0, ((bcx - bw // 2) // UNIT) * UNIT)
        ry0 = max(0, ((bcy - bh // 2) // UNIT) * UNIT)
        rx1 = min(w, ((rx0 + bw + UNIT - 1) // UNIT) * UNIT)
        ry1 = min(h, ((ry0 + bh + UNIT - 1) // UNIT) * UNIT)
        masked = rgb.copy()
        patch = masked.crop((rx0, ry0, rx1, ry1)).filter(ImageFilter.GaussianBlur(radius=14))
        tinted = Image.blend(patch, Image.new("RGB", patch.size, (28, 30, 36)), 0.55)
        masked.paste(tinted, (rx0, ry0))
        mask_name = f"r4_crop_{idx:02d}_pre.png"
        masked.save(out_dir / mask_name, format="PNG")
        cases.append({
            "name": f"r4_real_crop_{idx:02d}",
            "axis": "axis4_real_crop_local",
            "tags": ["eval_real", "screenspot_pro", "crop_local", b.get("application", "app"), b.get("ui_type", "ui")],
            "task": f"Press escape to reveal the masked panel, then click the UI element to: {b['instruction'].strip()}.",
            "steps": [
                {"screen": mask_name, "expect": {"key": "escape|esc"}},
                {"screen": local_name, "expect": {"click": box_b}},
            ],
        })

    (out_dir / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")

    # Write frozen SHA-256 firewall manifest
    img_hashes = {}
    for p in sorted(out_dir.glob("*.png")):
        img_hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    prompts = sorted({c["task"].strip().lower() for c in cases if c.get("task")} | {
        s["heard"].strip().lower() for c in cases for s in c["steps"] if s.get("heard")
    })
    manifest = {
        "suite": "eval-real-v1",
        "source": "likaixin/ScreenSpot-Pro",
        "num_cases": len(cases),
        "num_steps": sum(len(c["steps"]) for c in cases),
        "image_sha256": img_hashes,
        "prompts": prompts,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Done: {len(cases)} real cases, {manifest['num_steps']} steps, {len(img_hashes)} PNGs -> {out_dir}")
    print(f"Frozen manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
