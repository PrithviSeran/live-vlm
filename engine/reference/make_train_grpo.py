#!/usr/bin/env python3
"""Builds `engine/assets/train-real-grpo-v1/`: a 100%-real-screenshot, zero-synthetic-HTML
Verifiable GRPO dataset targeting the exact bottlenecks proven by `eval-real-v1` (`ScreenSpot-Pro`):
  - Real `Changed region 1` crop-local grounding (400 cases) — fixing Stock 13.3% / E5 16.7%
  - Real full-screen dense macOS/Desktop/Web clicks (320 cases) — fixing 48 px median miss error
  - Real 2-step `InfiGUI-R1` error-recovery traps (180 cases) — fixing closed-loop retry & verification

Sources (all public, ungated, 100% SHA-256 disjoint from `eval-real-v1` / `eval-v2` / `assets/cases`):
  1. `OS-Copilot/OS-Atlas-data` (`desktop_domain/macos_splited.json` + HTTP-Range reads from `macos_images.zip`)
  2. `agentsea/wave-ui-25k` (`desktop` + high-res `web` splits via datasets-server)
  3. `moondream/seeclick` (real 1920x1080 multi-element desktop/web screenshots via datasets-server)

Usage:
    engine/reference/.venv/bin/python engine/reference/make_train_grpo.py engine/assets/train-real-grpo-v1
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
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter

UNIT = 32
UA = {"User-Agent": "live-vlm-grpo-data/1.0"}
OSATLAS_BASE = "https://huggingface.co/datasets/OS-Copilot/OS-Atlas-data/resolve/main/desktop_domain"


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP Range requests (reads only central dir + selected zip entries)."""

    def __init__(self, url: str):
        self.url = url
        req = urllib.request.Request(url, method="HEAD", headers=UA)
        with urllib.request.urlopen(req, timeout=25) as r:
            self.length = int(r.headers["Content-Length"])
            # Follow redirect once so subsequent range reads hit the CDN directly
            self.direct_url = r.geturl()
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.length + offset
        self.pos = max(0, min(self.length, self.pos))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.length:
            return b""
        if size is None or size < 0:
            end = self.length - 1
        else:
            end = min(self.length - 1, self.pos + size - 1)
        if end < self.pos:
            return b""
        req = urllib.request.Request(
            self.direct_url,
            headers={**UA, "Range": f"bytes={self.pos}-{end}"},
        )
        with urllib.request.urlopen(req, timeout=45) as r:
            data = r.read()
        self.pos += len(data)
        return data

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def fetch_json(url: str, timeout: int = 35) -> Any:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def fetch_bytes(url: str, timeout: int = 35) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def pad_to_unit_rgb(im: Image.Image, target_w: int = 1280) -> tuple[Image.Image, float, float]:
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


def make_masked_pre(rgb: Image.Image, box: list[int], rng: random.Random) -> Image.Image:
    """Blurs/tints a tight UNIT=32 rectangle around `box` so revealing `rgb` produces `Changed region 1`."""
    w, h = rgb.size
    bcx, bcy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
    pad_w = rng.choice([128, 160, 224])
    pad_h = rng.choice([96, 128, 192])
    bw = min(w // 2, max(224, (box[2] - box[0]) + pad_w))
    bh = min(h // 2, max(160, (box[3] - box[1]) + pad_h))
    rx0 = max(0, ((bcx - bw // 2) // UNIT) * UNIT)
    ry0 = max(0, ((bcy - bh // 2) // UNIT) * UNIT)
    rx1 = min(w, ((rx0 + bw + UNIT - 1) // UNIT) * UNIT)
    ry1 = min(h, ((ry0 + bh + UNIT - 1) // UNIT) * UNIT)
    masked = rgb.copy()
    patch = masked.crop((rx0, ry0, rx1, ry1)).filter(ImageFilter.GaussianBlur(radius=14))
    tinted = Image.blend(patch, Image.new("RGB", patch.size, (28, 30, 36)), 0.55)
    masked.paste(tinted, (rx0, ry0))
    return masked


def _norm_instr(text: str) -> str:
    s = " ".join(text.strip().lower().split()).rstrip(".")
    if ":" in s:
        s = s.split(":", 1)[1].strip().rstrip(".")
    return s


def load_forbidden() -> tuple[set[str], set[str]]:
    hashes: set[str] = set()
    prompts: set[str] = set()
    for mf in ("engine/reference/eval-real-v1-manifest.json", "engine/reference/eval-v2-manifest.json"):
        p = Path(mf)
        if p.exists():
            d = json.loads(p.read_text())
            for k in ("image_sha256", "images", "image_pixels"):
                v = d.get(k)
                if isinstance(v, dict):
                    hashes.update(v.values())
            pr = d.get("prompts")
            if isinstance(pr, dict):
                prompts.update(v.strip().lower() for v in pr.values() if isinstance(v, str))
            elif isinstance(pr, list):
                for x in pr:
                    if isinstance(x, str):
                        prompts.add(x.strip().lower())
                        prompts.add(_norm_instr(x))
    for folder in ("engine/assets/eval-real-v1", "engine/assets/eval-v2", "engine/assets/cases"):
        d = Path(folder)
        if d.exists():
            for png in d.glob("*.png"):
                hashes.add(hashlib.sha256(png.read_bytes()).hexdigest())
            cj = d / "cases.json"
            if cj.exists():
                for c in json.loads(cj.read_text()):
                    if c.get("task"):
                        t = c["task"].strip()
                        prompts.add(t.lower())
                        prompts.add(_norm_instr(t))
                        prompts.add(hashlib.sha256(t.encode("utf-8")).hexdigest())
                    for s in c.get("steps", []):
                        if s.get("heard"):
                            h = s["heard"].strip()
                            prompts.add(h.lower())
                            prompts.add(_norm_instr(h))
                            prompts.add(hashlib.sha256(h.encode("utf-8")).hexdigest())
    return hashes, prompts


def make_displaced_miss_box(box: list[int], w: int, h: int, rng: random.Random) -> list[int]:
    """Constructs a genuinely offset near-miss click box (55..120 px away, strictly disjoint from `box`)
    for `grpo_real_recovery` step 0 so step 0 never leaks the ground-truth coordinates."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    bw, bh = max(12, x1 - x0), max(12, y1 - y0)
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)]
    rng.shuffle(dirs)
    for dx_s, dy_s in dirs:
        dist = rng.randint(55, 115)
        mx = cx + dx_s * (bw // 2 + dist)
        my = cy + dy_s * (bh // 2 + dist)
        if 16 <= mx <= w - 16 and 16 <= my <= h - 16:
            mb = [max(0, mx - 8), max(0, my - 8), min(w - 1, mx + 8), min(h - 1, my + 8)]
            if mb[2] < x0 or mb[0] > x1 or mb[3] < y0 or mb[1] > y1:
                return mb
    # Fallback: opposite quadrant far from target.
    mx = max(16, min(w - 16, cx + (90 if cx < w // 2 else -90)))
    my = max(16, min(h - 16, cy + (90 if cy < h // 2 else -90)))
    return [max(0, mx - 8), max(0, my - 8), min(w - 1, mx + 8), min(h - 1, my + 8)]


def make_case_from_sample(
    name: str,
    mode: str,
    source_tag: str,
    rgb: Image.Image,
    box: list[int],
    instr: str,
    out_dir: Path,
    rng: random.Random,
    forbid_hashes: set[str],
    forbid_prompts: set[str],
) -> dict[str, Any] | None:
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    h = hashlib.sha256(png_bytes).hexdigest()
    h_pix = hashlib.sha256(rgb.tobytes()).hexdigest()
    if h in forbid_hashes or h_pix in forbid_hashes:
        return None
    instr_clean = " ".join(instr.strip().split())
    if not (2 <= len(instr_clean) <= 120):
        return None
    if _norm_instr(instr_clean) in forbid_prompts:
        return None
    use_heard = (rng.random() < 0.5)
    if mode == "crop":
        prompt = f"Press escape to reveal the masked panel, then click the UI element for: {instr_clean}."
        if prompt.lower() in forbid_prompts or hashlib.sha256(prompt.encode("utf-8")).hexdigest() in forbid_prompts:
            return None
        pre = make_masked_pre(rgb, box, rng)
        pre_name = f"{name}-0.png"
        full_name = f"{name}-1.png"
        pre.save(out_dir / pre_name, format="PNG")
        (out_dir / full_name).write_bytes(png_bytes)
        s0: dict[str, Any] = {"screen": pre_name, "expect": {"key": "escape|esc"}}
        if use_heard:
            s0["heard"] = prompt
        return {
            "name": name,
            "axis": "grpo_real_crop",
            "tags": ["grpo", "real", "crop_local", source_tag],
            "task": "" if use_heard else prompt,
            "steps": [s0, {"screen": full_name, "expect": {"click": box}}],
        }
    prompt = f"Click the UI element for: {instr_clean}."
    if prompt.lower() in forbid_prompts or hashlib.sha256(prompt.encode("utf-8")).hexdigest() in forbid_prompts:
        return None
    full_name = f"{name}-0.png"
    (out_dir / full_name).write_bytes(png_bytes)
    if mode == "recovery":
        w, h_px = rgb.size
        miss_box = make_displaced_miss_box(box, w, h_px, rng)
        s0 = {
            "screen": full_name,
            "expect": {"click": miss_box},
            "refuse_action": "click missed the target slightly; screen unchanged — inspect carefully and retry",
        }
        if use_heard:
            s0["heard"] = prompt
        return {
            "name": name,
            "axis": "grpo_real_recovery",
            "tags": ["grpo", "real", "recovery", source_tag],
            "task": "" if use_heard else prompt,
            "steps": [s0, {"screen": full_name, "expect": {"click": box}}],
        }
    s0 = {"screen": full_name, "expect": {"click": box}}
    if use_heard:
        s0["heard"] = prompt
    return {
        "name": name,
        "axis": "grpo_real_full",
        "tags": ["grpo", "real", "full", source_tag],
        "task": "" if use_heard else prompt,
        "steps": [s0],
    }


def collect_osatlas_macos(
    n_crop: int, n_full: int, n_rec: int, out_dir: Path, rng: random.Random,
    forbid_hashes: set[str], forbid_prompts: set[str],
) -> list[dict[str, Any]]:
    print("Fetching OS-Atlas macOS metadata (6.5 MB)...", flush=True)
    meta = fetch_json(f"{OSATLAS_BASE}/macos_splited.json", timeout=60)
    rng.shuffle(meta)
    good_types = {"AXButton", "AXMenuItem", "AXMenuBarItem", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXTab", "AXTextField", "AXLink", "AXStaticText"}
    selected: list[tuple[str, str, list[float]]] = []
    need_total = n_crop + n_full + n_rec + 40
    for row in meta:
        if len(selected) >= need_total:
            break
        fn = row.get("img_filename")
        elems = row.get("elements") or []
        cands = []
        for el in elems:
            dt = el.get("data_type", "")
            ins = (el.get("instruction") or "").strip()
            bb = el.get("bbox")
            if not fn or not bb or len(bb) != 4:
                continue
            if dt and dt not in good_types:
                continue
            if not (2 <= len(ins) <= 60) or "\n" in ins or "," in ins and len(ins) > 35:
                continue
            x0, y0, x1, y1 = bb
            if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
                continue
            if (x1 - x0) < 0.008 or (y1 - y0) < 0.010 or (x1 - x0) > 0.35 or (y1 - y0) > 0.20:
                continue
            cands.append((ins, bb))
        if cands:
            ins, bb = rng.choice(cands)
            selected.append((fn, ins, bb))

    print(f"Opening OS-Atlas macos_images.zip via HTTP Range ({len(selected)} targets)...", flush=True)
    rf = HttpRangeFile(f"{OSATLAS_BASE}/macos_images.zip")
    zf = zipfile.ZipFile(rf)
    name_map = {Path(zname).name: zname for zname in zf.namelist() if zname.endswith((".png", ".jpg", ".jpeg"))}

    modes = ["crop"] * n_crop + ["full"] * n_full + ["recovery"] * n_rec
    rng.shuffle(modes)
    cases: list[dict[str, Any]] = []
    idx = 0
    for fn, ins, bb in selected:
        if idx >= len(modes):
            break
        zpath = name_map.get(Path(fn).name)
        if not zpath:
            continue
        try:
            raw = zf.read(zpath)
            with Image.open(io.BytesIO(raw)) as im:
                rgb, sx, sy = pad_to_unit_rgb(im, target_w=1280)
                ow, oh = im.size
        except Exception:
            continue
        w, h = rgb.size
        box = [
            max(0, min(w - 1, int(round(bb[0] * ow * sx)))),
            max(0, min(h - 1, int(round(bb[1] * oh * sy)))),
            max(1, min(w - 1, int(round(bb[2] * ow * sx)))),
            max(1, min(h - 1, int(round(bb[3] * oh * sy)))),
        ]
        if box[2] <= box[0] + 4 or box[3] <= box[1] + 4:
            continue
        c = make_case_from_sample(
            f"g_osatlas_mac_{idx:03d}", modes[idx], "osatlas_macos", rgb, box, ins, out_dir, rng, forbid_hashes, forbid_prompts
        )
        if c:
            cases.append(c)
            idx += 1
            if idx % 50 == 0 or idx == len(modes):
                print(f"  OS-Atlas macOS: {idx}/{len(modes)} cases", flush=True)
    return cases


def collect_waveui(
    n_crop: int, n_full: int, n_rec: int, out_dir: Path, rng: random.Random,
    forbid_hashes: set[str], forbid_prompts: set[str],
) -> list[dict[str, Any]]:
    need = n_crop + n_full + n_rec
    modes = ["crop"] * n_crop + ["full"] * n_full + ["recovery"] * n_rec
    rng.shuffle(modes)
    raw_rows: list[dict[str, Any]] = []

    # First grab desktop-platform rows from WaveUI via /filter
    print("Streaming WaveUI desktop + web rows...", flush=True)
    for offset in range(0, 300, 100):
        q = urllib.parse.urlencode({
            "dataset": "agentsea/wave-ui-25k", "config": "default", "split": "train",
            "where": '"platform"=\'desktop\'', "offset": offset, "length": 100,
        })
        try:
            res = fetch_json(f"https://datasets-server.huggingface.co/filter?{q}")
            for r in res.get("rows", []):
                raw_rows.append(r["row"])
        except Exception as e:
            print(f"  WaveUI desktop filter offset={offset} warn: {e}", flush=True)
            break

    # Supplement with fresh high-res web rows (offset >= 3000 so disjoint from fetch_real_gui.py)
    for offset in range(3000, 3500, 100):
        q = urllib.parse.urlencode({
            "dataset": "agentsea/wave-ui-25k", "config": "default", "split": "train",
            "offset": offset, "length": 100,
        })
        try:
            res = fetch_json(f"https://datasets-server.huggingface.co/rows?{q}")
            for r in res.get("rows", []):
                rw = r["row"]
                if rw.get("platform") in ("desktop", "web") and rw.get("language") == "English":
                    raw_rows.append(rw)
        except Exception as e:
            print(f"  WaveUI web offset={offset} warn: {e}", flush=True)

    rng.shuffle(raw_rows)
    valid_rows = []
    for rw in raw_rows:
        img = rw.get("image") or {}
        bb = rw.get("bbox")
        ins = (rw.get("instruction") or rw.get("name") or "").strip()
        if not img.get("src") or not bb or len(bb) != 4 or not (2 <= len(ins) <= 90):
            continue
        if img.get("width", 0) < 800 or img.get("height", 0) < 500:
            continue
        valid_rows.append((img["src"], bb, ins, rw.get("platform", "web")))

    def dl(item: tuple[str, list[float], str, str]) -> tuple[bytes | None, list[float], str, str]:
        try:
            return fetch_bytes(item[0], timeout=30), item[1], item[2], item[3]
        except Exception:
            return None, item[1], item[2], item[3]

    cases: list[dict[str, Any]] = []
    idx = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for data, bb, ins, plat in ex.map(dl, valid_rows[: need + 80]):
            if idx >= need:
                break
            if not data:
                continue
            try:
                with Image.open(io.BytesIO(data)) as im:
                    rgb, sx, sy = pad_to_unit_rgb(im, target_w=1280)
                    ow, oh = im.size
            except Exception:
                continue
            w, h = rgb.size
            # WaveUI bboxes are absolute pixels if max > 1.5, else normalized
            if max(bb) <= 1.5:
                box = [int(round(bb[0] * ow * sx)), int(round(bb[1] * oh * sy)), int(round(bb[2] * ow * sx)), int(round(bb[3] * oh * sy))]
            else:
                box = [int(round(bb[0] * sx)), int(round(bb[1] * sy)), int(round(bb[2] * sx)), int(round(bb[3] * sy))]
            box = [max(0, min(w - 1, box[0])), max(0, min(h - 1, box[1])), max(1, min(w - 1, box[2])), max(1, min(h - 1, box[3]))]
            if box[2] <= box[0] + 4 or box[3] <= box[1] + 4 or (box[2] - box[0]) > w * 0.45 or (box[3] - box[1]) > h * 0.45:
                continue
            c = make_case_from_sample(
                f"g_waveui_{idx:03d}", modes[idx], f"waveui_{plat}", rgb, box, ins, out_dir, rng, forbid_hashes, forbid_prompts
            )
            if c:
                cases.append(c)
                idx += 1
                if idx % 50 == 0 or idx == need:
                    print(f"  WaveUI: {idx}/{need} cases", flush=True)
    return cases


def collect_seeclick(
    n_crop: int, n_full: int, n_rec: int, out_dir: Path, rng: random.Random,
    forbid_hashes: set[str], forbid_prompts: set[str],
) -> list[dict[str, Any]]:
    need = n_crop + n_full + n_rec
    modes = ["crop"] * n_crop + ["full"] * n_full + ["recovery"] * n_rec
    rng.shuffle(modes)
    print("Streaming SeeClick real 1920x1080 desktop/web rows...", flush=True)
    raw_rows: list[dict[str, Any]] = []
    for offset in range(4000, 4400, 100):
        q = urllib.parse.urlencode({
            "dataset": "moondream/seeclick", "config": "default", "split": "train",
            "offset": offset, "length": 100,
        })
        try:
            res = fetch_json(f"https://datasets-server.huggingface.co/rows?{q}")
            for r in res.get("rows", []):
                raw_rows.append(r["row"])
        except Exception as e:
            print(f"  SeeClick offset={offset} warn: {e}", flush=True)

    rng.shuffle(raw_rows)
    valid_rows = []
    for rw in raw_rows:
        img = rw.get("image") or {}
        elems = rw.get("elements") or []
        if not img.get("src") or not elems:
            continue
        cands = []
        for el in elems:
            ins = (el.get("text") or "").strip()
            bb = el.get("bbox")
            if not bb or len(bb) != 4 or not (2 <= len(ins) <= 60):
                continue
            x0, y0, x1, y1 = bb
            if 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0 and (x1 - x0) >= 0.01 and (y1 - y0) >= 0.012 and (x1 - x0) <= 0.35:
                cands.append((ins, bb))
        if cands:
            ins, bb = rng.choice(cands)
            valid_rows.append((img["src"], bb, ins))

    def dl(item: tuple[str, list[float], str]) -> tuple[bytes | None, list[float], str]:
        try:
            return fetch_bytes(item[0], timeout=30), item[1], item[2]
        except Exception:
            return None, item[1], item[2]

    cases: list[dict[str, Any]] = []
    idx = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for data, bb, ins in ex.map(dl, valid_rows[: need + 80]):
            if idx >= need:
                break
            if not data:
                continue
            try:
                with Image.open(io.BytesIO(data)) as im:
                    rgb, sx, sy = pad_to_unit_rgb(im, target_w=1280)
                    ow, oh = im.size
            except Exception:
                continue
            w, h = rgb.size
            box = [
                max(0, min(w - 1, int(round(bb[0] * ow * sx)))),
                max(0, min(h - 1, int(round(bb[1] * oh * sy)))),
                max(1, min(w - 1, int(round(bb[2] * ow * sx)))),
                max(1, min(h - 1, int(round(bb[3] * oh * sy)))),
            ]
            if box[2] <= box[0] + 4 or box[3] <= box[1] + 4:
                continue
            c = make_case_from_sample(
                f"g_seeclick_{idx:03d}", modes[idx], "seeclick_web", rgb, box, ins, out_dir, rng, forbid_hashes, forbid_prompts
            )
            if c:
                cases.append(c)
                idx += 1
                if idx % 50 == 0 or idx == need:
                    print(f"  SeeClick: {idx}/{need} cases", flush=True)
    return cases


def main() -> int:
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "engine/assets/train-real-grpo-v1").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261228)
    forbid_hashes, forbid_prompts = load_forbidden()
    print(f"Loaded firewall: {len(forbid_hashes)} forbidden image SHA-256s, {len(forbid_prompts)} forbidden prompts", flush=True)

    # 400 OS-Atlas real macOS + 250 WaveUI real desktop/web + 250 SeeClick real 1920x1080 = 900 real GRPO cases
    cases = (
        collect_osatlas_macos(180, 140, 80, out_dir, rng, forbid_hashes, forbid_prompts)
        + collect_waveui(100, 100, 50, out_dir, rng, forbid_hashes, forbid_prompts)
        + collect_seeclick(120, 80, 50, out_dir, rng, forbid_hashes, forbid_prompts)
    )
    rng.shuffle(cases)
    (out_dir / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    total_steps = sum(len(c["steps"]) for c in cases)
    crop_n = sum(1 for c in cases if c["axis"] == "grpo_real_crop")
    full_n = sum(1 for c in cases if c["axis"] == "grpo_real_full")
    rec_n = sum(1 for c in cases if c["axis"] == "grpo_real_recovery")
    heard_n = sum(1 for c in cases if c["steps"][0].get("heard"))
    print(
        f"Done: {len(cases)} real GRPO cases ({total_steps} steps) -> {out_dir}\n"
        f"  crop={crop_n}, full={full_n}, recovery={rec_n}, heard={heard_n} ({100*heard_n/max(1,len(cases)):.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
