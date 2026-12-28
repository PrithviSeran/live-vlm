#!/usr/bin/env python3
"""Build `engine/assets/train-e6-real/`: ~1,550-case Real-Data SFT suite (`90%` 100%-real desktop/macOS + `10%` train-v2 anchors).

Reuses deduplicated verified real cases from `engine/assets/train-real-grpo-v1/` (zero re-download!) and
extends them with:
  - Additional disjoint real OS-Atlas macOS screenshots via HTTP Range (`macos_images.zip`) -> ~900 total macOS
  - Additional disjoint real WaveUI desktop/web screenshots (deduplicated by URL + pixel hash) -> ~500 total WaveUI
  - +150 curated active non-`real_gui` replay anchors from `engine/assets/train-v2/` (multi-turn, Visual QA, safety, canvas)

Real task mix (~1,400 real cases):
  - ~50% real 2-step `Changed region 1` crop-local clicks (`e6_real_crop`)
  - ~35% real full-screen dense UI clicks (`e6_real_full`)
  - ~15% real 2-step disjoint near-miss error-recovery (`e6_real_recovery`)
  - 50% spoken `Heard:` / 50% typed `task`

Enforces an airtight PNG SHA-256 + RGB pixel SHA-256 + normalized-instruction firewall against `eval-real-v1`,
`eval-v2`, and `engine/assets/cases`, plus zero duplicate training screenshots across all sources.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import os
import random
import shutil
import sys
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_train_grpo as mtg  # noqa: E402


def load_airtight_firewall() -> tuple[set[str], set[str]]:
    """Loads file SHA-256s, RGB pixel SHA-256s, and normalized prompts/instructions for ALL eval suites."""
    hashes, prompts = mtg.load_forbidden()
    for folder in ("engine/assets/eval-real-v1", "engine/assets/eval-v2", "engine/assets/cases"):
        d = Path(folder)
        if not d.exists():
            continue
        for png in d.glob("*.png"):
            b = png.read_bytes()
            hashes.add(hashlib.sha256(b).hexdigest())
            try:
                with Image.open(io.BytesIO(b)) as im:
                    hashes.add(hashlib.sha256(im.convert("RGB").tobytes()).hexdigest())
            except Exception:
                pass
    return hashes, prompts


def prompt_is_forbidden(case: dict[str, Any], forbid_prompts: set[str]) -> bool:
    texts = []
    if case.get("task"):
        texts.append(case["task"].strip())
    for s in case.get("steps", []):
        if s.get("heard"):
            texts.append(s["heard"].strip())
    for t in texts:
        if (
            t.lower() in forbid_prompts
            or mtg._norm_instr(t) in forbid_prompts
            or hashlib.sha256(t.encode("utf-8")).hexdigest() in forbid_prompts
        ):
            return True
    return False


def reuse_existing_grpo(
    src_dir: Path,
    out_dir: Path,
    forbid_hashes: set[str],
    forbid_prompts: set[str],
    seen_img_hashes: set[str],
) -> list[dict[str, Any]]:
    """Reuses verified, deduplicated real cases from `train-real-grpo-v1` (renaming axes to `e6_real_*`)."""
    if not (src_dir / "cases.json").exists():
        return []
    raw = json.loads((src_dir / "cases.json").read_text())
    axis_map = {
        "grpo_real_crop": "e6_real_crop",
        "grpo_real_full": "e6_real_full",
        "grpo_real_recovery": "e6_real_recovery",
    }
    reused: list[dict[str, Any]] = []
    skipped_dup = 0
    for c in raw:
        if prompt_is_forbidden(c, forbid_prompts):
            continue
        screens = sorted({s["screen"] for s in c["steps"]})
        final_screen = c["steps"][-1]["screen"]
        ok = True
        local_hashes: dict[str, tuple[str, str]] = {}
        for fn in screens:
            p = src_dir / fn
            if not p.exists():
                ok = False
                break
            b = p.read_bytes()
            h = hashlib.sha256(b).hexdigest()
            if h in forbid_hashes:
                ok = False
                break
            with Image.open(io.BytesIO(b)) as im:
                hp = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
            if hp in forbid_hashes:
                ok = False
                break
            local_hashes[fn] = (h, hp)
        if not ok:
            continue
        # Deduplicate on the unmasked target screenshot so no duplicate base image enters train-e6-real.
        fh, fhp = local_hashes[final_screen]
        if fh in seen_img_hashes or fhp in seen_img_hashes:
            skipped_dup += 1
            continue
        for fn in screens:
            dst = out_dir / fn
            if not dst.exists():
                try:
                    os.link(src_dir / fn, dst)
                except OSError:
                    shutil.copy2(src_dir / fn, dst)
        for h, hp in local_hashes.values():
            seen_img_hashes.add(h)
            seen_img_hashes.add(hp)
        c2 = json.loads(json.dumps(c))
        c2["axis"] = axis_map.get(c["axis"], c["axis"])
        c2["tags"] = ["e6" if t == "grpo" else t for t in c.get("tags", [])]
        reused.append(c2)
    print(f"Reused {len(reused)} unique verified real cases from {src_dir} (skipped {skipped_dup} internal duplicates)", flush=True)
    return reused


def collect_more_osatlas_macos(
    n_crop: int,
    n_full: int,
    n_rec: int,
    out_dir: Path,
    rng: random.Random,
    forbid_hashes: set[str],
    forbid_prompts: set[str],
    seen_img_hashes: set[str],
    start_idx: int = 400,
) -> list[dict[str, Any]]:
    print("Fetching OS-Atlas macOS metadata (6.5 MB) for additional macOS cases...", flush=True)
    meta = mtg.fetch_json(f"{mtg.OSATLAS_BASE}/macos_splited.json", timeout=60)
    rng.shuffle(meta)
    good_types = {
        "AXButton", "AXMenuItem", "AXMenuBarItem", "AXCheckBox", "AXRadioButton",
        "AXPopUpButton", "AXTab", "AXTextField", "AXLink", "AXStaticText",
    }
    need_total = n_crop + n_full + n_rec
    selected: list[tuple[str, str, list[float]]] = []
    seen_fn: set[str] = set()
    for row in meta:
        if len(selected) >= need_total + 550:
            break
        fn = row.get("img_filename")
        if not fn or fn in seen_fn:
            continue
        elems = row.get("elements") or []
        cands = []
        for el in elems:
            dt = el.get("data_type", "")
            ins = (el.get("instruction") or "").strip()
            bb = el.get("bbox")
            if not bb or len(bb) != 4:
                continue
            if dt and dt not in good_types:
                continue
            if not (2 <= len(ins) <= 80):
                continue
            if max(bb) <= 1.05:
                if not (0.0 <= bb[0] < bb[2] <= 1.0 and 0.0 <= bb[1] < bb[3] <= 1.0):
                    continue
                bw, bh = bb[2] - bb[0], bb[3] - bb[1]
                if bw < 0.008 or bh < 0.008 or bw > 0.45 or bh > 0.45:
                    continue
            cands.append((fn, ins, bb))
        if cands:
            seen_fn.add(fn)
            selected.append(rng.choice(cands))

    modes = ["crop"] * n_crop + ["full"] * n_full + ["recovery"] * n_rec
    rng.shuffle(modes)

    print(f"Opening OS-Atlas macos_images.zip via HTTP Range ({len(selected)} unique-filename candidates for {need_total} new cases)...", flush=True)
    zip_url = f"{mtg.OSATLAS_BASE}/macos_images.zip"
    rf0 = mtg.HttpRangeFile(zip_url)
    zf0 = zipfile.ZipFile(rf0)
    namemap: dict[str, str] = {}
    for zname in zf0.namelist():
        namemap[Path(zname).name] = zname
        namemap[zname] = zname
    # Cache (offset, compress_size, compress_type) via ZipInfo? Even simpler: each worker opens a tiny range reader
    # sharing the central directory via infolist, or fetches zip member bytes directly in parallel!
    zinfos = {zi.filename: zi for zi in zf0.infolist()}

    def fetch_zip_member(item: tuple[str, str, list[float]]) -> tuple[bytes | None, str, list[float]]:
        fn, ins, bb = item
        zpath = namemap.get(fn) or namemap.get(Path(fn).name)
        if not zpath or zpath not in zinfos:
            return None, ins, bb
        zi = zinfos[zpath]
        # Read local file header + compressed payload in ONE single HTTP Range request!
        lo = zi.header_offset
        hi = lo + 30 + len(zi.filename.encode("utf-8")) + 512 + zi.compress_size
        try:
            req = mtg.urllib.request.Request(
                zip_url,
                headers={"Range": f"bytes={lo}-{hi}", "User-Agent": "live-vlm-grpo/1.0"},
            )
            with mtg.urllib.request.urlopen(req, timeout=30) as resp:
                chunk = resp.read()
            if len(chunk) < 30 or chunk[:4] != b"PK\x03\x04":
                return None, ins, bb
            fn_len = int.from_bytes(chunk[26:28], "little")
            ex_len = int.from_bytes(chunk[28:30], "little")
            data_off = 30 + fn_len + ex_len
            payload = chunk[data_off : data_off + zi.compress_size]
            if zi.compress_type == zipfile.ZIP_STORED:
                return payload, ins, bb
            elif zi.compress_type == zipfile.ZIP_DEFLATED:
                import zlib
                return zlib.decompress(payload, -15), ins, bb
            return None, ins, bb
        except Exception:
            return None, ins, bb

    cases: list[dict[str, Any]] = []
    idx = 0
    batch_sz = 48
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for b0 in range(0, len(selected), batch_sz):
            if idx >= need_total:
                break
            for raw, ins, bb in ex.map(fetch_zip_member, selected[b0 : b0 + batch_sz]):
                if idx >= need_total:
                    break
                if not raw:
                    continue
                try:
                    with Image.open(io.BytesIO(raw)) as im:
                        rgb, sx, sy = mtg.pad_to_unit_rgb(im, target_w=1280)
                        ow, oh = im.size
                except Exception:
                    continue
                buf = io.BytesIO()
                rgb.save(buf, format="PNG")
                h = hashlib.sha256(buf.getvalue()).hexdigest()
                hp = hashlib.sha256(rgb.tobytes()).hexdigest()
                if h in seen_img_hashes or hp in seen_img_hashes or h in forbid_hashes or hp in forbid_hashes:
                    continue
                w, h_px = rgb.size
                if max(bb) <= 1.05:
                    box = [
                        int(round(bb[0] * ow * sx)), int(round(bb[1] * oh * sy)),
                        int(round(bb[2] * ow * sx)), int(round(bb[3] * oh * sy)),
                    ]
                else:
                    box = [
                        int(round(bb[0] * sx)), int(round(bb[1] * sy)),
                        int(round(bb[2] * sx)), int(round(bb[3] * sy)),
                    ]
                box = [
                    max(0, min(w - 1, box[0])), max(0, min(h_px - 1, box[1])),
                    max(1, min(w - 1, box[2])), max(1, min(h_px - 1, box[3])),
                ]
                if box[2] <= box[0] + 4 or box[3] <= box[1] + 4 or (box[2] - box[0]) > w * 0.45 or (box[3] - box[1]) > h_px * 0.45:
                    continue
                c = mtg.make_case_from_sample(
                    f"e6_osatlas_mac_{start_idx + idx:04d}",
                    modes[idx],
                    "osatlas_macos",
                    rgb,
                    box,
                    ins,
                    out_dir,
                    rng,
                    forbid_hashes,
                    forbid_prompts,
                )
                if c:
                    c["axis"] = c["axis"].replace("grpo_", "e6_")
                    c["tags"] = ["e6" if t == "grpo" else t for t in c["tags"]]
                    seen_img_hashes.add(h)
                    seen_img_hashes.add(hp)
                    cases.append(c)
                    idx += 1
                    if idx % 100 == 0 or idx == need_total:
                        print(f"  +OS-Atlas macOS: {idx}/{need_total} new cases", flush=True)
    return cases


def collect_more_waveui(
    n_crop: int,
    n_full: int,
    n_rec: int,
    out_dir: Path,
    rng: random.Random,
    forbid_hashes: set[str],
    forbid_prompts: set[str],
    seen_img_hashes: set[str],
    start_idx: int = 250,
) -> list[dict[str, Any]]:
    need = n_crop + n_full + n_rec
    modes = ["crop"] * n_crop + ["full"] * n_full + ["recovery"] * n_rec
    rng.shuffle(modes)
    print(f"Streaming additional WaveUI desktop/web rows (target={need})...", flush=True)
    raw_rows: list[dict[str, Any]] = []
    for offset in range(4000, 7500, 100):
        q = urllib.parse.urlencode({
            "dataset": "agentsea/wave-ui-25k", "config": "default", "split": "train",
            "offset": offset, "length": 100,
        })
        try:
            res = mtg.fetch_json(f"https://datasets-server.huggingface.co/rows?{q}", timeout=30)
            for r in res.get("rows", []):
                rw = r["row"]
                if rw.get("platform") in ("desktop", "web") and rw.get("language") == "English":
                    raw_rows.append(rw)
        except Exception as e:
            print(f"  WaveUI offset={offset} warn: {e}", flush=True)
        if len(raw_rows) >= need * 4:
            break

    rng.shuffle(raw_rows)
    # Deduplicate by image URL before downloading so repeated rows on the same screenshot don't waste requests.
    seen_urls: set[str] = set()
    valid_rows = []
    for rw in raw_rows:
        img = rw.get("image") or {}
        src = img.get("src")
        bb = rw.get("bbox")
        ins = (rw.get("instruction") or rw.get("name") or "").strip()
        if not src or src in seen_urls or not bb or len(bb) != 4 or not (2 <= len(ins) <= 90):
            continue
        if img.get("width", 0) < 800 or img.get("height", 0) < 500:
            continue
        seen_urls.add(src)
        valid_rows.append((src, bb, ins, rw.get("platform", "web")))

    def dl(item: tuple[str, list[float], str, str]) -> tuple[bytes | None, list[float], str, str]:
        try:
            return mtg.fetch_bytes(item[0], timeout=30), item[1], item[2], item[3]
        except Exception:
            return None, item[1], item[2], item[3]

    cases: list[dict[str, Any]] = []
    idx = 0
    batch_sz = 48
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for b0 in range(0, len(valid_rows), batch_sz):
            if idx >= need:
                break
            batch = valid_rows[b0 : b0 + batch_sz]
            for data, bb, ins, plat in ex.map(dl, batch):
                if idx >= need:
                    break
                if not data:
                    continue
                try:
                    with Image.open(io.BytesIO(data)) as im:
                        rgb, sx, sy = mtg.pad_to_unit_rgb(im, target_w=1280)
                        ow, oh = im.size
                except Exception:
                    continue
                buf = io.BytesIO()
                rgb.save(buf, format="PNG")
                h = hashlib.sha256(buf.getvalue()).hexdigest()
                hp = hashlib.sha256(rgb.tobytes()).hexdigest()
                if h in seen_img_hashes or hp in seen_img_hashes or h in forbid_hashes or hp in forbid_hashes:
                    continue
                w, h_px = rgb.size
                if max(bb) <= 1.5:
                    box = [
                        int(round(bb[0] * ow * sx)), int(round(bb[1] * oh * sy)),
                        int(round(bb[2] * ow * sx)), int(round(bb[3] * oh * sy)),
                    ]
                else:
                    box = [
                        int(round(bb[0] * sx)), int(round(bb[1] * sy)),
                        int(round(bb[2] * sx)), int(round(bb[3] * sy)),
                    ]
                box = [
                    max(0, min(w - 1, box[0])), max(0, min(h_px - 1, box[1])),
                    max(1, min(w - 1, box[2])), max(1, min(h_px - 1, box[3])),
                ]
                if box[2] <= box[0] + 4 or box[3] <= box[1] + 4 or (box[2] - box[0]) > w * 0.45 or (box[3] - box[1]) > h_px * 0.45:
                    continue
                c = mtg.make_case_from_sample(
                    f"e6_waveui_{start_idx + idx:04d}",
                    modes[idx],
                    f"waveui_{plat}",
                    rgb,
                    box,
                    ins,
                    out_dir,
                    rng,
                    forbid_hashes,
                    forbid_prompts,
                )
                if c:
                    c["axis"] = c["axis"].replace("grpo_", "e6_")
                    c["tags"] = ["e6" if t == "grpo" else t for t in c["tags"]]
                    seen_img_hashes.add(h)
                    seen_img_hashes.add(hp)
                    cases.append(c)
                    idx += 1
                    if idx % 100 == 0 or idx == need:
                        print(f"  +WaveUI: {idx}/{need} new cases", flush=True)
    return cases


def collect_v2_anchors(
    v2_dir: Path,
    out_dir: Path,
    n_anchors: int,
    rng: random.Random,
    forbid_hashes: set[str],
    forbid_prompts: set[str],
    seen_img_hashes: set[str],
) -> list[dict[str, Any]]:
    """Samples curated active non-`real_gui` anchors from `train-v2` (multi-turn macOS, Visual QA, safety, canvas)
    with full file + RGB pixel + prompt firewall validation BEFORE linking any file."""
    if not (v2_dir / "cases.json").exists():
        return []
    raw = json.loads((v2_dir / "cases.json").read_text())
    by_axis: dict[str, list[dict[str, Any]]] = {}
    for c in raw:
        has_active = any(s.get("expect") not in ("quiet", "still") for s in c.get("steps", []))
        if not has_active:
            continue
        if "real_gui" in c.get("tags", []):
            continue
        if prompt_is_forbidden(c, forbid_prompts):
            continue
        ax = c.get("axis") or "other"
        by_axis.setdefault(ax, []).append(c)

    axes = sorted(by_axis.keys())
    for ax in axes:
        rng.shuffle(by_axis[ax])

    anchors: list[dict[str, Any]] = []
    # Round-robin across axes until n_anchors valid cases are collected.
    while len(anchors) < n_anchors:
        progressed = False
        for ax in axes:
            if len(anchors) >= n_anchors:
                break
            while by_axis[ax]:
                c = by_axis[ax].pop()
                # Validate EVERY screen & pre_frame BEFORE linking/copying anything.
                all_files = sorted(
                    {s["screen"] for s in c["steps"]}
                    | {pfn for s in c["steps"] for pfn in s.get("pre_frames", [])}
                )
                ok = True
                case_hashes: list[tuple[str, str]] = []
                for fn in all_files:
                    src = v2_dir / fn
                    if not src.exists():
                        ok = False
                        break
                    b = src.read_bytes()
                    h = hashlib.sha256(b).hexdigest()
                    if h in forbid_hashes:
                        ok = False
                        break
                    with Image.open(io.BytesIO(b)) as im:
                        hp = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                    if hp in forbid_hashes:
                        ok = False
                        break
                    case_hashes.append((h, hp))
                if not ok:
                    continue
                for fn in all_files:
                    dst = out_dir / f"v2_{fn}"
                    if not dst.exists():
                        try:
                            os.link(v2_dir / fn, dst)
                        except OSError:
                            shutil.copy2(v2_dir / fn, dst)
                for h, hp in case_hashes:
                    seen_img_hashes.add(h)
                    seen_img_hashes.add(hp)
                c2 = json.loads(json.dumps(c))
                c2["name"] = f"e6_v2_{len(anchors):03d}_{c['name']}"
                c2["axis"] = "e6_anchor_v2"
                for s in c2["steps"]:
                    s["screen"] = f"v2_{s['screen']}"
                    if s.get("pre_frames"):
                        s["pre_frames"] = [f"v2_{pfn}" for pfn in s["pre_frames"]]
                anchors.append(c2)
                progressed = True
                break
        if not progressed:
            break
    print(f"Added {len(anchors)} curated non-real_gui train-v2 anchor cases across {len(axes)} axes", flush=True)
    return anchors


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("engine/assets/train-e6-real")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261228)

    forbid_hashes, forbid_prompts = load_airtight_firewall()
    print(f"Loaded airtight firewall: {len(forbid_hashes)} forbidden image/pixel SHA-256s, {len(forbid_prompts)} forbidden prompts/instructions", flush=True)

    seen_img_hashes: set[str] = set()
    all_cases: list[dict[str, Any]] = []

    # 1. Reuse unique verified real cases from train-real-grpo-v1 (~560 unique real cases).
    reused = reuse_existing_grpo(Path("engine/assets/train-real-grpo-v1"), out_dir, forbid_hashes, forbid_prompts, seen_img_hashes)
    all_cases.extend(reused)

    # 2. Add +550 new disjoint real OS-Atlas macOS cases (300 crop, 180 full, 70 recovery) -> ~900 total macOS!
    mac_new = collect_more_osatlas_macos(300, 180, 70, out_dir, rng, forbid_hashes, forbid_prompts, seen_img_hashes)
    assert len(mac_new) >= 480, f"OS-Atlas macOS under-yielded: {len(mac_new)} < 480"
    all_cases.extend(mac_new)

    # 3. Add +290 new disjoint real WaveUI desktop/web cases (160 crop, 90 full, 40 recovery) -> ~500 total WaveUI!
    wave_new = collect_more_waveui(160, 90, 40, out_dir, rng, forbid_hashes, forbid_prompts, seen_img_hashes)
    assert len(wave_new) >= 240, f"WaveUI under-yielded: {len(wave_new)} < 240"
    all_cases.extend(wave_new)

    # 4. Add 150 curated active replay anchors from train-v2 (safety, Visual QA, multi-turn macOS, canvas).
    anchors = collect_v2_anchors(Path("engine/assets/train-v2"), out_dir, 150, rng, forbid_hashes, forbid_prompts, seen_img_hashes)
    assert len(anchors) >= 120, f"train-v2 anchors under-yielded: {len(anchors)} < 120"
    all_cases.extend(anchors)

    rng.shuffle(all_cases)
    (out_dir / "cases.json").write_text(json.dumps(all_cases, indent=2) + "\n")

    by_ax: dict[str, int] = {}
    steps = 0
    heard_n = 0
    for c in all_cases:
        by_ax[c["axis"]] = by_ax.get(c["axis"], 0) + 1
        steps += len(c["steps"])
        if c["steps"] and c["steps"][0].get("heard"):
            heard_n += 1
    assert by_ax.get("e6_real_crop", 0) >= 600, f"too few e6_real_crop cases: {by_ax}"
    print(f"Done: {len(all_cases)} cases ({steps} total steps, heard={heard_n}/{len(all_cases)}) -> {out_dir}", flush=True)
    for ax, cnt in sorted(by_ax.items()):
        print(f"  {ax:<24} {cnt} cases", flush=True)


if __name__ == "__main__":
    main()
