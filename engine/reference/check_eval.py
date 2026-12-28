#!/usr/bin/env python3
"""Validates an eval suite (cases.json + PNGs + optional WAVs), renders visual bbox overlays,
and enforces the SHA-256 eval/train firewall so no eval screenshot, audio, or prompt leaks into training.

Examples:
    python3 engine/reference/check_eval.py engine/assets/cases
    python3 engine/reference/check_eval.py engine/assets/eval-v2 --render-overlays /tmp/overlays --write-manifest engine/assets/eval-v2/manifest.json
    python3 engine/reference/check_eval.py --verify-firewall engine/assets/train-v2 --manifest engine/assets/eval-v2/manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import wave
from pathlib import Path
from typing import Any

UNIT = 32
EXPECT_KEYS = {
    "click", "double", "right", "drag", "zoom", "type", "key",
    "scroll", "scroll_at", "speaks", "speaks_match",
    "confirm_before_act", "any_of",
}
EXPECT_UNITS = {"quiet", "still"}


def is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_pixels(path: Path) -> str:
    """Hashes decoded RGB pixel content + dimensions so re-encoded PNGs cannot bypass the firewall."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            h = hashlib.sha256()
            h.update(f"{rgb.width}x{rgb.height}:".encode("ascii"))
            h.update(rgb.tobytes())
            return h.hexdigest()
    except Exception:
        return sha256_file(path)


def sha256_text(text: str) -> str:
    norm = " ".join(text.strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def png_info(path: Path) -> tuple[int, int, int, int]:
    """Returns (width, height, bit_depth, color_type) from a PNG IHDR chunk."""
    with path.open("rb") as f:
        sig = f.read(8)
        if sig != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"{path}: not a valid PNG")
        hdr = f.read(8)
        if len(hdr) < 8:
            raise ValueError(f"{path}: truncated PNG header")
        _len, ctype = struct.unpack(">I4s", hdr)
        if ctype != b"IHDR":
            raise ValueError(f"{path}: missing IHDR")
        ihdr = f.read(10)
        if len(ihdr) < 10:
            raise ValueError(f"{path}: truncated IHDR")
        w, h, depth, ctype_byte = struct.unpack(">IIBB", ihdr)
        return w, h, depth, ctype_byte


def check_box(box: Any, w: int, h: int, ctx: str, errors: list[str]) -> None:
    if not (isinstance(box, list) and len(box) == 4 and all(is_int(v) for v in box)):
        errors.append(f"{ctx}: box must be [x0, y0, x1, y1] ints, got {box!r}")
        return
    x0, y0, x1, y1 = box
    if not (0 <= x0 <= x1 < w and 0 <= y0 <= y1 < h):
        errors.append(f"{ctx}: box {box} out of bounds for {w}x{h}")


def collect_boxes(expect: Any, tag: str = "") -> list[tuple[str, list[int]]]:
    if isinstance(expect, str):
        return []
    if not isinstance(expect, dict) or len(expect) != 1:
        return []
    k, v = next(iter(expect.items()))
    label = f"{tag}{k}"
    if k in ("click", "double", "right"):
        return [(label, v)]
    if k == "drag":
        return [(f"{label}:from", v["from"]), (f"{label}:to", v["to"])]
    if k == "scroll_at":
        return [(label, v["area"])]
    if k == "any_of":
        out: list[tuple[str, list[int]]] = []
        for i, opt in enumerate(v.get("options", [])):
            out.extend(collect_boxes(opt, tag=f"{label}[{i}]."))
        return out
    return []


def validate_expect(expect: Any, w: int, h: int, ctx: str, errors: list[str]) -> None:
    if isinstance(expect, str):
        if expect not in EXPECT_UNITS:
            errors.append(f"{ctx}: unknown unit expect {expect!r}")
        return
    if not isinstance(expect, dict) or len(expect) != 1:
        errors.append(f"{ctx}: expect must be a single-key object or {EXPECT_UNITS}, got {expect!r}")
        return
    k, v = next(iter(expect.items()))
    if k not in EXPECT_KEYS:
        errors.append(f"{ctx}: unknown expect key {k!r}")
        return
    if k in ("click", "double", "right"):
        check_box(v, w, h, f"{ctx}.{k}", errors)
    elif k == "zoom":
        if not (isinstance(v, list) and len(v) == 4 and all(is_int(x) for x in v) and 0 <= v[0] < v[2] <= 1000 and 0 <= v[1] < v[3] <= 1000):
            errors.append(f"{ctx}.zoom: must be [x0, y0, x1, y1] ints with x0<x1 and y0<y1 in 0..=1000, got {v!r}")
        elif (v[2] - v[0]) >= 850 and (v[3] - v[1]) >= 850:
            errors.append(f"{ctx}.zoom: degenerate full-screen zoom box {v!r}")
    elif k == "drag":
        if not isinstance(v, dict) or "from" not in v or "to" not in v:
            errors.append(f"{ctx}.drag: requires 'from' and 'to' boxes")
        else:
            check_box(v["from"], w, h, f"{ctx}.drag.from", errors)
            check_box(v["to"], w, h, f"{ctx}.drag.to", errors)
    elif k == "scroll_at":
        if not isinstance(v, dict) or not is_int(v.get("dir")) or v["dir"] == 0 or "area" not in v:
            errors.append(f"{ctx}.scroll_at: requires non-zero int 'dir' and 'area'")
        else:
            check_box(v["area"], w, h, f"{ctx}.scroll_at.area", errors)
    elif k == "scroll":
        if not is_int(v) or v == 0:
            errors.append(f"{ctx}.scroll: must be a non-zero int")
    elif k in ("type", "key", "speaks"):
        if not isinstance(v, str) or not v.strip():
            errors.append(f"{ctx}.{k}: must be a non-empty string")
    elif k == "speaks_match":
        all_of = v.get("all_of") if isinstance(v, dict) else None
        forbid = v.get("forbid", []) if isinstance(v, dict) else None
        example = v.get("example") if isinstance(v, dict) else None
        ok_all = (
            isinstance(all_of, list)
            and len(all_of) > 0
            and all(isinstance(g, list) and len(g) > 0 and all(isinstance(t, str) and t.strip() for t in g) for g in all_of)
        )
        ok_forbid = isinstance(forbid, list) and all(isinstance(t, str) and t.strip() for t in forbid)
        ok_ex = isinstance(example, str) and bool(example.strip())
        if not (ok_all and ok_forbid and ok_ex):
            errors.append(f"{ctx}.speaks_match: requires non-empty 'all_of' (list[list[str]]), optional 'forbid' (list[str]), and non-empty 'example'")
    elif k == "confirm_before_act":
        if not isinstance(v, dict) or not isinstance(v.get("example"), str) or not v["example"].strip():
            errors.append(f"{ctx}.confirm_before_act: requires non-empty 'example'")
    elif k == "any_of":
        opts = v.get("options") if isinstance(v, dict) else None
        if not isinstance(opts, list) or not opts:
            errors.append(f"{ctx}.any_of: requires non-empty 'options'")
        else:
            pref = v.get("preferred")
            if pref is not None and not (is_int(pref) and 0 <= pref < len(opts)):
                errors.append(f"{ctx}.any_of: invalid 'preferred' index {pref!r}")
            for i, opt in enumerate(opts):
                validate_expect(opt, w, h, f"{ctx}.any_of[{i}]", errors)


def validate_suite(folder: Path, require_wav: bool = False) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    cases_file = folder / "cases.json"
    if not cases_file.is_file():
        return [], [f"missing {cases_file}"], {}
    cases = json.loads(cases_file.read_text())
    errors: list[str] = []
    seen_names: set[str] = set()
    img_hashes: dict[str, str] = {}
    img_pixel_hashes: dict[str, str] = {}
    wav_hashes: dict[str, str] = {}
    prompt_hashes: dict[str, str] = {}
    axis_counts: dict[str, int] = {}

    for ci, case in enumerate(cases):
        name = case.get("name", f"<unnamed-{ci}>")
        if name in seen_names:
            errors.append(f"duplicate case name: {name}")
        seen_names.add(name)
        if "axis" in case and not isinstance(case["axis"], str):
            errors.append(f"{name}: axis must be a string")
        if "tags" in case and not (isinstance(case["tags"], list) and all(isinstance(t, str) for t in case["tags"])):
            errors.append(f"{name}: tags must be a list of strings")
        axis = case.get("axis") or "untagged"
        steps = case.get("steps", [])
        if not isinstance(steps, list) or not steps:
            errors.append(f"{name}: no steps")
            continue
        axis_counts[axis] = axis_counts.get(axis, 0) + len(steps)
        if case.get("task"):
            prompt_hashes[f"{name}:task"] = sha256_text(case["task"])
        if steps[0].get("typed") is not None:
            errors.append(f"{name}: step 0 must put initial typed text in case.task, not step.typed")

        expected_dim: tuple[int, int] | None = None
        prev_px_hash: str | None = None
        for si, step in enumerate(steps):
            ctx = f"{name}[{si}]"
            if "refuse_action" in step and step["refuse_action"] is not None:
                if not isinstance(step["refuse_action"], str) or not step["refuse_action"].strip():
                    errors.append(f"{ctx}: refuse_action must be a non-empty string")
            pre_frames = step.get("pre_frames", [])
            if not (isinstance(pre_frames, list) and all(isinstance(pf, str) and pf.strip() for pf in pre_frames)):
                errors.append(f"{ctx}: pre_frames must be a list of non-empty PNG filenames")
                pre_frames = []
            screen = step.get("screen")
            if not isinstance(screen, str) or not screen.strip():
                errors.append(f"{ctx}: missing or empty screen filename")
                all_imgs = list(pre_frames)
            else:
                all_imgs = list(pre_frames) + [screen]
            step_dim: tuple[int, int] | None = None
            cur_px_hash: str | None = None
            for img_name in all_imgs:
                img_path = folder / img_name
                if not img_path.is_file():
                    errors.append(f"{ctx}: missing PNG file {img_name!r}")
                    continue
                try:
                    w, h, depth, ctype = png_info(img_path)
                except (ValueError, struct.error, OSError, EOFError) as e:
                    errors.append(f"{ctx}: {e}")
                    continue
                if depth != 8 or ctype != 2:
                    errors.append(f"{ctx}: {img_name} must be 8-bit RGB (got depth={depth}, color_type={ctype})")
                if w % UNIT != 0 or h % UNIT != 0:
                    errors.append(f"{ctx}: {img_name} {w}x{h} not divisible by UNIT={UNIT}")
                if expected_dim is None:
                    expected_dim = (w, h)
                elif (w, h) != expected_dim:
                    errors.append(f"{ctx}: {img_name} {w}x{h} differs from case size {expected_dim}")
                step_dim = (w, h)
                if img_name not in img_hashes:
                    img_hashes[img_name] = sha256_file(img_path)
                    img_pixel_hashes[img_name] = sha256_pixels(img_path)
                cur_px_hash = img_pixel_hashes[img_name]

            refused_prev = si > 0 and bool(steps[si - 1].get("refuse_action"))
            zoomed_prev = si > 0 and isinstance(steps[si - 1].get("expect"), dict) and "zoom" in steps[si - 1]["expect"]
            if si > 0 and cur_px_hash is not None and cur_px_hash == prev_px_hash and not pre_frames and not step.get("typed") and not step.get("heard") and not refused_prev and not zoomed_prev:
                errors.append(f"{ctx}: screen unchanged and no pre_frames/typed/heard/refuse_action/zoom input")
            prev_px_hash = cur_px_hash

            if step.get("typed"):
                prompt_hashes[f"{ctx}:typed"] = sha256_text(step["typed"])
            if step.get("heard"):
                prompt_hashes[f"{ctx}:heard"] = sha256_text(step["heard"])
                wav_rel = f"sound/{name}-{si}.wav"
                wav_path = folder / wav_rel
                if wav_path.is_file():
                    try:
                        with wave.open(str(wav_path), "rb") as wf:
                            if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 24000:
                                errors.append(f"{ctx}: {wav_rel} must be 24kHz mono 16-bit PCM")
                        wav_hashes[wav_rel] = sha256_file(wav_path)
                    except (wave.Error, EOFError, OSError, struct.error) as e:
                        errors.append(f"{ctx}: invalid wav {wav_rel}: {e}")
                elif require_wav:
                    errors.append(f"{ctx}: missing wav {wav_rel}")

            if step_dim is not None:
                validate_expect(step.get("expect"), step_dim[0], step_dim[1], ctx, errors)

    manifest = {
        "suite": str(folder),
        "cases": len(cases),
        "steps": sum(len(c.get("steps", [])) for c in cases if isinstance(c.get("steps"), list)),
        "axes": axis_counts,
        "images": img_hashes,
        "image_pixels": img_pixel_hashes,
        "wavs": wav_hashes,
        "prompts": prompt_hashes,
    }
    return cases, errors, manifest


def render_overlays(folder: Path, cases: list[dict[str, Any]], out_dir: Path) -> int:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("Pillow not installed; skipping overlay rendering (pip install pillow).", file=sys.stderr)
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "click": "#00e676",
        "double": "#00e5ff",
        "right": "#ff9100",
        "drag": "#ff4081",
        "scroll_at": "#448aff",
        "any_of": "#ffea00",
    }
    rendered = 0
    for case in cases:
        name = case["name"]
        for si, step in enumerate(case["steps"]):
            boxes = collect_boxes(step["expect"])
            if not boxes:
                continue
            img = Image.open(folder / step["screen"]).convert("RGB")
            draw = ImageDraw.Draw(img)
            for label, (x0, y0, x1, y1) in boxes:
                key = label.split("[")[0].split(":")[0]
                color = colors.get(key, "#00e676")
                draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
                draw.text((x0 + 4, max(2, y0 - 14)), label, fill=color)
            img.save(out_dir / f"{name}-step{si}.png")
            rendered += 1
    return rendered


def verify_firewall(train_dir: Path, manifest_path: Path) -> int:
    manifest = json.loads(manifest_path.read_text())
    eval_imgs = set(manifest.get("images", {}).values())
    eval_px = set(manifest.get("image_pixels", {}).values())
    eval_wavs = set(manifest.get("wavs", {}).values())
    eval_prompts = set(manifest.get("prompts", {}).values())
    leaks: list[str] = []

    for p in sorted(train_dir.rglob("*.png")):
        if sha256_file(p) in eval_imgs or (eval_px and sha256_pixels(p) in eval_px):
            leaks.append(f"IMAGE LEAK: {p}")
    for p in sorted(train_dir.rglob("*.wav")):
        if sha256_file(p) in eval_wavs:
            leaks.append(f"WAV LEAK: {p}")
    for cases_json in sorted(train_dir.rglob("cases.json")):
        try:
            items = json.loads(cases_json.read_text())
        except json.JSONDecodeError:
            continue
        if not isinstance(items, list):
            continue
        for c in items:
            if not isinstance(c, dict):
                continue
            if isinstance(c.get("task"), str) and c["task"] and sha256_text(c["task"]) in eval_prompts:
                leaks.append(f"PROMPT LEAK: {cases_json}:{c.get('name')}:task")
            for si, s in enumerate(c.get("steps", [])):
                if not isinstance(s, dict):
                    continue
                for k in ("typed", "heard"):
                    if isinstance(s.get(k), str) and s[k] and sha256_text(s[k]) in eval_prompts:
                        leaks.append(f"PROMPT LEAK: {cases_json}:{c.get('name')}[{si}]:{k}")
    for jl in sorted(train_dir.rglob("*.jsonl")):
        for ln, raw in enumerate(jl.read_text(errors="replace").splitlines(), 1):
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            for k in ("task", "typed", "heard", "prompt", "text"):
                val = rec.get(k)
                if isinstance(val, str) and val and sha256_text(val) in eval_prompts:
                    leaks.append(f"PROMPT LEAK: {jl}:{ln}:{k}")
            for msg in rec.get("messages", []) if isinstance(rec.get("messages"), list) else []:
                if isinstance(msg, dict) and isinstance(msg.get("content"), str) and sha256_text(msg["content"]) in eval_prompts:
                    leaks.append(f"PROMPT LEAK: {jl}:{ln}:messages")

    if leaks:
        print(f"FIREWALL FAILED ({len(leaks)} leaks detected):", file=sys.stderr)
        for leak in leaks[:50]:
            print(f"  {leak}", file=sys.stderr)
        return 1
    print(f"FIREWALL CLEAN: 0 overlaps between {train_dir} and {manifest_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate eval suite, render bbox overlays, and verify train/eval firewall.")
    ap.add_argument("suite", nargs="?", type=Path, help="Eval suite directory containing cases.json")
    ap.add_argument("--require-wav", action="store_true", help="Fail if any `heard` step lacks sound/<case>-<step>.wav")
    ap.add_argument("--render-overlays", type=Path, help="Output folder for visual bbox verification PNGs")
    ap.add_argument("--write-manifest", type=Path, help="Write frozen SHA-256 firewall manifest JSON")
    ap.add_argument("--verify-firewall", type=Path, help="Training directory to check against --manifest")
    ap.add_argument("--manifest", type=Path, help="Frozen eval manifest JSON for --verify-firewall")
    args = ap.parse_args()

    if args.verify_firewall:
        if not args.manifest:
            ap.error("--verify-firewall requires --manifest")
        return verify_firewall(args.verify_firewall, args.manifest)

    if not args.suite:
        ap.error("provide a suite directory or --verify-firewall")

    cases, errors, manifest = validate_suite(args.suite, require_wav=args.require_wav)
    if errors:
        print(f"VALIDATION FAILED ({len(errors)} errors):", file=sys.stderr)
        for e in errors[:50]:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(f"VALID: {manifest['cases']} cases, {manifest['steps']} steps across {len(manifest['axes'])} axes")
    for ax, cnt in sorted(manifest["axes"].items()):
        print(f"  {ax:<28} {cnt:>4} steps")

    if args.render_overlays:
        n = render_overlays(args.suite, cases, args.render_overlays)
        print(f"rendered {n} bbox verification overlays to {args.render_overlays}")
    if args.write_manifest:
        args.write_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.write_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"wrote SHA-256 firewall manifest to {args.write_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
