#!/usr/bin/env python3
"""8-axis diagnostic scorecard, failure-pattern clusterer, A/B comparator, visual error overlay renderer,
and live-session JSONL trace analyzer.

Examples:
    # Analyze eval traces directory (CaseTrace *.json) or flat real regions JSON:
    python3 engine/reference/eval_report.py engine/results/m1-m3-sweep/cases.local.w1280.adapt0.json
    python3 engine/reference/eval_report.py engine/results/eval-v2/traces/ --render-failures /tmp/fails --assets engine/assets/eval-v2

    # Compare Run 0 (stock) vs Run 1 (macOS prompt):
    python3 engine/reference/eval_report.py --compare run0/ run1/

    # Analyze live macOS session trace(s) saved via `engine --trace-dir`:
    python3 engine/reference/eval_report.py --live engine/results/live-traces/session-*.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def pct(ok: int, n: int) -> str:
    return f"{100.0 * ok / n:5.1f}%" if n else "  n/a"


def quantile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, int((len(s) - 1) * q))]


def load_eval_steps(path: Path) -> list[dict[str, Any]]:
    """Normalizes either a CaseTrace directory (`*.json`) or a flat `real regions` / `play --out` JSON list."""
    rows: list[dict[str, Any]] = []
    if path.is_dir():
        for f in sorted(path.glob("*.json")):
            try:
                data = json.loads(f.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            if isinstance(data, dict) and isinstance(data.get("case"), str) and isinstance(data.get("steps"), list):
                rows.extend(load_eval_steps_from_single_trace(data))
            elif isinstance(data, list) and data and isinstance(data[0], dict) and "case" in data[0] and "step" in data[0]:
                rows.extend(_normalize_flat(data))
    else:
        data = json.loads(path.read_text())
        if isinstance(data, dict) and isinstance(data.get("case"), str) and isinstance(data.get("steps"), list):
            return load_eval_steps_from_single_trace(data)
        if isinstance(data, list):
            rows.extend(_normalize_flat(data))
    return rows


def load_eval_steps_from_single_trace(data: dict[str, Any]) -> list[dict[str, Any]]:
    w, h = data.get("width", 0), data.get("height", 0)
    aw = data.get("active_width") or w
    ah = data.get("active_height") or h
    out = []
    for s in data["steps"]:
        g = s.get("grade", {})
        out.append({
            "case": data["case"],
            "axis": data.get("axis") or "untagged",
            "tags": data.get("tags", []),
            "step": s["step"],
            "screen": s.get("screen", ""),
            "width": w,
            "height": h,
            "active_width": aw,
            "active_height": ah,
            "expect": s.get("expect", ""),
            "kind": s.get("kind", ""),
            "right": bool(g.get("right", False)),
            "used_preferred": g.get("used_preferred"),
            "failure_tag": g.get("failure_tag"),
            "tts_issues": g.get("tts_issues", []),
            "spoken_words": g.get("spoken_words", 0),
            "action_count": g.get("action_count", 0),
            "malformed_calls": g.get("malformed_calls", 0),
            "stale_region_calls": g.get("stale_region_calls", 0),
            "pixel_error": g.get("pixel_error"),
            "got_points": g.get("got_points", []),
            "target_boxes": g.get("target_boxes", []),
            "brief": s.get("brief", ""),
            "raw": s.get("raw_answer", ""),
            "thought": s.get("thought", ""),
            "thought_tokens": s.get("thought_tokens", 0),
            "zoom_calls": s.get("zoom_calls", 0),
            "lat_s": s.get("encode_s", 0.0) + s.get("read_s", 0.0) + s.get("think_s", 0.0) + s.get("write_s", 0.0),
        })
    return out


def _normalize_flat(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in items:
        if not isinstance(r, dict) or "case" not in r or "step" not in r:
            continue
        g = r.get("grade") or {}
        right = bool(r.get("right", g.get("right", False)))
        raw = r.get("raw", r.get("answer", ""))
        spoken = raw.split("<tool_call>")[0]
        w, h = r.get("width", 0), r.get("height", 0)
        lat_s = r.get("encode_s", 0.0) + r.get("read_s", 0.0) + r.get("think_s", 0.0) + r.get("write_s", 0.0)
        if lat_s == 0.0 and isinstance(r.get("over"), (int, float)) and r["over"] > 0:
            lat_s = float(r["over"])
        out.append({
            "case": r["case"],
            "axis": r.get("axis") or r.get("kind") or "untagged",
            "tags": r.get("tags", []),
            "step": r["step"],
            "screen": r.get("screen", ""),
            "width": w,
            "height": h,
            "active_width": r.get("active_width") or w,
            "active_height": r.get("active_height") or h,
            "expect": r.get("expect", ""),
            "kind": r.get("kind", ""),
            "right": right,
            "used_preferred": g.get("used_preferred"),
            "failure_tag": g.get("failure_tag") or (None if right else "wrong"),
            "tts_issues": g.get("tts_issues", []),
            "spoken_words": g.get("spoken_words", len(spoken.split())),
            "action_count": g.get("action_count", raw.count("<tool_call>")),
            "malformed_calls": g.get("malformed_calls", 0),
            "stale_region_calls": g.get("stale_region_calls", 0),
            "pixel_error": g.get("pixel_error"),
            "got_points": g.get("got_points", []),
            "target_boxes": g.get("target_boxes", []),
            "brief": r.get("says", r.get("brief", "")),
            "raw": raw,
            "thought": r.get("thought_text", r.get("thought", "")),
            "thought_tokens": r.get("thought_tokens", r.get("thought", 0) if isinstance(r.get("thought"), int) else 0),
            "zoom_calls": r.get("zoom_calls", 0),
            "lat_s": lat_s,
        })
    return out


def spatial_zone(box: list[int], w: int, h: int) -> str:
    if w <= 0 or h <= 0:
        return "unknown"
    cx, cy = (box[0] + box[2]) / 2.0 / w, (box[1] + box[3]) / 2.0 / h
    if cy < 0.035:
        return "top_menu_bar"
    if cy > 0.90:
        return "bottom_dock"
    if cx < 0.22:
        return "left_sidebar"
    return "main_canvas"


def print_scorecard(rows: list[dict[str, Any]], title: str) -> None:
    total = len(rows)
    ok = sum(r["right"] for r in rows)
    print(f"\n=== 8-Axis Diagnostic Scorecard: {title} ({ok}/{total} = {pct(ok, total).strip()}) ===")
    by_axis: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_axis[r["axis"]].append(r)

    print(f"  {'Axis / Category':<28} {'Pass':>10} {'Rate':>7} {'Med Lat':>9} {'P90 Lat':>9} {'Think Med':>10}")
    for ax in sorted(by_axis):
        rs = by_axis[ax]
        a_ok = sum(r["right"] for r in rs)
        lats = [r["lat_s"] for r in rs if r["lat_s"] > 0]
        thinks = [r["thought_tokens"] for r in rs]
        print(
            f"  {ax:<28} {a_ok:>4}/{len(rs):<5} {pct(a_ok, len(rs)):>7} "
            f"{quantile(lats, 0.5):>8.2f}s {quantile(lats, 0.9):>8.2f}s {quantile(thinks, 0.5):>10.0f}"
        )

    # Global hygiene & efficiency metrics
    malformed = sum(r["malformed_calls"] for r in rows)
    stale = sum(r["stale_region_calls"] for r in rows)
    tts_cnt = sum(1 for r in rows if r["tts_issues"])
    pref_rows = [r for r in rows if r["used_preferred"] is not None]
    pref_ok = sum(1 for r in pref_rows if r["used_preferred"])
    action_rows = [r for r in rows if r["action_count"] > 0]
    multi_act = sum(1 for r in action_rows if r["action_count"] > 1)
    verb_mean = statistics.mean([r["spoken_words"] for r in action_rows]) if action_rows else 0.0
    px_errs = [r["pixel_error"] for r in rows if not r["right"] and r["pixel_error"] is not None and r["pixel_error"] > 0]

    print("\n  Global Hygiene & Efficiency:")
    print(f"    Malformed tool calls:      {malformed}")
    print(f"    Stale-region tool calls:   {stale}")
    print(f"    Spoken TTS-issue turns:    {tts_cnt}/{total}")
    if pref_rows:
        print(f"    Preferred shortcut usage:  {pref_ok}/{len(pref_rows)} ({pct(pref_ok, len(pref_rows)).strip()})")
    if action_rows:
        print(f"    Multi-action chains:       {multi_act}/{len(action_rows)} | mean spoken words on action turns: {verb_mean:.1f}")
    if px_errs:
        print(f"    Grounding miss pixel err:  median {quantile(px_errs, 0.5):.1f} px, p90 {quantile(px_errs, 0.9):.1f} px (n={len(px_errs)})")
    zoom_rows = [r for r in rows if r.get("zoom_calls", 0) > 0]
    if zoom_rows:
        z_ok = sum(1 for r in zoom_rows if r["right"])
        z_tot = sum(r.get("zoom_calls", 0) for r in zoom_rows)
        print(f"    Foveated zoom steps:       {len(zoom_rows)}/{total} ({pct(len(zoom_rows), total).strip()}, {z_tot} calls) | post-zoom pass: {z_ok}/{len(zoom_rows)} ({pct(z_ok, len(zoom_rows)).strip()})")

    # Failure pattern clustering
    fails = [r for r in rows if not r["right"]]
    if not fails:
        print("\n  Failure Patterns: NONE (100% pass)")
        return
    print(f"\n  Failure Pattern Clusters ({len(fails)} failures):")
    by_tag = Counter((r["failure_tag"] or "unknown", r["axis"]) for r in fails)
    for (tag, ax), cnt in by_tag.most_common(15):
        print(f"    {cnt:>3}x  {tag:<20}  [{ax}]")

    zones = Counter(
        spatial_zone(r["target_boxes"][0], r["active_width"], r["active_height"])
        for r in fails
        if r["failure_tag"] == "grounding_miss" and r["target_boxes"]
    )
    if zones:
        print("  Grounding Miss Spatial Zones:", dict(zones))

    print("\n  Sample Failed Steps (up to 15):")
    for r in fails[:15]:
        px = f" err={r['pixel_error']:.0f}px" if r["pixel_error"] is not None else ""
        thought = " ".join(r["thought"].split())[:80]
        th_str = f" | think={thought!r}" if thought else ""
        print(f"    - {r['case']}[{r['step']}] ({r['failure_tag']}{px}): want={r['expect']!r} got={r['brief']!r}{th_str}")


def render_failure_overlays(rows: list[dict[str, Any]], assets_dir: Path, out_dir: Path) -> int:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("Pillow not installed; skipping failure overlays.", file=sys.stderr)
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered = 0
    for r in rows:
        if r["right"] or not r["screen"] or not (r["target_boxes"] or r["got_points"]):
            continue
        img_path = assets_dir / r["screen"]
        if not img_path.exists():
            continue
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        # target_boxes live in active (unpadded) pixels (aw, ah); got_points are 0..1000 over padded (tw, th).
        tw, th = r["width"] or w, r["height"] or h
        aw, ah = r["active_width"] or tw, r["active_height"] or th
        sx, sy = w / aw, h / ah
        draw = ImageDraw.Draw(img)
        scaled_boxes = [(x0 * sx, y0 * sy, x1 * sx, y1 * sy) for x0, y0, x1, y1 in r["target_boxes"]]
        for bx0, by0, bx1, by1 in scaled_boxes:
            draw.rectangle([bx0, by0, bx1, by1], outline="#00e676", width=4)
        is_drag = len(r["got_points"]) == 2 and len(scaled_boxes) == 2 and "drag" in r["expect"].lower()
        for idx, (gx, gy) in enumerate(r["got_points"]):
            px = (gx * (tw - 1) / 1000.0) * sx
            py = (gy * (th - 1) / 1000.0) * sy
            draw.ellipse([px - 10, py - 10, px + 10, py + 10], outline="#ff1744", width=4)
            draw.line([px - 14, py, px + 14, py], fill="#ff1744", width=2)
            draw.line([px, py - 14, px, py + 14], fill="#ff1744", width=2)
            if scaled_boxes:
                if is_drag:
                    bx0, by0, bx1, by1 = scaled_boxes[idx]
                else:
                    bx0, by0, bx1, by1 = min(
                        scaled_boxes,
                        key=lambda b: ((px - (b[0] + b[2]) / 2.0) ** 2 + (py - (b[1] + b[3]) / 2.0) ** 2),
                    )
                cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
                draw.line([px, py, cx, cy], fill="#ffea00", width=2)
        tag = f"{r['case']}[{r['step']}] {r['failure_tag']} | want={r['expect']} | got={r['brief']}"
        draw.rectangle([0, 0, w, 24], fill="#000000")
        draw.text((8, 4), tag[:160], fill="#ffffff")
        img.save(out_dir / f"FAIL-{r['case']}-step{r['step']}.png")
        rendered += 1
    return rendered


def compare_runs(base_path: Path, cand_path: Path) -> None:
    base = {(r["case"], r["step"]): r for r in load_eval_steps(base_path)}
    cand = {(r["case"], r["step"]): r for r in load_eval_steps(cand_path)}
    shared = sorted(set(base) & set(cand))
    if not shared:
        print("No overlapping (case, step) pairs to compare.", file=sys.stderr)
        return
    b_ok = sum(base[k]["right"] for k in shared)
    c_ok = sum(cand[k]["right"] for k in shared)
    print(f"\n=== A/B Comparison: {base_path.name} -> {cand_path.name} ({len(shared)} shared steps) ===")
    print(f"  Overall: {b_ok}/{len(shared)} ({pct(b_ok, len(shared)).strip()}) -> {c_ok}/{len(shared)} ({pct(c_ok, len(shared)).strip()})  [delta {c_ok - b_ok:+d}]")
    axes: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for k in shared:
        axes[cand[k]["axis"]].append(k)
    for ax in sorted(axes):
        ks = axes[ax]
        bo = sum(base[k]["right"] for k in ks)
        co = sum(cand[k]["right"] for k in ks)
        print(f"  {ax:<28} {bo:>3}/{len(ks):<4} -> {co:>3}/{len(ks):<4}  ({co - bo:+d})")
    fixed = [k for k in shared if not base[k]["right"] and cand[k]["right"]]
    regressed = [k for k in shared if base[k]["right"] and not cand[k]["right"]]
    print(f"\n  Newly Fixed ({len(fixed)}): {', '.join(f'{c}[{s}]' for c, s in fixed[:15])}")
    print(f"  Regressions ({len(regressed)}): {', '.join(f'{c}[{s}]' for c, s in regressed[:15])}")


def analyze_live(paths: list[Path]) -> None:
    for p in paths:
        events: list[dict[str, Any]] = []
        skipped = 0
        for raw in p.read_text(errors="replace").splitlines():
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
                if isinstance(rec, dict):
                    events.append(rec)
            except json.JSONDecodeError:
                skipped += 1
        turns = [e for e in events if e.get("event") == "turn"]
        frames = [e for e in events if e.get("event") == "frame_read"]
        users = [e for e in events if e.get("event") == "user"]
        comps = [e for e in events if e.get("event") == "compaction"]
        refusals = [e for e in events if e.get("event") == "action_result" and e.get("status") == "refused"]
        end = next((e for e in reversed(events) if e.get("event") == "session_end"), {})
        dur_s = end.get("t_s") or max((e.get("t_s", 0.0) for e in events if isinstance(e.get("t_s"), (int, float))), default=0.0)

        def is_full_frame(f: dict[str, Any]) -> bool:
            lr = f.get("latest_region")
            if isinstance(lr, list) and len(lr) == 2 and lr[1] == [0, 0, 1000, 1000]:
                return True
            return lr is None and f.get("squares", 0) >= 850

        full_frames = [f for f in frames if is_full_frame(f)]
        cancels = [c for t in turns for c in t.get("cancelled", [])]
        tts_bad = [t for t in turns if t.get("tts_issues")]
        durs = [t["duration_s"] for t in turns if not t.get("quiet")]
        thinks = [t.get("opening", {}).get("thought", 0) for t in turns if isinstance(t.get("opening"), dict)]
        max_ctx = max((e.get("context_tokens", 0) for e in frames + turns), default=0)

        print(f"\n=== Live Session Trace: {p.name} ===")
        if skipped:
            print(f"  (note: skipped {skipped} truncated JSONL line(s))")
        print(f"  Duration: {dur_s:.1f}s | User utterances: {len(users)} | Model turns: {len(turns)} | Compactions: {len(comps)} | Peak ctx: {max_ctx} tok")
        print(f"  Frames read: {len(frames)} (full-screen: {len(full_frames)}) | Cancelled/repeat-guard: {len(cancels)} | Refused actions: {len(refusals)}")
        if durs:
            print(f"  Active turn duration: median {quantile(durs, 0.5):.2f}s, p90 {quantile(durs, 0.9):.2f}s, max {max(durs):.2f}s")
        if thinks:
            print(f"  Thought tokens:       median {quantile(thinks, 0.5):.0f}, p90 {quantile(thinks, 0.9):.0f}, max {max(thinks)}")
        if tts_bad:
            print(f"  TTS-issue turns ({len(tts_bad)}): {[t['tts_issues'] for t in tts_bad[:5]]}")

        flagged = [t for t in turns if t.get("cancelled") or t.get("tts_issues") or t.get("duration_s", 0) > 5.0]
        if flagged:
            print(f"\n  Flagged Turns ({len(flagged)}, showing up to 10):")
            for t in flagged[:10]:
                acts = [a["short"] for a in t.get("actions", [])]
                print(
                    f"    [t={t['t_s']:6.1f}s dur={t['duration_s']:.2f}s ctx={t['context_tokens']}] "
                    f"acts={acts} cancel={t.get('cancelled')} tts={t.get('tts_issues')} said={t.get('said', '')[:60]!r}"
                )


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze 8-axis eval traces, compare A/B runs, or inspect live JSONL traces.")
    ap.add_argument("target", nargs="?", type=Path, help="Eval trace directory or JSON file")
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("BASE", "CAND"), help="Compare two eval runs")
    ap.add_argument("--render-failures", type=Path, help="Render red/green visual click-error overlays into DIR")
    ap.add_argument("--assets", type=Path, help="Suite PNG directory (required with --render-failures)")
    ap.add_argument("--live", nargs="+", type=Path, help="Analyze one or more live session JSONL traces")
    args = ap.parse_args()

    if args.live:
        analyze_live(args.live)
        return 0
    if args.compare:
        compare_runs(args.compare[0], args.compare[1])
        return 0
    if not args.target:
        ap.error("provide an eval target path, --compare, or --live")

    rows = load_eval_steps(args.target)
    print_scorecard(rows, str(args.target))
    if args.render_failures:
        if not args.assets:
            ap.error("--render-failures requires --assets")
        n = render_failure_overlays(rows, args.assets, args.render_failures)
        print(f"\nrendered {n} visual failure overlays to {args.render_failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
