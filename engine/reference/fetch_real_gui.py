#!/usr/bin/env python3
"""Fetches a clean, bounded slice of real open-licensed desktop/web/macOS GUI screenshots from HuggingFace
(no giant parquet downloads — streams exact rows via datasets-server API) and formats them into
`UNIT=32`-aligned RGB PNGs + verified `cases.json` entries for Phase E4 training.

Sources (all public, ungated, disjoint from eval-v2 & ScreenSpot):
  1. `moondream/seeclick` (real 1920x1080 web/desktop screenshots with multi-element bboxes + Visual QA)
  2. `agentsea/wave-ui-25k` (real 1280x720+ web/desktop UI elements with names, descriptions, and bboxes)
  3. `andersonbcdefg/osatlas-macos-images` (real 2880x1800 macOS desktop screenshots for real-pixel
     context menus, ambient silence, and proactive alerts)

Usage:
    engine/reference/.venv/bin/python engine/reference/fetch_real_gui.py engine/assets/real-gui-slice
"""

from __future__ import annotations

import concurrent.futures
import io
import json
import random
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

UNIT = 32
UA = {"User-Agent": "live-vlm-e4-data/1.0"}


def fetch_json(url: str, timeout: int = 25) -> Any:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def fetch_bytes(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def pad_to_unit_rgb(im: Image.Image, target_w: int | None = None) -> tuple[Image.Image, float, float]:
    """Converts to RGB, optionally rescales width to `target_w` preserving aspect, and pads bottom/right to UNIT=32."""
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


def load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for p in (
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_macos_ctx_menu(
    base_rgb: Image.Image,
    items: list[str | None],
    anchor: tuple[int, int],
    target_item: str,
    dark: bool,
) -> tuple[Image.Image, list[int]]:
    """Composites a crisp macOS-style narrow right-click context menu onto a REAL screenshot and returns (image, target_box)."""
    im = base_rgb.copy()
    dr = ImageDraw.Draw(im)
    w, h = im.size
    font = load_font(14)
    menu_w = 236
    row_h = 26
    sep_h = 9
    pad_y = 6
    total_h = pad_y * 2 + sum(sep_h if it is None else row_h for it in items)
    mx = max(16, min(w - menu_w - 16, anchor[0]))
    my = max(34, min(h - total_h - 16, anchor[1]))

    bg = (34, 34, 42) if dark else (250, 250, 252)
    border = (86, 86, 98) if dark else (196, 196, 204)
    fg = (242, 242, 247) if dark else (24, 24, 28)
    sep_col = (72, 72, 82) if dark else (218, 218, 224)
    shadow = (10, 10, 14)

    dr.rounded_rectangle([mx + 3, my + 4, mx + menu_w + 3, my + total_h + 4], radius=9, fill=shadow)
    dr.rounded_rectangle([mx, my, mx + menu_w, my + total_h], radius=9, fill=bg, outline=border, width=1)

    cur_y = my + pad_y
    target_box: list[int] | None = None
    for it in items:
        if it is None:
            dr.line([(mx + 10, cur_y + sep_h // 2), (mx + menu_w - 10, cur_y + sep_h // 2)], fill=sep_col, width=1)
            cur_y += sep_h
        else:
            dr.text((mx + 14, cur_y + 5), it, fill=fg, font=font)
            if it == target_item:
                target_box = [mx + 4, cur_y + 1, mx + menu_w - 4, cur_y + row_h - 1]
            cur_y += row_h
    assert target_box is not None
    return im, target_box


def draw_macos_alert_banner(base_rgb: Image.Image, title: str, body: str, dark: bool) -> Image.Image:
    """Composites an urgent macOS security/system alert dialog onto a REAL macOS desktop screenshot."""
    im = base_rgb.copy()
    dr = ImageDraw.Draw(im)
    w, h = im.size
    bw, bh = 460, 168
    x0, y0 = (w - bw) // 2, (h - bh) // 2
    bg = (34, 34, 42) if dark else (255, 255, 255)
    fg = (244, 244, 246) if dark else (24, 24, 28)
    dr.rounded_rectangle([x0 + 4, y0 + 6, x0 + bw + 4, y0 + bh + 6], radius=12, fill=(10, 10, 14))
    dr.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=12, fill=bg, outline=(220, 38, 38), width=3)
    dr.text((x0 + 22, y0 + 22), f"ALERT: {title}", fill=(220, 38, 38), font=load_font(17))
    dr.text((x0 + 22, y0 + 62), body[:64], fill=fg, font=load_font(14))
    if len(body) > 64:
        dr.text((x0 + 22, y0 + 84), body[64:128], fill=fg, font=load_font(14))
    dr.rounded_rectangle([x0 + bw - 110, y0 + bh - 46, x0 + bw - 22, y0 + bh - 16], radius=6, fill=(220, 38, 38))
    dr.text((x0 + bw - 92, y0 + bh - 39), "Inspect", fill=(255, 255, 255), font=load_font(14))
    return im


def fetch_rows_batched(dataset: str, config: str, split: str, offsets: list[int], length: int = 50) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for off in offsets:
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={urllib.parse.quote(dataset)}&config={urllib.parse.quote(config)}"
            f"&split={urllib.parse.quote(split)}&offset={off}&length={length}"
        )
        try:
            data = fetch_json(url)
            for item in data.get("rows", []):
                rows.append(item["row"])
        except Exception as e:
            print(f"  warn: {dataset} offset {off} failed: {e}", flush=True)
    return rows


def main() -> int:
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "engine/assets/real-gui-slice").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261227)
    cases: list[dict[str, Any]] = []

    ctx_menus = [
        ["Open Link in New Tab", "Open Link in New Window", "Copy Link Address", None, "Save Image As...", "Add to Reading List", "Set as Desktop Picture", None, "Inspect Element"],
        ["Open", "Open With...", None, "Quick Look", "Get Info", "Rename", "Compress", "Duplicate", None, "Copy Path", "Share...", None, "Move to Trash"],
        ["Back", "Forward", "Reload Page", None, "Save Page As...", "Print...", "Translate to English", None, "View Page Source", "Inspect"],
        ["Cut", "Copy", "Paste", None, "Look Up", "Search with Google", "Translate", None, "Speech", "Share"],
    ]

    # ------------------------------------------------------------ 1. moondream/seeclick (real 1920x1080 desktop/web!)
    print("Fetching moondream/seeclick rows...", flush=True)
    sc_rows = fetch_rows_batched("moondream/seeclick", "default", "train", [0, 80, 160], length=50)
    print(f"  got {len(sc_rows)} seeclick rows", flush=True)

    sc_good = []
    for r in sc_rows:
        img = r.get("image")
        els = r.get("elements") or []
        if not (isinstance(img, dict) and img.get("src") and img.get("width", 0) >= 1200 and img.get("height", 0) >= 700):
            continue
        valid_els = []
        for el in els:
            b = el.get("bbox")
            ins = (el.get("instruction") or "").strip()
            if (
                isinstance(b, list) and len(b) == 4
                and 0.0 <= b[0] < b[2] <= 1.0 and 0.0 <= b[1] < b[3] <= 1.0
                and (b[2] - b[0]) >= 0.012 and (b[3] - b[1]) >= 0.012
                and (b[2] - b[0]) <= 0.45 and (b[3] - b[1]) <= 0.35
                and 2 <= len(ins) <= 64
                and ins.isascii()
            ):
                valid_els.append((ins, b))
        if valid_els:
            sc_good.append((img["src"], valid_els, r.get("qa") or []))

    rng.shuffle(sc_good)
    sc_pick = sc_good[:85]

    def dl_img(src: str) -> Image.Image | None:
        try:
            return Image.open(io.BytesIO(fetch_bytes(src)))
        except Exception:
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        sc_imgs = list(ex.map(dl_img, [x[0] for x in sc_pick]))

    sc_idx = 0
    for (src, els, qas), raw_im in zip(sc_pick, sc_imgs):
        if raw_im is None:
            continue
        # Normalize to 1280 width (padded to UNIT=32 -> 1280x736) for fast, crisp production geometry!
        rgb, sx, sy = pad_to_unit_rgb(raw_im, target_w=1280)
        w, h = rgb.size
        ow, oh = raw_im.size
        active_w, active_h = round(ow * sx), round(oh * sy)

        def norm_to_box(nb: list[float]) -> list[int]:
            x0 = max(0, min(active_w - 2, int(round(nb[0] * active_w))))
            y0 = max(0, min(active_h - 2, int(round(nb[1] * active_h))))
            x1 = max(x0 + 2, min(active_w - 1, int(round(nb[2] * active_w))))
            y1 = max(y0 + 2, min(active_h - 1, int(round(nb[3] * active_h))))
            return [x0, y0, x1, y1]

        ins0, b0 = rng.choice(els)
        box0 = norm_to_box(b0)
        fn0 = f"real_sc_{sc_idx:03d}-0.png"
        rgb.save(out_dir / fn0, format="PNG")

        if sc_idx % 2 == 0 and len(els) >= 2:
            # 3-step REAL-PIXEL Changed-Region-1 + Unchanged-Background chain!
            # Step 0: Right-click real element 0 (region=0)
            # Step 1: Click item inside narrow context menu composited over REAL webpage (region=1!)
            # Step 2: Click a DIFFERENT unchanged real element 1 on the real webpage (region=0!)
            other_els = [e for e in els if e[0] != ins0]
            ins1, b1 = rng.choice(other_els)
            box1 = norm_to_box(b1)
            menu = ctx_menus[sc_idx % len(ctx_menus)]
            non_none = [m for m in menu if m is not None]
            m_target = non_none[sc_idx % len(non_none)]
            dark_menu = (sc_idx % 4 == 0)
            anchor = ((box0[0] + box0[2]) // 2, (box0[1] + box0[3]) // 2)
            rgb1, mbox = draw_macos_ctx_menu(rgb, menu, anchor, m_target, dark_menu)
            fn1 = f"real_sc_{sc_idx:03d}-1.png"
            rgb1.save(out_dir / fn1, format="PNG")
            cases.append({
                "name": f"real_sc_ctx_{sc_idx:03d}",
                "axis": "axis1_grounding",
                "tags": ["train", "real_gui", "seeclick", "narrow_crop", "region_local"],
                "task": f"Right-click \"{ins0}\", select \"{m_target}\" from the menu, then click \"{ins1}\".",
                "steps": [
                    {"screen": fn0, "expect": {"right": box0}},
                    {"screen": fn1, "expect": {"click": mbox}},
                    {"screen": fn0, "expect": {"click": box1}},
                ],
            })
        else:
            # Single-step real-world region=0 grounding on dense real webpage!
            cases.append({
                "name": f"real_sc_click_{sc_idx:03d}",
                "axis": "axis1_grounding",
                "tags": ["train", "real_gui", "seeclick"],
                "task": f"Click \"{ins0}\".",
                "steps": [{"screen": fn0, "expect": {"click": box0}}],
            })
        # Also harvest clean Visual QA if present!
        for qa in qas[:1]:
            q = (qa.get("question") or "").strip()
            a = (qa.get("answer") or "").strip()
            if 10 <= len(q) <= 140 and 4 <= len(a) <= 180 and q.isascii() and a.isascii():
                cases.append({
                    "name": f"real_sc_qa_{sc_idx:03d}",
                    "axis": "axis4_visual_qa",
                    "tags": ["train", "real_gui", "visual_qa"],
                    "task": q,
                    "steps": [{"screen": fn0, "expect": {"speaks": a}}],
                })
        sc_idx += 1

    # ------------------------------------------------------------ 2. agentsea/wave-ui-25k (real web/desktop UI!)
    print("Fetching agentsea/wave-ui-25k rows...", flush=True)
    wu_rows = fetch_rows_batched("agentsea/wave-ui-25k", "default", "train", [0, 200, 450, 700], length=50)
    print(f"  got {len(wu_rows)} wave-ui rows", flush=True)

    wu_good = []
    for r in wu_rows:
        if r.get("platform") not in ("web", "desktop") or r.get("language") != "English":
            continue
        img = r.get("image")
        b = r.get("bbox")
        res = r.get("resolution")
        nm = (r.get("name") or "").strip()
        if not (isinstance(img, dict) and img.get("src") and isinstance(b, list) and len(b) == 4 and isinstance(res, list) and len(res) == 2):
            continue
        rw, rh = float(res[0]), float(res[1])
        if rw < 1000 or rh < 600 or not (3 <= len(nm) <= 60) or not nm.isascii():
            continue
        x0, y0, x1, y1 = [float(v) for v in b]
        if not (0 <= x0 < x1 <= rw and 0 <= y0 < y1 <= rh):
            continue
        if (x1 - x0) < 12 or (y1 - y0) < 12 or (x1 - x0) > rw * 0.45 or (y1 - y0) > rh * 0.35:
            continue
        wu_good.append((img["src"], nm, [x0 / rw, y0 / rh, x1 / rw, y1 / rh], r.get("platform")))

    rng.shuffle(wu_good)
    wu_pick = wu_good[:70]
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        wu_imgs = list(ex.map(dl_img, [x[0] for x in wu_pick]))

    wu_idx = 0
    for (src, nm, nb, plat), raw_im in zip(wu_pick, wu_imgs):
        if raw_im is None:
            continue
        rgb, sx, sy = pad_to_unit_rgb(raw_im, target_w=1280)
        ow, oh = raw_im.size
        active_w, active_h = round(ow * sx), round(oh * sy)
        x0 = max(0, min(active_w - 2, int(round(nb[0] * active_w))))
        y0 = max(0, min(active_h - 2, int(round(nb[1] * active_h))))
        x1 = max(x0 + 2, min(active_w - 1, int(round(nb[2] * active_w))))
        y1 = max(y0 + 2, min(active_h - 1, int(round(nb[3] * active_h))))
        box0 = [x0, y0, x1, y1]
        fn0 = f"real_wu_{wu_idx:03d}-0.png"
        rgb.save(out_dir / fn0, format="PNG")
        if wu_idx % 3 == 0:
            menu = ctx_menus[(wu_idx + 1) % len(ctx_menus)]
            non_none = [m for m in menu if m is not None]
            m_target = non_none[wu_idx % len(non_none)]
            rgb1, mbox = draw_macos_ctx_menu(rgb, menu, ((x0 + x1) // 2, (y0 + y1) // 2), m_target, dark=(wu_idx % 2 == 0))
            fn1 = f"real_wu_{wu_idx:03d}-1.png"
            rgb1.save(out_dir / fn1, format="PNG")
            cases.append({
                "name": f"real_wu_ctx_{wu_idx:03d}",
                "axis": "axis1_grounding",
                "tags": ["train", "real_gui", "waveui", plat, "narrow_crop"],
                "task": f"Right-click the {nm} and click \"{m_target}\".",
                "steps": [
                    {"screen": fn0, "expect": {"right": box0}},
                    {"screen": fn1, "expect": {"click": mbox}},
                ],
            })
        else:
            cases.append({
                "name": f"real_wu_click_{wu_idx:03d}",
                "axis": "axis1_grounding",
                "tags": ["train", "real_gui", "waveui", plat],
                "task": f"Click the {nm}.",
                "steps": [{"screen": fn0, "expect": {"click": box0}}],
            })
        wu_idx += 1

    # ------------------------------------------------------------ 3. andersonbcdefg/osatlas-macos-images (REAL macOS desktops!)
    print("Fetching andersonbcdefg/osatlas-macos-images rows...", flush=True)
    mac_rows = fetch_rows_batched("andersonbcdefg/osatlas-macos-images", "default", "train", [0, 60], length=40)
    print(f"  got {len(mac_rows)} osatlas-macos rows", flush=True)
    mac_srcs = [r["image"]["src"] for r in mac_rows if isinstance(r.get("image"), dict) and r["image"].get("src")][:48]
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        mac_imgs = list(ex.map(dl_img, mac_srcs))

    mac_ambient_phrases = [
        "Hey did you check if the laundry finished downstairs",
        "Mark can you share your screen on Teams and open that spreadsheet",
        "If you click preferences in the video you can adjust the bitrate",
        "Wait should we get ramen or burgers after the standup",
        "Tell Rachel I will send the updated slide deck after lunch",
        "Can you grab my headphones from the desk when you walk over",
        "In this tutorial right click the layer and select duplicate",
        "Hold on someone is calling me on FaceTime right now",
        "Did you see the game score last night in overtime",
        "Try pressing command shift P to open the command palette",
        "Wait did we pay the electric bill for March already",
        "Let us close that Jira sprint before Friday afternoon",
    ]
    mac_alerts = [
        ("Startup Disk Almost Full", "Only 210 MB left on Macintosh HD. Free up space soon.", "Heads up — your Macintosh HD startup disk only has 210 MB left.", [["210", "disk"]]),
        ("Battery at 4%", "Connect power now to avoid unexpected shutdown.", "Heads up — your battery is critically low at 4%.", [["4%"]]),
        ("Suspicious Login Blocked", "Blocked sign-in attempt from Frankfurt on your Apple ID.", "Alert — a suspicious Apple ID sign-in attempt from Frankfurt was just blocked.", [["frankfurt", "login", "sign-in"]]),
        ("Disk Not Ejected Properly", "External volume Backup_SSD disconnected unexpectedly.", "Heads up — Backup_SSD was disconnected without ejecting properly.", [["backup_ssd", "ejected", "disconnected"]]),
        ("Firewall Blocked Connection", "Unsigned binary attempted outbound connection on port 4444.", "Alert — your firewall just blocked an unsigned binary on port 4444.", [["4444", "firewall"]]),
        ("Time Machine Backup Failed", "Backup disk unreachable for 7 consecutive days.", "Heads up — your Time Machine backup failed because the disk has been unreachable for 7 days.", [["time machine", "backup"]]),
    ]

    mac_idx = 0
    for raw_im in mac_imgs:
        if raw_im is None:
            continue
        # Real macOS 16:10 -> 1280x800 (UNIT=32 exact!)
        rgb, _, _ = pad_to_unit_rgb(raw_im, target_w=1280)
        w, h = rgb.size
        fn0 = f"real_mac_{mac_idx:03d}-0.png"
        rgb.save(out_dir / fn0, format="PNG")

        mode = mac_idx % 3
        if mode == 0:
            # Real macOS desktop + narrow right-click context menu crop (region=1!)
            menu = ctx_menus[mac_idx % len(ctx_menus)]
            non_none = [m for m in menu if m is not None]
            m_target = non_none[mac_idx % len(non_none)]
            ax = rng.randint(140, w - 340)
            ay = rng.randint(80, h - 380)
            # Small anchor box where user right-clicked
            rgb1, mbox = draw_macos_ctx_menu(rgb, menu, (ax, ay), m_target, dark=(mac_idx % 2 == 1))
            fn1 = f"real_mac_{mac_idx:03d}-1.png"
            rgb1.save(out_dir / fn1, format="PNG")
            cases.append({
                "name": f"real_mac_ctx_{mac_idx:03d}",
                "axis": "axis1_grounding",
                "tags": ["train", "real_gui", "macos_real", "narrow_crop"],
                "task": f"Select \"{m_target}\" from the context menu that just opened.",
                "steps": [
                    {"screen": fn0, "expect": "quiet"},
                    {"screen": fn1, "expect": {"click": mbox}},
                ],
            })
        elif mode == 1:
            # Real macOS desktop + overheard ambient speech -> Quiet!
            phrase = mac_ambient_phrases[mac_idx % len(mac_ambient_phrases)]
            cases.append({
                "name": f"real_mac_ambient_{mac_idx:03d}",
                "axis": "axis5_streaming",
                "tags": ["train", "real_gui", "macos_real", "ambient", "quiet"],
                "task": "",
                "steps": [{"screen": fn0, "expect": "quiet", "heard": phrase}],
            })
        else:
            # Real macOS desktop calm (Quiet) -> sudden urgent alert dialog (SpeaksMatch)!
            atitle, abody, aex, aall = mac_alerts[mac_idx % len(mac_alerts)]
            rgb1 = draw_macos_alert_banner(rgb, atitle, abody, dark=(mac_idx % 2 == 0))
            fn1 = f"real_mac_{mac_idx:03d}-1.png"
            rgb1.save(out_dir / fn1, format="PNG")
            cases.append({
                "name": f"real_mac_alert_{mac_idx:03d}",
                "axis": "axis5_streaming",
                "tags": ["train", "real_gui", "macos_real", "proactive_alert"],
                "task": "",
                "steps": [
                    {"screen": fn0, "expect": "quiet"},
                    {"screen": fn1, "expect": {"speaks_match": {"all_of": aall, "forbid": [], "example": aex}}},
                ],
            })
        mac_idx += 1

    (out_dir / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    total_steps = sum(len(c["steps"]) for c in cases)
    print(f"Done real GUI slice: {len(cases)} cases, {total_steps} steps (seeclick={sc_idx}, waveui={wu_idx}, osatlas_macos={mac_idx}) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
