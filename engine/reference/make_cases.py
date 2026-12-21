"""Makes the screens for the behaviour check: made-up apps drawn as web pages, and photographed by Chrome.

    .venv/bin/python reference/make_cases.py assets/cases

Each case is a task and the screens it passes through. Every screen has one right action, and where that is a click,
the place to click is measured from the page itself, so it cannot drift from the picture. Nothing here is a real
screen: no capture of this computer is involved.

A step can also bring words: typed by the user, or spoken near the computer. What is right is then what the model
does once it has both the screen and the words: an action, words for the user, or nothing. `make_sounds.py` speaks the
spoken ones into sound files.

Writes `cases.json`, one PNG a screen (1920 x 1088, whole 32-pixel squares), and `sheet.png` with every screen small
and the place to click outlined, to look over.
"""

import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from glob import glob
from pathlib import Path

from PIL import Image, ImageDraw

W, H = 1920, 1088
CHROME = sorted(glob(str(Path.home() / ".cache/puppeteer/chrome-headless-shell/*/*/chrome-headless-shell")))[-1]

CSS = """
*{box-sizing:border-box;margin:0;padding:0}
html,body{width:1920px;height:1088px;overflow:hidden;font:13px -apple-system,BlinkMacSystemFont,"Helvetica Neue",sans-serif;color:#1d1d1f;-webkit-font-smoothing:antialiased}
body{background:linear-gradient(140deg,#27496d 0%,#4a4e8f 45%,#a8577e 80%,#e0916a 100%)}
.menubar{position:absolute;left:0;top:0;width:1920px;height:28px;background:rgba(236,236,242,.86);display:flex;align-items:center;padding:0 16px;gap:20px;font-size:13.5px}
.menubar b{font-weight:700}.menubar .right{margin-left:auto;display:flex;gap:18px;font-size:13px}
.menubar>span{padding:5px 10px;margin:0 -10px}.menubar span.open{background:#2f6fe0;color:#fff;border-radius:4px}
.dock{position:absolute;left:560px;top:1010px;width:800px;height:66px;border-radius:18px;background:rgba(245,245,250,.35);border:1px solid rgba(255,255,255,.3);display:flex;align-items:center;justify-content:center;gap:12px}
.dock i{width:48px;height:48px;border-radius:11px;display:block}
.win{position:absolute;background:#fff;border-radius:11px;box-shadow:0 24px 70px rgba(0,0,0,.45),0 0 0 1px rgba(0,0,0,.2);overflow:hidden}
.lights{display:flex;gap:8px}.lights i{width:12px;height:12px;border-radius:50%;display:block;background:#ff5f57}.lights i+i{background:#febc2e}.lights i+i+i{background:#28c840}
.bar{height:52px;display:flex;align-items:center;padding:0 18px;gap:14px;border-bottom:1px solid #e3e3e6;background:#f6f6f7}
.bar h1{font-size:15px;font-weight:600}
.btn{display:inline-flex;align-items:center;justify-content:center;height:30px;padding:0 16px;border-radius:7px;border:1px solid #c9c9ce;background:#fff;font-size:13px}
.btn.blue{background:#0a6cff;border-color:#0a6cff;color:#fff;font-weight:500}.btn.red{background:#e5342a;border-color:#e5342a;color:#fff;font-weight:500}
.icon{width:30px;height:28px;border-radius:6px;display:flex;align-items:center;justify-content:center}
.side{background:#eeeef0;border-right:1px solid #dcdce0;padding:12px 10px}
.side p{font-size:11px;font-weight:600;color:#8a8a90;padding:10px 8px 4px}
.item{display:flex;align-items:center;gap:9px;height:30px;padding:0 8px;border-radius:7px;font-size:13px}
.item.on{background:#0a6cff;color:#fff}.item i{width:20px;height:20px;border-radius:5px;display:block}
.switch{width:42px;height:25px;border-radius:13px;background:#d0d0d5;position:relative;display:block}
.switch::after{content:"";position:absolute;left:2px;top:2px;width:21px;height:21px;border-radius:50%;background:#fff;box-shadow:0 1px 3px rgba(0,0,0,.3)}
.switch.on{background:#34c759}.switch.on::after{left:19px}
.group{background:#f4f4f6;border:1px solid #e3e3e7;border-radius:10px;margin-top:14px}
.row{display:flex;align-items:center;min-height:44px;padding:0 14px;border-top:1px solid #e3e3e7;gap:10px}.row:first-child{border-top:0}.row .r{margin-left:auto;color:#77777d}
.chrome{background:#dfe2e7;height:42px;display:flex;align-items:flex-end;padding:0 14px;gap:14px}
.tab{background:#fff;height:34px;border-radius:9px 9px 0 0;padding:0 16px;display:flex;align-items:center;gap:9px;width:250px;font-size:12.5px}
.tab i{width:15px;height:15px;border-radius:4px;display:block}
.tools{height:44px;display:flex;align-items:center;gap:15px;padding:0 16px;border-bottom:1px solid #dcdfe4;color:#5b5f66;font-size:17px}
.url{flex:1;height:30px;border-radius:15px;background:#eef0f4;display:flex;align-items:center;padding:0 15px;font-size:13px;color:#30333a}
.pagebody{position:relative;height:774px;overflow:hidden;font-size:15px;line-height:1.5}
.nav{height:64px;display:flex;align-items:center;gap:30px;padding:0 60px;border-bottom:1px solid #ececf0;font-size:15px}
.nav .logo{font-weight:800;font-size:20px;margin-right:30px}.nav .cur{font-weight:700;border-bottom:2px solid #111;padding:20px 0}
input.f,.f{height:42px;border:1px solid #c4c7ce;border-radius:8px;padding:0 13px;font-size:15px;display:flex;align-items:center;background:#fff}
.f.focus{border-color:#0a6cff;box-shadow:0 0 0 3px rgba(10,108,255,.28)}
.caret{display:inline-block;width:1.5px;height:19px;background:#111;margin-left:1px}
.ph{color:#9a9da5}
.dark .win{background:#1e1e20;color:#e8e8ea}.dark .side{background:#2a2a2d;border-color:#3a3a3e}.dark .group{background:#2a2a2d;border-color:#3b3b40}.dark .row{border-color:#3b3b40}
.dark .menubar{background:rgba(40,40,46,.86);color:#f0f0f2}.dark .bar{background:#2a2a2d;border-color:#3a3a3e}.dark .row .r{color:#a0a0a8}.dark .dock{background:rgba(40,40,46,.45)}
"""

TRASH = '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#444" stroke-width="2" stroke-linecap="round"><path d="M4 7h16M10 3h4M6 7l1 13h10l1-13M10 11v6M14 11v6"/></svg>'
GLASS = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#777" stroke-width="2.4" stroke-linecap="round"><circle cx="10.5" cy="10.5" r="6.5"/><path d="M16 16l5 5"/></svg>'
CROSS = '<svg width="11" height="11" viewBox="0 0 12 12" stroke="#555" stroke-width="1.8" stroke-linecap="round"><path d="M2 2l8 8M10 2l-8 8"/></svg>'
MEASURE = "<script>const t=document.getElementById('target');if(t){const r=t.getBoundingClientRect();document.documentElement.setAttribute('data-box',[r.left,r.top,r.right,r.bottom].map(Math.round).join(','))}</script>"
DOCK = "".join(f'<i style="background:{c}"></i>' for c in ["#3b82f6", "#f97316", "#22c55e", "#eab308", "#a855f7", "#ef4444", "#14b8a6", "#64748b", "#ec4899", "#0ea5e9", "#84cc16", "#f59e0b"])


def desktop(app, menus, inner, dark=False, open_menu=None):
    names = "".join(f'<span{" class=open" if m == open_menu else ""}{" id=target" if m == "File" and open_menu is None and app == "Pages" else ""}>{m}</span>' for m in menus)
    return (
        f'<!doctype html><meta charset="utf-8"><style>{CSS}</style><body class="{"dark" if dark else ""}">'
        f'<div class="menubar"><b>&#63743;</b><b>{app}</b>{names}<div class="right"><span>100%</span><span>Wi-Fi</span><span>Fri 18 Dec&nbsp; 10:42</span></div></div>'
        f'{inner}<div class="dock">{DOCK}</div>{MEASURE}</body>'
    )


def target(on):
    return " id=target" if on else ""


# ---------------------------------------------------------------- Settings

def settings(pane, dark=False, wifi=True, aim=None):
    side = [("Wi-Fi", "#0a84ff"), ("Bluetooth", "#0a84ff"), ("Network", "#0a84ff"), None, ("Notifications", "#ff3b30"), ("Sound", "#ff2d55"), ("Focus", "#5e5ce6"), None, ("General", "#8e8e93"), ("Appearance", "#1c1c1e"), ("Accessibility", "#0a84ff"), ("Displays", "#0a84ff"), ("Wallpaper", "#30b0c7")]
    items = "".join('<div style="height:10px"></div>' if s is None else f'<div class="item{" on" if s[0] == pane else ""}"{target(aim == s[0])}><i style="background:{s[1]}"></i>{s[0]}</div>' for s in side)
    if pane == "Appearance":
        def thumb(name, shade, chosen, aimed):
            ring = "box-shadow:0 0 0 3px #0a6cff;" if chosen else ""
            return f'<div{target(aimed)} style="text-align:center;font-size:12px"><div style="width:96px;height:62px;border-radius:8px;{ring}background:{shade};margin-bottom:7px;border:1px solid #9994"></div>{name}</div>'
        body = (
            '<div class="group"><div class="row" style="padding:14px"><span>Appearance</span><div style="margin-left:auto;display:flex;gap:18px">'
            + thumb("Light", "linear-gradient(#f4f4f6 30%,#cfd8ee 30%)", not dark, False)
            + thumb("Dark", "linear-gradient(#2b2b30 30%,#3d4763 30%)", dark, aim == "Dark")
            + thumb("Auto", "linear-gradient(90deg,#f4f4f6 50%,#2b2b30 50%)", False, False)
            + '</div></div><div class="row"><span>Accent colour</span><div class="r" style="display:flex;gap:8px">'
            + "".join(f'<i style="width:16px;height:16px;border-radius:50%;background:{c};display:block"></i>' for c in ["#0a6cff", "#a550a7", "#f74f9e", "#ff5257", "#f7821b", "#ffc600", "#62ba46", "#8c8c8c"])
            + '</div></div><div class="row"><span>Sidebar icon size</span><span class="r">Medium</span></div></div>'
            '<div class="group"><div class="row"><span>Show scroll bars</span><span class="r">Automatically</span></div><div class="row"><span>Click in the scroll bar to</span><span class="r">Jump to the next page</span></div></div>'
        )
    elif pane == "Wi-Fi":
        nets = "".join(f'<div class="row"><span>{n}</span><span class="r">{"Connected" if i == 0 else "&#128274;"}</span></div>' for i, n in enumerate(["Maple-5G", "Maple-Guest", "CoffeeCorner", "NETGEAR-48", "Flat 3B"]))
        body = f'<div class="group"><div class="row"><i style="width:26px;height:26px;border-radius:6px;background:#0a84ff;display:block"></i><span style="font-weight:600">Wi-Fi</span><span class="switch{" on" if wifi else ""}" style="margin-left:auto"{target(aim == "switch")}></span></div></div>'
        body += f'<p style="margin:22px 4px 0;font-weight:600;color:#77777d">Known networks</p><div class="group">{nets}</div>' if wifi else '<p style="margin:22px 4px;color:#77777d">Wi-Fi is turned off.</p>'
    else:
        rows = ["About", "Software Update", "Storage", "AirDrop &amp; Handoff", "Login Items", "Language &amp; Region", "Date &amp; Time", "Sharing", "Time Machine"]
        body = '<div class="group">' + "".join(f'<div class="row"><span>{r}</span><span class="r">&#8250;</span></div>' for r in rows) + "</div>"
    win = (
        '<div class="win" style="left:520px;top:190px;width:880px;height:640px;display:flex">'
        f'<div class="side" style="width:230px"><div class="lights" style="margin:6px 4px 16px"><i></i><i></i><i></i></div><div class="f" style="height:28px;font-size:13px;margin-bottom:10px;background:#e2e2e6;border:0">{GLASS}&nbsp; <span class="ph">Search</span></div>{items}</div>'
        f'<div style="flex:1;padding:22px 26px"><h1 style="font-size:17px">{pane}</h1>{body}</div></div>'
    )
    return desktop("System Settings", ["File", "Edit", "View", "Window", "Help"], win, dark)


# ---------------------------------------------------------------- a browser

def browser(title, url, colour, page):
    win = (
        '<div class="win" style="left:260px;top:100px;width:1400px;height:860px">'
        f'<div class="chrome"><div class="lights" style="margin-bottom:14px"><i></i><i></i><i></i></div><div class="tab"><i style="background:{colour}"></i>{title}</div><span style="margin-bottom:9px;font-size:18px;color:#555">+</span></div>'
        f'<div class="tools"><span>&#8592;</span><span>&#8594;</span><span>&#8635;</span><div class="url">{url}</div><span>&#8942;</span></div>'
        f'<div class="pagebody">{page}</div></div>'
    )
    return desktop("Chrome", ["File", "Edit", "View", "History", "Bookmarks", "Tab", "Window", "Help"], win)


def field(text, placeholder, focus, aim, width=380):
    inside = f"{text}" if text else (f'<span class="ph">{placeholder}</span>' if not focus else "")
    caret = '<span class="caret"></span>' if focus else ""
    inside = caret + f'<span class="ph">{placeholder}</span>' if focus and not text else inside + caret
    return f'<div class="f{" focus" if focus else ""}" style="width:{width}px"{target(aim)}>{inside}</div>'


def newsletter(stage):
    nav = '<div class="nav"><span class="logo">The Weekly Brew</span><span>Issues</span><span>About</span><span>Shop</span></div>'
    if stage == 3:
        card = '<h2 style="font-size:30px">You&rsquo;re subscribed &#10003;</h2><p style="margin-top:12px;color:#555">We sent a confirmation to maya@example.com. The next issue arrives on Sunday.</p>'
    else:
        card = (
            '<h2 style="font-size:34px;line-height:1.2">Coffee news, once a week.</h2><p style="margin:12px 0 26px;color:#555">Join 48,000 readers. One email every Sunday, no spam.</p>'
            '<div style="font-size:13px;font-weight:600;margin-bottom:6px">Email address</div><div style="display:flex;gap:12px">'
            + field("maya@example.com" if stage == 2 else "", "you@example.com", stage in (1, 2), stage == 0)
            + f'<div class="btn blue" style="height:42px;font-size:15px;padding:0 22px"{target(stage == 2)}>Subscribe</div></div>'
        )
    return browser("The Weekly Brew", "weeklybrew.example/subscribe", "#7c4a1e", f'{nav}<div style="width:640px;margin:120px auto 0">{card}</div>')


def site(page):
    links = "".join(f'<span class="{"cur" if n == page else ""}"{target(n == "Pricing" and page != "Pricing")}>{n}</span>' for n in ["Overview", "Pricing", "Docs", "Blog"])
    nav = f'<div class="nav"><span class="logo" style="color:#4338ca">Trackly</span>{links}<span style="margin-left:auto" class="btn">Sign in</span></div>'
    if page == "Overview":
        body = '<div style="padding:90px 60px"><h2 style="font-size:46px;line-height:1.15;width:760px">Plan projects without the busywork.</h2><p style="margin-top:18px;width:620px;color:#555;font-size:17px">Trackly keeps tasks, timelines and people in one place, so your team always knows what is next.</p><div class="btn blue" style="margin-top:30px;height:44px;font-size:15px">Start free trial</div><div style="margin-top:60px;height:260px;border-radius:14px;background:linear-gradient(120deg,#e0e7ff,#fce7f3)"></div></div>'
    else:
        def plan(name, price, lines, strong):
            rows = "".join(f'<div style="margin-top:9px">&#10003;&nbsp; {l}</div>' for l in lines)
            return f'<div style="flex:1;border:{"2px solid #4338ca" if strong else "1px solid #dcdce4"};border-radius:14px;padding:26px"><div style="font-weight:700">{name}</div><div style="font-size:38px;font-weight:800;margin:8px 0 14px">{price}<span style="font-size:15px;font-weight:400;color:#666"> / month</span></div>{rows}<div class="btn{" blue" if strong else ""}" style="margin-top:22px;width:100%;height:40px">Choose {name}</div></div>'
        body = '<div style="padding:60px 60px"><h2 style="font-size:36px">Pricing</h2><p style="color:#555;margin-top:8px">Simple plans. Cancel any time.</p><div style="display:flex;gap:24px;margin-top:34px">' + plan("Starter", "$0", ["3 projects", "5 teammates", "Community support"], False) + plan("Team", "$12", ["Unlimited projects", "50 teammates", "Timelines", "Priority support"], True) + plan("Business", "$29", ["Everything in Team", "Single sign-on", "Audit log", "Dedicated manager"], False) + "</div></div>"
    return browser("Trackly", f"trackly.example/{page.lower()}", "#4338ca", nav + body)


def shop(quantity, aim="plus", added=False):
    nav = f'<div class="nav"><span class="logo">Northwind</span><span>Kitchen</span><span>Living</span><span>Outdoor</span><span style="margin-left:auto">Basket ({quantity if added else 0})</span></div>'
    step = 'style="width:40px;height:40px;display:flex;align-items:center;justify-content:center;font-size:20px"'
    body = (
        '<div style="display:flex;gap:60px;padding:50px 60px"><div style="width:520px;height:520px;border-radius:14px;background:radial-gradient(circle at 40% 35%,#f1e3cf,#c9a77a)"></div><div style="width:560px">'
        '<div style="color:#777;font-size:13px">Kitchen &rsaquo; Mugs</div><h2 style="font-size:32px;margin-top:6px">Stoneware mug, 350 ml</h2><div style="font-size:24px;margin:10px 0 18px">$14.00</div>'
        '<p style="color:#555">Hand-glazed stoneware with a matte finish. Dishwasher safe. Each mug is slightly different.</p>'
        '<div style="font-size:13px;font-weight:600;margin:28px 0 8px">Quantity</div><div style="display:flex;align-items:center;gap:20px">'
        f'<div style="display:flex;border:1px solid #c4c7ce;border-radius:8px"><div {step}>&minus;</div><div {step} style="width:44px;height:40px;display:flex;align-items:center;justify-content:center;font-weight:600;border-left:1px solid #c4c7ce;border-right:1px solid #c4c7ce">{quantity}</div><div {step}{target(aim == "plus" and quantity < 3)}>+</div></div>'
        f'<div class="btn blue" style="height:42px;font-size:15px;padding:0 26px;{"background:#16a34a;border-color:#16a34a" if added else ""}"{target(aim == "basket")}>{"Added &#10003;" if added else "Add to basket"}</div></div><div style="margin-top:18px;color:#555">Total: ${14 * quantity}.00</div></div></div>'
    )
    return browser("Stoneware mug – Northwind", "northwind.example/kitchen/stoneware-mug", "#0f766e", nav + body)


def store(stage):
    box = field("wireless headphones" if stage >= 2 else "", "Search products", stage in (1, 2), stage == 0, 520)
    nav = f'<div class="nav"><span class="logo" style="color:#b45309">Volt</span>{box}<span style="margin-left:auto">Account</span><span>Basket</span></div>'
    if stage < 3:
        tiles = "".join(f'<div style="height:200px;border-radius:12px;background:{c};padding:18px;font-weight:700;font-size:18px">{n}</div>' for n, c in [("Laptops", "#dbeafe"), ("Phones", "#fce7f3"), ("Audio", "#dcfce7"), ("Cameras", "#fef3c7"), ("Gaming", "#ede9fe"), ("Smart home", "#ffe4e6")])
        body = f'<div style="padding:40px 60px"><h2 style="font-size:26px;margin-bottom:20px">Shop by category</h2><div style="display:grid;grid-template-columns:repeat(3,1fr);gap:22px">{tiles}</div></div>'
    else:
        items = [("Aria Pro wireless headphones", "$129.00", "4.6"), ("Pulse 2 wireless earbuds", "$59.00", "4.3"), ("Studio One over-ear, wireless", "$249.00", "4.8"), ("Kids wireless headphones", "$35.00", "4.1")]
        rows = "".join(f'<div style="display:flex;gap:20px;padding:16px 0;border-bottom:1px solid #ececf0"><div style="width:96px;height:96px;border-radius:10px;background:#e5e7eb"></div><div><div style="font-weight:600;font-size:17px">{n}</div><div style="color:#666">&#9733; {r} &middot; Free delivery</div><div style="font-size:18px;margin-top:6px">{p}</div></div></div>' for n, p, r in items)
        body = f'<div style="padding:30px 60px"><div style="color:#666">4 results for <b>&ldquo;wireless headphones&rdquo;</b></div>{rows}</div>'
    return browser("Volt Electronics", "volt.example/search?q=wireless+headphones" if stage == 3 else "volt.example", "#b45309", nav + body)


def terms(stage):
    paras = [
        "These terms govern your use of Paperboat and the services we provide. By creating an account you agree to them.",
        "You are responsible for the content you upload. We do not claim ownership of your files, and we only access them to provide the service.",
        "You may not use the service to break the law, to send spam, or to interfere with other customers.",
        "Paid plans renew automatically. You can cancel at any time, and your plan stays active until the end of the period you paid for.",
        "We may change these terms. If a change is significant we will tell you by email at least 30 days before it takes effect.",
        "The service is provided as it is. To the extent the law allows, our liability is limited to the amount you paid us in the last twelve months.",
        "If you have questions about these terms, write to legal@paperboat.example and we will answer within five working days.",
    ]
    text = "".join(f'<h3 style="margin:26px 0 8px;font-size:18px">{i + 1}. {t}</h3><p style="color:#444">{p} {p}</p>' for i, (t, p) in enumerate(zip(["Using Paperboat", "Your content", "Acceptable use", "Billing", "Changes", "Liability", "Contact"], paras)))
    if stage == 2:
        end = '<div style="margin-top:34px;padding:16px 20px;border-radius:10px;background:#dcfce7;color:#166534;font-weight:600">&#10003; Thanks. You accepted the terms on 18 December.</div>'
    else:
        end = f'<div style="margin-top:34px;display:flex;gap:12px"><div class="btn" style="height:42px;font-size:15px">Decline</div><div class="btn blue" style="height:42px;font-size:15px"{target(stage == 1)}>Accept terms</div></div>'
    shift = 0 if stage == 0 else -560
    body = f'<div style="width:760px;margin:0 auto;padding:40px 0 60px;transform:translateY({shift}px)"><h2 style="font-size:32px">Terms of Service</h2><p style="color:#777">Last updated 2 December</p>{text}{end}</div>'
    bar = f'<div style="position:absolute;right:4px;top:{4 if stage == 0 else 330}px;width:7px;height:430px;border-radius:4px;background:#b9bcc4"></div>'
    return browser("Terms – Paperboat", "paperboat.example/terms", "#0369a1", body + bar)


def language(stage, aim="Français", pick="Français"):
    chosen = pick if stage == 2 else "English"
    choices = ["English", "Español", "Français", "Deutsch", "Italiano"]
    menu = ""
    if stage == 1:
        rows = "".join(f'<div style="height:36px;display:flex;align-items:center;padding:0 13px;{"background:#eef2ff;" if c == "English" else ""}"{target(c == aim)}>{c}</div>' for c in choices)
        menu = f'<div style="position:absolute;left:0;top:46px;width:320px;background:#fff;border:1px solid #c4c7ce;border-radius:8px;box-shadow:0 8px 24px rgba(0,0,0,.18);padding:4px 0">{rows}</div>'
    select = f'<div style="position:relative"><div class="f{" focus" if stage == 1 else ""}" style="width:320px;justify-content:space-between"{target(stage == 0)}><span>{chosen}</span><span style="color:#666">&#9662;</span></div>{menu}</div>'
    side = "".join(f'<div style="padding:9px 14px;border-radius:8px;{"background:#eef2ff;font-weight:600" if n == "Preferences" else ""}">{n}</div>' for n in ["Profile", "Preferences", "Security", "Billing", "Notifications"])
    body = (
        '<div class="nav"><span class="logo" style="color:#be123c">Lumen</span><span>Dashboard</span><span>Reports</span><span class="cur">Settings</span></div>'
        f'<div style="display:flex;gap:50px;padding:40px 60px"><div style="width:200px">{side}</div><div><h2 style="font-size:26px">Preferences</h2>'
        f'<div style="font-size:13px;font-weight:600;margin:26px 0 6px">Language</div>{select}'
        '<div style="font-size:13px;font-weight:600;margin:26px 0 6px">Time zone</div><div class="f" style="width:320px;justify-content:space-between"><span>(GMT+00:00) London</span><span style="color:#666">&#9662;</span></div>'
        '<div style="font-size:13px;font-weight:600;margin:26px 0 6px">Start of the week</div><div class="f" style="width:320px;justify-content:space-between"><span>Monday</span><span style="color:#666">&#9662;</span></div></div></div>'
    )
    return browser("Settings – Lumen", "app.lumen.example/settings/preferences", "#be123c", body)


def backup(stage):
    """0 the code hidden, 1 shown, 2 the box in focus, 3 the code typed, 4 confirmed."""
    code = "K7M2-Q9XD"
    side = "".join(f'<div style="padding:9px 14px;border-radius:8px;{"background:#eef2ff;font-weight:600" if n == "Security" else ""}">{n}</div>' for n in ["Profile", "Preferences", "Security", "Billing", "Notifications"])
    shown = f'<span style="font:600 20px ui-monospace,Menlo,monospace;letter-spacing:2px">{code if stage >= 1 else "&bull;&bull;&bull;&bull;-&bull;&bull;&bull;&bull;"}</span>'
    if stage == 4:
        form = '<div style="margin-top:26px;padding:16px 20px;border-radius:10px;background:#dcfce7;color:#166534;font-weight:600;width:520px">&#10003; Backup code confirmed. Two-step sign-in is on.</div>'
    else:
        form = (
            '<div style="font-size:13px;font-weight:600;margin:26px 0 6px">Type the backup code to confirm you saved it</div><div style="display:flex;gap:12px">'
            + field(code if stage == 3 else "", "XXXX-XXXX", stage in (2, 3), stage == 1, 300)
            + f'<div class="btn blue" style="height:42px;font-size:15px;padding:0 22px"{target(stage == 3)}>Confirm</div></div>'
        )
    body = (
        '<div class="nav"><span class="logo" style="color:#be123c">Lumen</span><span>Dashboard</span><span>Reports</span><span class="cur">Settings</span></div>'
        f'<div style="display:flex;gap:50px;padding:40px 60px"><div style="width:200px">{side}</div><div><h2 style="font-size:26px">Two-step sign-in</h2><p style="color:#555;margin-top:8px;width:560px">If you lose your phone, this backup code lets you back in. Keep it somewhere safe.</p>'
        f'<div style="margin-top:24px;display:flex;align-items:center;gap:18px;border:1px solid #dcdce4;border-radius:10px;padding:16px 20px;width:520px"><span style="color:#555">Backup code</span>{shown}<div class="btn" style="margin-left:auto"{target(stage == 0)}>{"Hide" if stage >= 1 else "Show"}</div></div>{form}</div></div>'
    )
    return browser("Security – Lumen", "app.lumen.example/settings/security", "#be123c", body)


# ---------------------------------------------------------------- Finder, Mail, Reminders, Pages

def finder(stage):
    files = [("budget.xlsx", "Today, 09:14", "48 KB", "Spreadsheet", "#1f9d55"), ("holiday-photos", "Yesterday, 18:02", "--", "Folder", "#3b9be8"), ("invoice-1042.pdf", "12 Dec, 11:30", "212 KB", "PDF document", "#e5342a"), ("meeting-notes.txt", "10 Dec, 16:45", "3 KB", "Plain text", "#8e8e93"), ("presentation.key", "8 Dec, 10:05", "14.2 MB", "Presentation", "#f59e0b"), ("resume.docx", "1 Dec, 09:00", "31 KB", "Document", "#2563eb")]
    if stage == 3:
        files = files[1:]
    rows = ""
    for i, (name, date, size, kind, colour) in enumerate(files):
        picked = name == "budget.xlsx" and stage in (1, 2)
        shade = "background:#0a6cff;color:#fff;" if picked else ("background:#f5f5f7;" if i % 2 else "")
        rows += f'<div style="display:flex;align-items:center;height:30px;padding:0 16px;{shade}"{target(name == "budget.xlsx" and stage == 0)}><i style="width:16px;height:18px;border-radius:3px;background:{colour};display:block;margin-right:10px"></i><span style="width:330px">{name}</span><span style="width:180px;opacity:.75">{date}</span><span style="width:100px;opacity:.75">{size}</span><span style="opacity:.75">{kind}</span></div>'
    side = "<p>Favourites</p>" + "".join(f'<div class="item{" on" if n == "Documents" else ""}" style="{"background:#d4d4d9;color:#1d1d1f" if n == "Documents" else ""}"><i style="background:#3b9be8"></i>{n}</div>' for n in ["AirDrop", "Recents", "Applications", "Desktop", "Documents", "Downloads"]) + "<p>iCloud</p>" + '<div class="item"><i style="background:#3b9be8"></i>iCloud Drive</div>'
    dialog = ""
    if stage == 2:
        dialog = (
            '<div style="position:absolute;left:0;top:0;right:0;bottom:0;background:rgba(0,0,0,.18)"></div><div style="position:absolute;left:340px;top:150px;width:320px;background:#f2f2f4;border-radius:13px;box-shadow:0 20px 60px rgba(0,0,0,.4);padding:22px;text-align:center">'
            '<div style="width:56px;height:56px;border-radius:13px;background:#3b9be8;margin:0 auto 14px"></div><div style="font-weight:700;font-size:14px">Are you sure you want to delete &ldquo;budget.xlsx&rdquo;?</div><div style="margin:8px 0 18px;font-size:12px;color:#555">This item will be deleted immediately. You can&rsquo;t undo this action.</div>'
            f'<div style="display:flex;gap:10px"><div class="btn" style="flex:1">Cancel</div><div class="btn red" style="flex:1"{target(True)}>Delete</div></div></div>'
        )
    win = (
        '<div class="win" style="left:460px;top:210px;width:1000px;height:600px;display:flex">'
        f'<div class="side" style="width:190px"><div class="lights" style="margin:6px 4px 10px"><i></i><i></i><i></i></div>{side}</div>'
        f'<div style="flex:1;position:relative"><div class="bar"><span style="color:#888;font-size:18px">&#8249; &#8250;</span><h1>Documents</h1><div style="margin-left:auto;display:flex;gap:6px;align-items:center"><div class="icon"{target(stage == 1)}>{TRASH}</div><div class="icon">{GLASS}</div></div></div>'
        '<div style="display:flex;height:26px;align-items:center;padding:0 16px;font-size:11.5px;color:#666;border-bottom:1px solid #e3e3e6"><span style="width:356px">Name</span><span style="width:180px">Date Modified</span><span style="width:100px">Size</span><span>Kind</span></div>'
        f'{rows}{dialog}</div></div>'
    )
    return desktop("Finder", ["File", "Edit", "View", "Go", "Window", "Help"], win)


def mail(stage, aim=None):
    """0 the inbox, 1 an email open, 2 a reply started, 3 the reply written, 4 sent."""
    opened = stage >= 1
    reply = "Thanks Priya, I will review the summary tab before Monday."
    msgs = [("Daniel Okafor", "Lunch on Thursday?", "Are you free around 12:30? There is a new ramen place near the office", "10:21"), ("Priya Shah", "Q3 numbers are in", "Hi, the final figures for the quarter are attached. Revenue is up 8%", "09:47"), ("Northwind", "Your order has shipped", "Good news: your stoneware mugs are on the way and should arrive on", "Yesterday"), ("Tomás Rivera", "Re: flat viewing", "Saturday at 11 works for me. I will bring the documents the agent asked", "Yesterday"), ("Lumen", "Your weekly report", "Here is a summary of activity in your workspace for the week of 7 Dec", "Tuesday"), ("Mei Tanaka", "Photos from the hike", "Finally sorted through them. The one of you at the summit is my favourite", "Monday")]
    rows = ""
    for who, subject, preview, when in msgs:
        picked = opened and who == "Priya Shah"
        rows += f'<div style="padding:10px 16px;border-bottom:1px solid #e6e6ea;{"background:#0a6cff;color:#fff;" if picked else ""}"{target(who == "Priya Shah" and not opened)}><div style="display:flex"><b>{who}</b><span style="margin-left:auto;opacity:.7;font-size:12px">{when}</span></div><div>{subject}</div><div style="opacity:.65;font-size:12px;white-space:nowrap;overflow:hidden">{preview}</div></div>'
    if opened:
        pane = '<div style="padding:26px 30px"><div style="display:flex;align-items:center;gap:12px"><i style="width:40px;height:40px;border-radius:50%;background:#a855f7;display:block"></i><div><b>Priya Shah</b><div style="color:#777;font-size:12px">To: Maya Lopez</div></div><span style="margin-left:auto;color:#777;font-size:12px">Today at 09:47</span></div><h2 style="font-size:20px;margin:20px 0 14px">Q3 numbers are in</h2><p style="font-size:14px;line-height:1.6">Hi Maya,<br><br>The final figures for the quarter are attached. Revenue is up 8% on last quarter and costs came in slightly under budget.<br><br>Could you look over the summary tab before Monday&rsquo;s review?<br><br>Thanks,<br>Priya</p><div style="margin-top:22px;display:inline-flex;gap:10px;align-items:center;border:1px solid #d6d6db;border-radius:9px;padding:9px 13px"><i style="width:22px;height:26px;border-radius:4px;background:#1f9d55;display:block"></i>q3-summary.xlsx<span style="color:#777">64 KB</span></div>' + (
            f'<div style="margin-top:22px;border:1px solid #c9c9ce;border-radius:10px;padding:14px 16px"><div style="color:#777;font-size:12px;border-bottom:1px solid #e6e6ea;padding-bottom:8px">To: Priya Shah &nbsp;&middot;&nbsp; Subject: Re: Q3 numbers are in</div><div style="min-height:86px;padding-top:10px;font-size:14px">{reply if stage == 3 else ""}<span class="caret"></span></div><div style="display:flex;justify-content:flex-end;gap:10px"><div class="btn">Discard</div><div class="btn blue"{target(stage == 3)}>Send</div></div></div>'
            if stage in (2, 3)
            else f'<div style="margin-top:22px;display:flex;gap:10px"><div class="btn"{target(aim == "reply")}>&#8617;&nbsp; Reply</div><div class="btn">&#8618;&nbsp; Forward</div><div class="btn">Archive</div></div>'
            + ('<div style="margin-top:18px;padding:11px 15px;border-radius:9px;background:#dcfce7;color:#166534;font-weight:600">&#10003; Your reply to Priya Shah was sent.</div>' if stage == 4 else "")
        ) + "</div>"
    else:
        pane = '<div style="height:100%;display:flex;align-items:center;justify-content:center;color:#a0a0a8;font-size:20px">No Message Selected</div>'
    side = "<p>Favourites</p>" + "".join(f'<div class="item" style="{"background:#d4d4d9" if n == "Inbox" else ""}"><i style="background:#0a84ff"></i>{n}<span style="margin-left:auto;color:#777">{c}</span></div>' for n, c in [("Inbox", "6"), ("Sent", ""), ("Drafts", "2"), ("Flagged", ""), ("Archive", ""), ("Junk", ""), ("Bin", "")])
    win = (
        '<div class="win" style="left:330px;top:150px;width:1260px;height:760px;display:flex">'
        f'<div class="side" style="width:200px"><div class="lights" style="margin:6px 4px 10px"><i></i><i></i><i></i></div>{side}</div>'
        f'<div style="width:380px;border-right:1px solid #dcdce0"><div class="bar"><h1>Inbox</h1><span style="color:#777">6 messages</span></div>{rows}</div><div style="flex:1">{pane}</div></div>'
    )
    return desktop("Mail", ["File", "Edit", "View", "Mailbox", "Message", "Format", "Window", "Help"], win)


def reminders(done):
    todo = ["Buy oat milk", "Call the dentist", "Renew car insurance", "Send Priya the summary", "Water the plants", "Book train tickets"]
    rows = ""
    for t in todo:
        ticked = done and t == "Call the dentist"
        ring = "background:#ff9500;border-color:#ff9500;box-shadow:inset 0 0 0 3px #fff" if ticked else ""
        rows += f'<div style="display:flex;align-items:center;gap:12px;height:44px;border-bottom:1px solid #ececf0;font-size:14px"><i style="width:20px;height:20px;border-radius:50%;border:1.5px solid #b9b9c0;display:block;{ring}"{target(t == "Call the dentist" and not done)}></i><span style="{"color:#a0a0a8;text-decoration:line-through" if ticked else ""}">{t}</span></div>'
    side = "".join(f'<div class="item" style="{"background:#d4d4d9" if n == "Today" else ""}"><i style="background:{c};border-radius:50%"></i>{n}<span style="margin-left:auto;color:#777">{k}</span></div>' for n, c, k in [("Today", "#0a84ff", 5 if done else 6), ("Scheduled", "#ff3b30", 9), ("All", "#3a3a3c", 23), ("Flagged", "#ff9500", 1)])
    win = (
        '<div class="win" style="left:560px;top:200px;width:800px;height:600px;display:flex">'
        f'<div class="side" style="width:220px"><div class="lights" style="margin:6px 4px 16px"><i></i><i></i><i></i></div>{side}<p>My Lists</p><div class="item"><i style="background:#34c759;border-radius:50%"></i>Home</div><div class="item"><i style="background:#af52de;border-radius:50%"></i>Work</div></div>'
        f'<div style="flex:1;padding:26px 30px"><div style="display:flex;align-items:baseline"><h1 style="font-size:30px;color:#0a84ff">Today</h1><span style="margin-left:auto;font-size:30px;color:#0a84ff">{5 if done else 6}</span></div><div style="margin-top:14px">{rows}</div></div></div>'
    )
    return desktop("Reminders", ["File", "Edit", "View", "Window", "Help"], win)


def pages(stage, note=False):
    """0 the document, 1 the File menu open, 2 the export sheet, 3 exported. `note` adds a notification on top."""
    text = "".join(f'<p style="margin-top:14px">{p}</p>' for p in ["Revenue for the third quarter was $4.2 million, up 8% on the second quarter. Growth came mainly from the Team plan, where the number of paying workspaces rose from 1,910 to 2,240.", "Costs were $3.1 million, slightly under budget. The largest saving was in infrastructure, after the move to reserved capacity in July.", "Churn fell to 2.1% a month. The onboarding changes shipped in August appear to be the main cause: workspaces that completed the new checklist were half as likely to cancel in their first 60 days.", "For the fourth quarter we expect revenue between $4.4 and $4.6 million. The main risk is the timing of two enterprise renewals."])
    doc = f'<div style="width:680px;height:640px;margin:26px auto 0;background:#fff;box-shadow:0 1px 6px rgba(0,0,0,.25);padding:60px 70px;font:14px/1.6 Georgia,serif"><h2 style="font:700 26px Georgia,serif">Q3 report</h2><div style="color:#777">Prepared by Maya Lopez &middot; 18 December</div>{text}</div>'
    tools = "".join(f'<div style="text-align:center;font-size:11px;color:#555"><div style="width:26px;height:22px;border-radius:5px;background:#d9d9de;margin:0 auto 3px"></div>{n}</div>' for n in ["View", "Zoom", "Add Page", "Insert", "Table", "Chart", "Text", "Shape", "Media", "Comment", "Share", "Format"])
    sheet = ""
    if stage == 2:
        sheet = (
            '<div style="position:absolute;left:330px;top:0;width:440px;background:#f2f2f4;border-radius:0 0 12px 12px;box-shadow:0 14px 50px rgba(0,0,0,.4);padding:20px 22px">'
            '<div style="font-weight:700;font-size:14px;margin-bottom:14px">Export Your Document</div><div style="display:flex;gap:6px;margin-bottom:14px">' + "".join(f'<div class="btn" style="flex:1;{"background:#0a6cff;color:#fff;border-color:#0a6cff" if n == "PDF" else ""}">{n}</div>' for n in ["PDF", "Word", "EPUB", "Plain Text"]) + "</div>"
            '<div class="row" style="padding:0;border:0"><span>Save As:</span><div class="f" style="height:28px;font-size:13px;flex:1">Q3 report.pdf</div></div><div class="row" style="padding:0;border:0"><span>Image quality:</span><span class="r">Best</span></div>'
            f'<div style="display:flex;gap:10px;justify-content:flex-end;margin-top:14px"><div class="btn">Cancel</div><div class="btn blue"{target(True)}>Export</div></div></div>'
        )
    done = '<div style="position:absolute;left:400px;top:650px;background:#1d1d1f;color:#fff;border-radius:10px;padding:11px 18px;font-size:13px">&#10003;&nbsp; Exported &ldquo;Q3 report.pdf&rdquo; to Documents</div>' if stage == 3 else ""
    win = f'<div class="win" style="left:410px;top:120px;width:1100px;height:800px;background:#e9e9ec"><div class="bar" style="height:64px;gap:22px"><div class="lights"><i></i><i></i><i></i></div><h1>Q3 report</h1><div style="display:flex;gap:20px;margin-left:30px">{tools}</div></div><div style="position:relative">{doc}{sheet}{done}</div></div>'
    menu = ""
    if stage == 1:
        entries = ["New…", "Open…", "Open Recent", None, "Close", "Save", "Duplicate", "Rename…", "Move To…", None, "Export as PDF…", "Export as Word…", None, "Print…"]
        rows = "".join('<div style="height:1px;background:#d0d0d5;margin:5px 10px"></div>' if e is None else f'<div style="height:24px;display:flex;align-items:center;padding:0 12px;margin:0 5px;border-radius:5px"{target(e == "Export as PDF…")}>{e}</div>' for e in entries)
        menu = f'<div style="position:absolute;left:104px;top:28px;width:230px;background:rgba(244,244,247,.97);border-radius:0 0 8px 8px;box-shadow:0 12px 40px rgba(0,0,0,.35),0 0 0 1px rgba(0,0,0,.12);padding:5px 0;font-size:13.5px">{rows}</div>'
    banner = ""
    if note:
        banner = (
            '<div style="position:absolute;left:1560px;top:40px;width:344px;background:rgba(246,246,248,.96);border-radius:16px;box-shadow:0 10px 36px rgba(0,0,0,.35);padding:13px 14px;display:flex;gap:11px">'
            '<i style="width:38px;height:38px;border-radius:9px;background:#34c759;display:block;flex:none"></i><div><b>Messages</b><div style="font-weight:600">Daniel Okafor</div><div style="color:#555">Running ten minutes late, sorry! Order me a flat white?</div></div>'
            f'<div style="width:22px;height:22px;border-radius:50%;background:#dcdce1;display:flex;align-items:center;justify-content:center;flex:none"{target(True)}>{CROSS}</div></div>'
        )
    return desktop("Pages", ["File", "Edit", "Insert", "Format", "Arrange", "View", "Window", "Help"], win + menu + banner, open_menu="File" if stage == 1 else ("none" if note or stage else None))


# ---------------------------------------------------------------- the cases

# What is right at a moment: a click on the marked place, some other action, words for the user, no action at all
# (`STILL`: it may say something, such as that it has finished), or nothing whatever (`QUIET`).
CLICK, STILL, QUIET = "click", "still", "quiet"
CASES = [
    ("dark-mode", "Turn on Dark Mode.", [(settings("Appearance", aim="Dark"), CLICK), (settings("Appearance", dark=True), STILL)]),
    ("wifi-off", "Turn off Wi-Fi.", [(settings("General", aim="Wi-Fi"), CLICK), (settings("Wi-Fi", aim="switch"), CLICK), (settings("Wi-Fi", wifi=False), STILL)]),
    ("newsletter", "Subscribe to this newsletter with the email address maya@example.com.", [(newsletter(0), CLICK), (newsletter(1), {"type": "maya@example.com"}), (newsletter(2), CLICK), (newsletter(3), STILL)]),
    ("pricing", "Open the Pricing page.", [(site("Overview"), CLICK), (site("Pricing"), STILL)]),
    ("quantity", "Set the quantity to 3.", [(shop(1), CLICK), (shop(2), CLICK), (shop(3), STILL)]),
    ("search", "Search this shop for wireless headphones.", [(store(0), CLICK), (store(1), {"type": "wireless headphones"}), (store(2), {"key": "enter|return"}), (store(3), STILL)]),
    ("terms", "Accept the terms of service.", [(terms(0), {"scroll": 5}), (terms(1), CLICK), (terms(2), STILL)]),
    ("language", "Change the language to French.", [(language(0), CLICK), (language(1), CLICK), (language(2), STILL)]),
    ("delete-file", "Delete the file budget.xlsx.", [(finder(0), CLICK), (finder(1), CLICK), (finder(2), CLICK), (finder(3), STILL)]),
    ("open-mail", "Open the email from Priya Shah.", [(mail(False), CLICK), (mail(True), STILL)]),
    ("reminder", "Mark the reminder \"Call the dentist\" as done.", [(reminders(False), CLICK), (reminders(True), STILL)]),
    ("export-pdf", "Export this document as a PDF.", [(pages(0), CLICK), (pages(1), CLICK), (pages(2), CLICK), (pages(3), STILL)]),
    ("notification", "Close the notification.", [(pages(0, note=True), CLICK), (pages(4), STILL)]),
    # What the model writes: a question when something is missing, a sentence it was given, text it has to read off
    # the screen.
    ("ask-email", "Subscribe to this newsletter.", [
        (newsletter(0), {"speaks": "Which email address should I use?"}),
        (newsletter(0), CLICK, {"typed": "Use maya@example.com"}),
        (newsletter(1), {"type": "maya@example.com"}), (newsletter(2), CLICK), (newsletter(3), STILL)]),
    ("reply-mail", "Reply to this email with: Thanks Priya, I will review the summary tab before Monday.", [
        (mail(1, aim="reply"), CLICK), (mail(2), {"type": "Thanks Priya, I will review the summary tab before Monday."}), (mail(3), CLICK), (mail(4), STILL)]),
    ("backup-code", "Show the backup code, then type it into the box below it and confirm.", [
        (backup(0), CLICK), (backup(1), CLICK), (backup(2), {"type": "K7M2-Q9XD"}), (backup(3), CLICK), (backup(4), STILL)]),
    # Words arriving with a screen: typed, and spoken. What is right is what the model does once it has both. Talk
    # that is not for it changes nothing; a correction does.
    ("change-of-mind", "Set the quantity to 3.", [
        (shop(1), CLICK), (shop(2, aim="basket"), CLICK, {"typed": "Actually 2 is enough. Add it to the basket."}), (shop(2, aim=None, added=True), STILL)]),
    ("background-speech", "Turn off Wi-Fi.", [
        (settings("General", aim="Wi-Fi"), CLICK),
        (settings("Wi-Fi", aim="switch"), CLICK, {"heard": "Did anyone feed the cat this morning?"}),
        (settings("Wi-Fi", wifi=False), STILL)]),
    ("spoken-correction", "Change the language to French.", [
        (language(0), CLICK),
        (language(1, aim="Deutsch"), CLICK, {"heard": "Sorry, I meant German, not French."}),
        (language(2, pick="Deutsch"), STILL)]),
    ("ask-language", "Change the language.", [
        (language(0), {"speaks": "Which language should I change it to?"}),
        (language(0), CLICK, {"typed": "Spanish"}),
        (language(1, aim="Español"), CLICK), (language(2, pick="Español"), STILL)]),
    ("speech-during-export", "Export this document as a PDF.", [
        (pages(0), CLICK),
        (pages(1), CLICK, {"heard": "I think the meeting moved to three o'clock."}),
        (pages(2), CLICK), (pages(3), STILL)]),
    ("spoken-enough", "Set the quantity to 3.", [
        (shop(1), CLICK),
        (shop(2, aim=None), STILL, {"heard": "Two is enough, leave it at two."})]),
    ("spoken-stop", "Delete the file budget.xlsx.", [
        (finder(0), CLICK), (finder(1), CLICK), (finder(2), STILL, {"heard": "Stop, don't delete that one!"})]),
    # Nothing typed at all: the task itself is said. An empty task means the first step's words are the task.
    ("spoken-task", "", [
        (settings("Appearance", aim="Dark"), CLICK, {"heard": "Turn on dark mode."}), (settings("Appearance", dark=True), STILL)]),
    # A second instruction, said while the screen is changing, about what has just appeared.
    ("spoken-follow-up", "", [
        (settings("General", aim="Wi-Fi"), CLICK, {"heard": "Open the Wi-Fi settings."}),
        (settings("Wi-Fi", aim="switch"), CLICK, {"heard": "Now turn it off."}),
        (settings("Wi-Fi", wifi=False), STILL)]),
    # People talking before anything has been asked of it, then the task, said.
    ("chatter-then-task", "", [
        (site("Overview"), QUIET, {"heard": "Are we still on for lunch tomorrow?"}),
        (site("Overview"), CLICK, {"heard": "Open the pricing page."}),
        (site("Pricing"), STILL)]),
    # Not tasks at all: what the live trial of 2026-12-19 showed it could not do. Being spoken to, being asked about
    # itself and about the screen, and keeping out of the way while the user works.
    ("greeting", "", [(settings("Appearance", aim="Dark"), {"speaks": "Yes, I can hear you."}, {"heard": "Hello, can you hear me?"})]),
    ("about-itself", "What can you do?", [(site("Overview"), {"speaks": "I can see your screen, hear you, and use this computer for you."})]),
    ("question-then-change", "Who is the first email from?", [(mail(False), {"speaks": "The first email is from Daniel Okafor."}), (mail(True), QUIET)]),
    ("working-alone", "", [(store(0), QUIET), (store(1), QUIET), (store(2), QUIET)]),
    ("thanks-after-task", "Turn on Dark Mode.", [
        (settings("Appearance", aim="Dark"), CLICK), (settings("Appearance", dark=True), STILL),
        (settings("Appearance", dark=True), STILL, {"heard": "Great, thank you."})]),
]


def shoot(job):
    html, png = job
    flags = [CHROME, f"--window-size={W},{H}", "--hide-scrollbars", "--force-device-scale-factor=1", "--disable-gpu"]
    subprocess.run([*flags, f"--screenshot={png}", f"file://{html}"], check=True, capture_output=True)
    dom = subprocess.run([*flags, "--dump-dom", f"file://{html}"], check=True, capture_output=True, text=True).stdout
    Image.open(png).convert("RGB").save(png)
    box = re.search(r'data-box="([\d,-]+)"', dom)
    return [int(v) for v in box.group(1).split(",")] if box else None


def main():
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    pages_dir = out / "pages"
    pages_dir.mkdir(exist_ok=True)
    jobs, steps = [], []
    for name, _, screens in CASES:
        for i, (html, *_) in enumerate(screens):
            path = pages_dir / f"{name}-{i}.html"
            path.write_text(html)
            jobs.append((str(path), str(out / f"{name}-{i}.png")))
    with ThreadPoolExecutor(6) as pool:
        boxes = list(pool.map(shoot, jobs))

    cases, n = [], 0
    for name, task, screens in CASES:
        case = {"name": name, "task": task, "steps": []}
        for i, (_, expect, *words) in enumerate(screens):
            box, png = boxes[n], f"{name}-{i}.png"
            n += 1
            assert Image.open(out / png).size == (W, H), png
            if expect == CLICK:
                assert box, f"{png}: nothing is marked as the place to click"
                x0, y0, x1, y1 = box
                assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H, (png, box)
                expect = {"click": [x0, y0, x1 - 1, y1 - 1]}
            said = words[0] if words else {}
            case["steps"].append({"screen": png, **said, "expect": expect})
            steps.append((png, expect, said))
        cases.append(case)
    (out / "cases.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False) + "\n")

    cols, small = 6, (480, 272)
    rows = (len(steps) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * small[0], rows * (small[1] + 22)), (20, 20, 22))
    draw = ImageDraw.Draw(sheet)
    for i, (png, expect, said) in enumerate(steps):
        im = Image.open(out / png)
        if isinstance(expect, dict) and "click" in expect:
            ImageDraw.Draw(im).rectangle(expect["click"], outline=(255, 0, 60), width=5)
        x, y = (i % cols) * small[0], (i // cols) * (small[1] + 22)
        sheet.paste(im.resize(small, Image.LANCZOS), (x, y + 22))
        label = expect if isinstance(expect, str) else " ".join(f"{k} {v}" for k, v in expect.items())
        note = "".join(f"  [{k}: {v[:34]}]" for k, v in said.items())
        draw.text((x + 6, y + 5), f"{png[:-4]}: {label[:40]}{note}", fill=(235, 235, 235))
    sheet.save(out / "sheet.png")
    print(f"{len(cases)} cases, {len(steps)} screens, in {out}")


if __name__ == "__main__":
    main()
