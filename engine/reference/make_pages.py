"""Makes practice screens for teaching the model to point inside the squares that changed.

    .venv/bin/python reference/make_pages.py assets/tune --train 400 --test 150 --seed 1

After its first whole picture the model is only given the 32-pixel squares that changed. It then cannot say where
things inside those squares are. These screens are for teaching it that, and for testing whether it learned.

Each episode is one made-up app on a made-up desktop, a task, and two screens. On the first screen the right action
is a click on a control that makes something appear: a menu, a popover, a dialog, a sheet, a side panel, an opened
section, or a new page. The second screen is the same desktop after that click, and the right action is one more
click. In four episodes out of five the second click is on something inside what appeared. In the fifth it is on
something that was there all along and did not change, while something else did.

Everything is drawn as a web page and photographed by Chrome, as in `make_cases.py`. The place to click is measured
from the page itself. The page also reports whether the control is covered by anything and how often its label
appears, and the two pictures are compared square by square. An episode that fails a check is thrown away and drawn
again with fresh choices, so every episode that is kept has passed all of them.

The apps for training and the apps for testing are different kinds. The test set also has one family of accent
colours (green) and one way of showing choices (a command palette) that training never sees. The same seed gives the
same episodes.

Writes, in `OUT/train` and `OUT/test`: `cases.json` in the form `behave.rs` reads, two PNGs an episode (1920 x 1088),
`about.json` saying how each episode was made (which kind, which group, how many squares changed), `sheet.png` with
the second screen of the first 48 episodes and the place to click outlined, and `pages/` with the web pages.
"""

import argparse
import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from make_cases import GLASS, H, W, desktop, shoot

UNIT = 32
FEWEST, MOST = 12, 720  # how many squares may change between the two screens of an episode
OUTSIDE = 0.2  # the share of episodes whose second click is on something that did not change

# ---------------------------------------------------------------- how it looks

APP_CSS = """
.win.app{display:flex;flex-direction:column;background:var(--bg);color:var(--fg);line-height:1.3}
.tbar{flex:none;height:3.4em;display:flex;align-items:center;gap:.6em;padding:0 1em;background:var(--bar);border-bottom:1px solid var(--line);position:relative;z-index:3}
.tbar h1{font-size:1.1em;font-weight:600;margin:0 .5em;white-space:nowrap}
.anchor{position:relative;flex:none}
.tool{display:flex;align-items:center;height:2.15em;padding:0 .8em;border-radius:.5em;border:1px solid var(--line2);background:var(--bg);white-space:nowrap}
.tool.on{background:var(--a);border-color:var(--a);color:#fff}
.tabs{flex:none;display:flex;gap:.3em;padding:.45em 1em;border-bottom:1px solid var(--line)}
.tabs .navi i{display:none}
.navi{display:flex;align-items:center;gap:.6em;height:2.15em;padding:0 .7em;border-radius:.5em;white-space:nowrap}
.navi i{width:.9em;height:.9em;border-radius:.25em;display:block;background:var(--mut);opacity:.6}
.navi.on{background:var(--a);color:#fff}.navi.on i{background:#fff}
.main{flex:1;display:flex;min-height:0}
.sidebar{flex:none;width:13em;background:var(--side);border-right:1px solid var(--line);padding:.7em .6em}
.content{flex:1;min-width:0;display:flex;flex-direction:column;position:relative;overflow:hidden}
.body{flex:1;min-height:0;overflow:hidden;padding:1em 1.2em}
.foldbar{flex:none;display:flex;align-items:center;height:2.5em;padding:0 .6em;background:var(--bar);border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
.foldbtn{display:flex;align-items:center;gap:.5em;height:1.9em;padding:0 .6em;border-radius:.45em;font-weight:600;white-space:nowrap}
.sect{flex:none;background:var(--card);padding:.5em .8em;border-bottom:1px solid var(--line)}
.pop{position:absolute;z-index:9;background:var(--pop);border-radius:.7em;border:1px solid var(--line2);box-shadow:var(--sh);padding:.4em}
.menu{top:calc(100% + .35em);min-width:12em}
.over{top:calc(100% + .55em);width:19em;padding:.9em}
.dialog{width:22em;padding:1.2em}
.sheet{top:3.4em;width:24em;padding:1.2em;border-radius:0 0 .8em .8em;border-top:0}
.palette{width:27em;padding:.5em}
.find{display:flex;align-items:center;gap:.6em;height:2.5em;padding:0 .7em;margin-bottom:.4em;border-bottom:1px solid var(--line2)}
.panel{position:absolute;z-index:4;top:0;bottom:0;width:17em;background:var(--pop);box-shadow:var(--sh);padding:1em}
.dim{position:absolute;left:0;top:0;right:0;bottom:0;background:rgba(0,0,0,.26);z-index:8}
.head{font-weight:700;font-size:1.05em;margin:.1em .2em .55em}
.pn{color:var(--mut);margin:0 .2em .6em}
.opt{display:flex;align-items:center;gap:.6em;min-height:2.1em;padding:0 .7em;border-radius:.45em;white-space:nowrap}
.chips{display:flex;flex-wrap:wrap;gap:.5em;padding:.35em .2em}
.chip{display:flex;align-items:center;height:1.9em;padding:0 .85em;border-radius:1em;border:1px solid var(--line2);background:var(--bg);white-space:nowrap}
.dot{width:1em;height:1em;border-radius:50%;border:1.5px solid var(--mut);display:block;flex:none}.dot.on{border:.3em solid var(--a)}
.box{width:1em;height:1em;border-radius:.25em;border:1.5px solid var(--mut);display:block;flex:none}.box.on{background:var(--a);border-color:var(--a)}
.app .switch{flex:none;margin-left:auto}.app .switch.on{background:var(--a)}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:.8em}
.card{border-radius:.6em;background:var(--card);border:1px solid var(--line);padding:.6em;font-weight:600;white-space:nowrap;overflow:hidden}
.card i{display:block;height:3.4em;border-radius:.4em;margin-bottom:.5em}
.list{background:var(--card);border:1px solid var(--line);border-radius:.7em;padding:.3em}
.page h2{font-size:1.5em;margin-bottom:.6em}
.foot{display:flex;justify-content:flex-end;gap:.6em;margin-top:1em}
.pb{display:flex;align-items:center;justify-content:center;height:2.1em;padding:0 1.1em;border-radius:.5em;border:1px solid var(--line2);background:var(--bg);white-space:nowrap}
.pb.go{background:var(--a);border-color:var(--a);color:#fff;font-weight:600}
.mut{color:var(--mut)}
.line{display:flex;align-items:center;gap:1em;height:2.4em;border-bottom:1px solid var(--line);white-space:nowrap}
.line>span{min-width:0;overflow:hidden}
.tag{border-radius:.3em;padding:.05em .4em;margin-top:.2em;font-size:.85em;white-space:nowrap;overflow:hidden}
.bub{max-width:62%;padding:.5em .85em;border-radius:1.1em;margin:.25em 0;background:var(--card);align-self:flex-start}
.bub.me{align-self:flex-end;background:var(--a);color:#fff}
.field{height:2.4em;border:1px solid var(--line2);border-radius:1.2em;display:flex;align-items:center;padding:0 1em}
.code{font:.95em/1.65 ui-monospace,Menlo,monospace;white-space:pre}
.code b{color:var(--a);font-weight:600}
"""
LIGHT = "--bg:#ffffff;--fg:#1d1d1f;--mut:#74747c;--bar:#f6f6f7;--side:#eeeef0;--line:#e1e1e6;--line2:#c9c9ce;--card:#f1f1f5;--pop:#f8f8fb"
DARK = "--bg:#1e1e20;--fg:#e8e8ea;--mut:#9c9ca4;--bar:#2a2a2d;--side:#252528;--line:#38383d;--line2:#4c4c53;--card:#2c2c31;--pop:#323238"
ACCENTS = {
    "blue": ["#0a6cff", "#2f6fe0", "#1b7fd4"],
    "purple": ["#7c3aed", "#8b5cf6", "#6d4fd8"],
    "pink": ["#db2777", "#d9468b", "#c2255c"],
    "red": ["#dc2626", "#e5484d", "#c53030"],
    "orange": ["#ea580c", "#d9730d", "#c2410c"],
    "green": ["#16a34a", "#0d9488", "#15803d"],  # the test set only
}
SHADOWS = ["0 2px 8px rgba(0,0,0,.28)", "0 6px 18px rgba(0,0,0,.3)", "0 12px 36px rgba(0,0,0,.36)"]
WALLS = [
    "linear-gradient(140deg,#27496d 0%,#4a4e8f 45%,#a8577e 80%,#e0916a 100%)",
    "linear-gradient(180deg,#27496d,#4a4e8f 45%,#a8577e 80%,#e0916a)",
    "linear-gradient(180deg,#0f2027,#203a43 50%,#2c5364)",
    "linear-gradient(180deg,#355c7d,#6c5b7b 55%,#c06c84)",
    "linear-gradient(180deg,#5b86a8,#c9d6df)",
    "linear-gradient(180deg,#3a3f58,#8a5a6f)",
    "#3b4a5a",
    "#6b5b7a",
]
TINTS = ["rgba(59,130,246,.28)", "rgba(234,88,12,.28)", "rgba(22,163,74,.28)", "rgba(168,85,247,.28)", "rgba(219,39,119,.28)", "rgba(202,138,4,.3)"]

# What every page measures about the controls it is asked about: where each is, whether anything covers it, and how
# many things on the page carry its label. `shoot` reads the numbers back, six for each control.
CHECK = """addEventListener('DOMContentLoaded',()=>{
const own=e=>[...e.childNodes].filter(n=>n.nodeType===3).map(n=>n.textContent).join('').trim().toLowerCase();
const texts=[...document.body.querySelectorAll('*')].map(own),out=[];
for(const [id,label] of WANT){
const t=document.getElementById(id),r=t?t.getBoundingClientRect():{left:0,top:0,right:0,bottom:0,width:0,height:0};
const clear=t&&[[.5,.5],[.15,.25],[.85,.25],[.15,.75],[.85,.75]].every(([a,b])=>{const e=document.elementFromPoint(r.left+r.width*a,r.top+r.height*b);return e&&t.contains(e)});
out.push(Math.ceil(r.left),Math.ceil(r.top),Math.floor(r.right),Math.floor(r.bottom),clear?1:0,texts.filter(x=>x===label.toLowerCase()).length)}
document.documentElement.setAttribute('data-box',out.join(','))})"""


# ---------------------------------------------------------------- what is inside each app's window

PEOPLE = ["Uma", "Viktor", "Wren", "Xavi", "Yara", "Zeno", "Odile", "Pavel", "Rhea", "Soren", "Tilde", "Anouk"]
SURNAMES = ["Castell", "Dorn", "Everly", "Fenn", "Garrow", "Holt", "Imber", "Jessop"]


def lines(rows, flex):
    return "".join('<div class="line">' + "".join(f'<span style="flex:{f}">{c}</span>' for c, f in zip(row, flex)) + "</div>" for row in rows)


def art(r, size="2.2em", corner="22%"):
    h = r.randrange(360)
    return f'<i style="display:block;flex:none;width:{size};height:{size};border-radius:{corner};background:linear-gradient(135deg,hsl({h} 55% 62%),hsl({(h + 50) % 360} 55% 45%))"></i>'


def soft(text):
    return f'<span class="mut">{text}</span>'


def b_calendar(r):
    events = ["Stand-up", "Lunch", "Review", "Flight", "Gym", "Call home", "Demo", "Rent due", "Haircut", "School run"]
    head = "".join(f'<div class="mut" style="padding:.3em .5em">{d}</div>' for d in "Mon Tue Wed Thu Fri Sat Sun".split())
    cells = ""
    for d in range(35):
        tags = "".join(f'<div class="tag" style="background:{r.choice(TINTS)}">{r.choice(events)}</div>' for _ in range(r.choice([0, 0, 1, 1, 2])))
        cells += f'<div style="border-top:1px solid var(--line);border-left:1px solid var(--line);padding:.3em .4em;overflow:hidden"><div class="mut">{d % 30 + 1}</div>{tags}</div>'
    return f'<div style="height:100%;display:flex;flex-direction:column"><div style="display:grid;grid-template-columns:repeat(7,1fr)">{head}</div><div style="flex:1;min-height:0;display:grid;grid-template-columns:repeat(7,1fr);grid-template-rows:repeat(5,1fr)">{cells}</div></div>'


def b_music(r):
    songs = ["Paper Lanterns", "Slow Tide", "Glass Harbour", "Low Sun", "Seven Bridges", "Copper Wire", "Field Notes", "Quiet Engine", "Northbound", "Salt and Smoke", "Half Light", "Blue Hour", "Second Wind", "Open Roads"]
    bands = ["The Lowlands", "Mara Venn", "Hollow Pines", "Kite Season", "Juno Park", "Static Bloom"]
    rows = [[soft(n + 1), s, soft(r.choice(bands)), soft(f"{r.randint(2, 5)}:{r.randint(10, 59)}")] for n, s in enumerate(r.sample(songs, 12))]
    top = f'<div style="display:flex;align-items:center;gap:1em;margin-bottom:.6em">{art(r, "4em")}<div><b style="font-size:1.25em">{r.choice(["Evening Sessions", "Maps and Legends", "Winter Tapes"])}</b><div class="mut">{r.choice(bands)} &middot; 12 tracks</div></div></div>'
    return top + lines(rows, [".5", "5", "4", "1"])


def b_chat(r):
    said = ["Are we still on for Saturday?", "Yes! I booked the table for seven.", "Can you bring the big umbrella?", "The train was late again, sorry.", "I found your keys under the sofa.", "That photo is brilliant.", "Shall I pick up bread on the way?", "Running five minutes behind.", "Did the parcel ever turn up?", "See you at the station."]
    bubbles = "".join(f'<div class="bub{" me" if r.random() < 0.45 else ""}">{s}</div>' for s in r.sample(said, 7))
    return f'<div style="height:100%;display:flex;flex-direction:column"><div class="mut" style="align-self:center;margin-bottom:.4em">{r.choice(PEOPLE)} &middot; today</div>{bubbles}<div class="field" style="margin-top:auto">{soft("Write a message")}</div></div>'


def b_notes(r):
    names = ["Shopping", "Plans for the shed", "Packing list", "Films to watch", "Meeting with landlord", "Bread method", "Car service", "Birthday plans"]
    words = ["Remember to check the dates before booking anything.", "Two onions, oat milk, rice, a lemon and washing-up liquid.", "The left hinge is loose and the door sticks when it rains.", "Ask about the deposit and when the boiler was last serviced.", "Leave the dough overnight and bake it hot for forty minutes."]
    picked = r.sample(names, 6)
    left = "".join(f'<div style="padding:.5em .6em;border-bottom:1px solid var(--line){";background:var(--card)" if n == 0 else ""}"><b>{t}</b><div class="mut" style="white-space:nowrap;overflow:hidden">{r.choice(["09:20", "Yesterday", "Monday", "3 Dec"])} &middot; {r.choice(words)}</div></div>' for n, t in enumerate(picked))
    text = "".join(f'<p style="margin-top:.8em">{w}</p>' for w in r.sample(words, 4))
    return f'<div style="display:flex;height:100%;gap:1.4em"><div style="width:15em;overflow:hidden;flex:none">{left}</div><div style="flex:1;min-width:0"><div style="font-size:1.5em;font-weight:700">{picked[0]}</div>{text}</div></div>'


def b_photos(r):
    tiles = ""
    for _ in range(48):
        h = r.randrange(360)
        tiles += f'<div style="aspect-ratio:1;border-radius:.4em;background:linear-gradient(180deg,hsl({h} 50% 66%),hsl({(h + 40) % 360} 45% 42%))"></div>'
    return f'<div class="mut" style="margin-bottom:.6em">{r.choice(["October", "November", "December"])} &middot; {r.randint(40, 320)} items</div><div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(7.5em,1fr));gap:.5em">{tiles}</div>'


def b_tables(r):
    things = ["Rent", "Power", "Water", "Internet", "Insurance", "Transport", "Groceries", "Phone", "Repairs", "Savings", "Gifts", "Books", "Garden", "Clothes"]
    cell = 'style="border-right:1px solid var(--line);border-bottom:1px solid var(--line);padding:.3em .5em;overflow:hidden;white-space:nowrap"'
    out = "".join(f'<div class="mut" {cell}>{c}</div>' for c in [""] + list("ABCDEF"))
    for n, t in enumerate(r.sample(things, 14)):
        out += f'<div class="mut" {cell}>{n + 1}</div><div {cell}>{t}</div>' + "".join(f'<div {cell} >{r.randint(10, 990)}.{r.randint(0, 9)}0</div>' for _ in range(5))
    return f'<div style="display:grid;grid-template-columns:2.6em 2fr repeat(5,1fr);border-top:1px solid var(--line);border-left:1px solid var(--line)">{out}</div>'


def b_boards(r):
    cards = ["Fix sign-in on tablets", "Write the welcome email", "New icons for the menu", "Check the invoice export", "Interview notes", "Speed up search", "Update the help pages", "Tidy old branches", "Plan the user study", "Price page copy", "Translate the settings", "Draft release notes"]
    r.shuffle(cards)
    columns = ""
    for n, name in enumerate(["Ideas", "Next up", "In progress", "Shipped"]):
        inner = "".join(f'<div style="background:var(--bg);border:1px solid var(--line);border-radius:.5em;padding:.5em .6em;margin-top:.5em">{c}<div class="tag" style="display:inline-block;background:{r.choice(TINTS)}">{r.choice(PEOPLE)}</div></div>' for c in cards[n * 3 : n * 3 + r.randint(1, 3)])
        columns += f'<div style="flex:1;min-width:0;background:var(--card);border-radius:.6em;padding:.6em;overflow:hidden"><b>{name}</b>{inner}</div>'
    return f'<div style="display:flex;gap:.8em;height:100%;align-items:flex-start">{columns}</div>'


def b_weather(r):
    skies = ["Sunny", "Showers", "Overcast", "Light snow", "Fog", "Breezy"]
    now = r.randint(-4, 29)
    hours = "".join(f'<div style="text-align:center;flex:1"><div class="mut">{(9 + n) % 24:02d}:00</div><div style="font-size:1.2em;margin-top:.3em">{now + r.randint(-3, 3)}&deg;</div></div>' for n in range(9))
    days = lines([[d, soft(r.choice(skies)), f'<i style="display:block;height:.4em;border-radius:.2em;background:var(--a);opacity:.6;width:{r.randint(25, 95)}%"></i>', soft(f"{now - r.randint(2, 6)}&deg; / {now + r.randint(0, 5)}&deg;")] for d in ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday"]], ["2", "2", "4", "1.4"])
    return f'<div style="display:flex;align-items:baseline;gap:1em"><span style="font-size:4em;font-weight:200">{now}&deg;</span><span class="mut">{r.choice(skies)} &middot; Feels like {now - 2}&deg; &middot; Humidity {r.randint(40, 95)}%</span></div><div style="display:flex;margin:.8em 0;padding:.8em 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line)">{hours}</div>{days}'


def b_contacts(r):
    names = [f"{a} {b}" for a, b in zip(r.sample(PEOPLE, 8), r.sample(SURNAMES, 8))]
    left = "".join(f'<div class="line" style="{"background:var(--card);" if n == 0 else ""}padding:0 .5em">{art(r, "1.6em", "50%")}<span>{name}</span></div>' for n, name in enumerate(names))
    rows = lines([[soft(k), v] for k, v in [("mobile", f"07{r.randint(100, 999)} 555 0{r.randint(100, 199)}"), ("work", f"{names[0].split()[0].lower()}@example.com"), ("home", f"{r.randint(2, 90)} Orchard Lane"), ("note", "Met at the allotment open day")]], ["1", "5"])
    return f'<div style="display:flex;height:100%;gap:1.4em"><div style="width:15em;flex:none;overflow:hidden">{left}</div><div style="flex:1;min-width:0"><div style="display:flex;align-items:center;gap:1em;margin-bottom:.8em">{art(r, "4.4em", "50%")}<b style="font-size:1.5em">{names[0]}</b></div>{rows}</div></div>'


def b_call(r):
    tiles = ""
    for n, name in enumerate(r.sample(PEOPLE, 6)):
        h = r.randrange(360)
        tiles += f'<div style="position:relative;border-radius:.7em;background:hsl({h} 22% 30%);display:flex;align-items:center;justify-content:center;{"box-shadow:0 0 0 3px var(--a);" if n == 1 else ""}"><div style="width:4em;height:4em;border-radius:50%;background:hsl({h} 45% 62%);color:#fff;font-weight:700;font-size:1.3em;display:flex;align-items:center;justify-content:center">{name[0]}</div><span style="position:absolute;left:.7em;bottom:.5em;color:#fff">{name}</span></div>'
    knobs = "".join(f'<i style="display:block;width:2.6em;height:2.6em;border-radius:50%;background:{c}"></i>' for c in ["var(--card)", "var(--card)", "var(--card)", "var(--card)", "#d33"])
    return f'<div style="height:100%;display:flex;flex-direction:column;gap:.8em"><div style="flex:1;min-height:0;display:grid;grid-template-columns:repeat(3,1fr);grid-template-rows:repeat(2,1fr);gap:.7em">{tiles}</div><div style="display:flex;justify-content:center;gap:.9em">{knobs}</div></div>'


def b_editor(r):
    code = ["<b>import</b> csv", "<b>from</b> pathlib <b>import</b> Path", "", "<b>def</b> read_orders(path):", "    rows = []", "    <b>with</b> Path(path).open() <b>as</b> handle:", "        <b>for</b> row <b>in</b> csv.DictReader(handle):", '            row["total"] = float(row["total"])', "            rows.append(row)", "    <b>return</b> rows", "", "<b>def</b> busiest_day(rows):", "    days = {}", "    <b>for</b> row <b>in</b> rows:", '        days[row["day"]] = days.get(row["day"], 0) + 1', "    <b>return</b> max(days, key=days.get)", "", "<b>def</b> report(rows):", '    total = sum(row["total"] <b>for</b> row <b>in</b> rows)', '    print(f"{len(rows)} orders, {total:.2f} in all")', '    print("busiest:", busiest_day(rows))', "", '<b>if</b> __name__ == "__main__":', '    report(read_orders("orders.csv"))']
    start = r.randint(1, 40)
    return '<div class="code">' + "".join(f'<div><span class="mut">{start + n:>4}  </span>{c}</div>' for n, c in enumerate(code)) + "</div>"


def b_podcasts(r):
    titles = ["Why bridges hum", "The last lighthouse keeper", "A short history of soup", "How maps lie", "The colour of noise", "Sleeping on trains", "What moss knows", "Letters never sent", "The slowest race", "Under the ice"]
    rows = [[art(r), f"<b>{t}</b>", soft(f"Episode {r.randint(3, 140)} &middot; {r.choice(['2 Dec', '9 Dec', '16 Dec', '28 Nov'])}"), soft(f"{r.randint(18, 74)} min")] for t in r.sample(titles, 8)]
    return lines(rows, ["none", "4", "3", "1"])


def b_clock(r):
    laps = lines([[soft(f"Lap {n}"), f"0{r.randint(0, 2)}:{r.randint(10, 59)}.{r.randint(0, 9)}"] for n in range(8, 0, -1)], ["1", "1"])
    return f'<div style="text-align:center;font-size:5em;font-weight:200;font-variant-numeric:tabular-nums;margin:.1em 0 .2em">{r.randint(0, 23):02d}:{r.randint(0, 59):02d}:{r.randint(0, 59):02d}</div>{laps}'


def b_downloads(r):
    files = ["holiday-video.mov", "city-guide.pdf", "photo-archive.zip", "setup-tool.dmg", "dataset-v3.csv", "radio-show-12.mp3", "wallpapers.zip", "manual-en.pdf", "game-patch.bin", "lecture-slides.key"]
    rows = []
    for f in r.sample(files, 8):
        share = r.choice([100, 100, r.randint(3, 96), r.randint(3, 96)])
        rows.append([f, f'<i style="display:block;height:.45em;border-radius:.25em;background:var(--line)"><i style="display:block;height:100%;border-radius:.25em;background:var(--a);width:{share}%"></i></i>', soft(f"{share}%"), soft("Complete" if share == 100 else f"{r.randint(1, 90) / 10} MB a second")])
    return lines(rows, ["3", "4", ".8", "2"])


# ---------------------------------------------------------------- the kinds of app

# A flow is one thing the user can do in an app: where its control sits ("T" the toolbar, "N" the sidebar or the
# tabs, "F" a bar in the window that folds open), names for the control, the heading over what appears, what is asked
# of the user there ("pick" one of the choices, "turn" one of them on, be "sure" by pressing a button), the choices,
# and ways of asking for it. `{o}` is the control and `{t}` the choice.
KINDS = {
    "calendar": dict(app="Calendar", menu="Go", titles=["December", "January", "Week 51", "Spring term"], nav=["Today", "Upcoming", "Shared", "Holidays"], tools=["Sync", "Print"], body=b_calendar, flows=[
        ("T", ["New Event", "Add Event", "Create Event"], "Add to calendar", "pick", ["Work", "Home", "Family", "Travel", "Fitness", "School", "Birthdays"], ["Start a new event and pick the {t} calendar.", "Click {o} and put the event in the {t} calendar."]),
        ("T", ["Display", "Layout", "Show As"], "Show the calendar by", "pick", ["Day", "Week", "Month", "Year", "Agenda"], ["Open {o} and switch to {t}.", "Use {o} to change the calendar to {t}."]),
        ("T", ["Reminders", "Alert Me", "Notify"], "Default alert", "pick", ["At time of event", "5 minutes before", "15 minutes before", "1 hour before", "1 day before"], ["Open {o} and set the alert to {t}."]),
        ("T", ["Clear Past", "Delete Past Events"], "Delete all past events?", "sure", ["Delete", "Clear Events", "Remove"], []),
        ("N", ["Invitations", "Requests", "Inbox"], "Waiting for your answer", "pick", ["Team lunch", "Budget review", "Dentist", "Book club", "Yoga class", "Planning day"], ["Go to {o} and open the {t} invitation."]),
        ("F", ["Filters", "Show in Calendar", "Options"], "Show", "turn", ["Declined events", "Week numbers", "All-day events", "Weekends", "Tentative events"], []),
    ]),
    "music": dict(app="Music", menu="Controls", titles=["Library", "Now Playing", "Collection"], nav=["Listen Now", "Browse", "Recently Added", "Radio", "Made for You"], tools=["Mini Player", "Lyrics"], body=b_music, flows=[
        ("T", ["Sort", "Sort By", "Order"], "Sort tracks by", "pick", ["Title", "Artist", "Date added", "Duration", "Plays", "Genre"], ["Open {o} and sort the tracks by {t}."]),
        ("T", ["Add To", "Save To", "Add to Playlist"], "Add this album to", "pick", ["Road Trip", "Focus", "Morning Run", "Dinner Party", "Rainy Day", "Late Night"], ["Click {o} and add the album to the {t} playlist."]),
        ("T", ["Sound", "Audio", "Output"], "Play on", "pick", ["Kitchen speaker", "Headphones", "Living room", "Desk monitors", "Car"], ["Open {o} and send the music to {t}."]),
        ("T", ["Clear Queue", "Empty Queue"], "Clear the play queue?", "sure", ["Clear", "Remove All", "Empty"], []),
        ("N", ["Playlists", "My Mixes", "Stations"], "Made by you", "pick", ["Sunday Jazz", "Deep Work", "Gym Hits", "Acoustic Evening", "Summer 99", "Piano Hours"], ["Go to {o} and play {t}."]),
        ("F", ["Playback", "Equaliser", "Effects"], "Playback", "turn", ["Crossfade", "Shuffle", "Repeat all", "Normalise volume", "Lossless audio"], []),
    ]),
    "chat": dict(app="Chatter", menu="Conversation", titles=["Weekend plans", "Flat share", "Team room"], nav=["All chats", "Unread", "Mentions", "Starred"], tools=["Call", "Search"], body=b_chat, flows=[
        ("T", ["New Chat", "Compose", "Start Chat"], "New chat with", "pick", ["Ana", "Bram", "Chidi", "Dalia", "Emre", "Freya", "Goran"], ["Start a new chat and pick {t}.", "Click {o} and choose {t} to talk to."]),
        ("T", ["Status", "Set Status", "Availability"], "Show me as", "pick", ["Available", "Busy", "Away", "In a meeting", "Out sick", "On holiday"], ["Open {o} and set yourself to {t}."]),
        ("T", ["Mute", "Snooze", "Quiet"], "Mute notifications for", "pick", ["15 minutes", "1 hour", "8 hours", "Until tomorrow", "Until I turn it back on"], ["Click {o} and silence notifications for {t}."]),
        ("T", ["Leave Group", "Leave Chat"], "Leave this group?", "sure", ["Leave", "Leave anyway", "Leave now"], []),
        ("N", ["Channels", "Groups", "Rooms"], "You are a member of", "pick", ["design-team", "lunch-plans", "book-club", "weekend-hike", "flat-share", "release-notes"], ["Go to {o} and open {t}."]),
        ("F", ["Chat details", "Members", "Info"], "This chat", "turn", ["Pin this chat", "Read receipts", "Typing indicators", "Link previews", "Message sounds"], []),
    ]),
    "notes": dict(app="Notes", menu="Note", titles=["Notebook", "Scratchpad", "Personal"], nav=["All Notes", "Recent", "Pinned", "Shared with me"], tools=["New Note", "Checklist"], body=b_notes, flows=[
        ("T", ["Move", "Move To", "File In"], "Move note to", "pick", ["Recipes", "Travel", "Journal", "Ideas", "Receipts", "Garden"], ["Click {o} and move the note to {t}."]),
        ("T", ["Text Style", "Styles", "Paragraph"], "Style", "pick", ["Title", "Heading", "Subheading", "Body", "Monospaced", "Bulleted list", "Numbered list"], ["Open {o} and make the text {t}."]),
        ("T", ["Export", "Send Copy"], "Export note as", "pick", ["PDF", "Markdown", "Plain text", "Web page", "Rich text"], ["Click {o} and choose {t} as the format."]),
        ("T", ["Delete Note", "Discard Note"], "Delete this note?", "sure", ["Delete", "Move to bin", "Discard"], []),
        ("N", ["Folders", "Notebooks", "Collections"], "Your folders", "pick", ["Work log", "Reading list", "Meal plans", "Trip to Lisbon", "Gift ideas", "Home repairs"], ["Go to {o} and open {t}."]),
        ("F", ["Note options", "Info", "Details"], "This note", "turn", ["Lock note", "Pin to top", "Show word count", "Spell check", "Lined paper"], []),
    ]),
    "photos": dict(app="Gallery", menu="Image", titles=["All Photos", "Camera Roll", "This Year"], nav=["Library", "Favourites", "Recents", "People", "Places"], tools=["Import", "Rotate"], body=b_photos, flows=[
        ("T", ["Add to Album", "Album"], "Add 3 photos to", "pick", ["Garden", "Seaside 2024", "Pets", "Food", "Mountains", "Birthday"], ["Click {o} and put the photos in {t}."]),
        ("T", ["Filter", "Filters", "Show Only"], "Show only", "pick", ["Stills", "Videos", "Screenshots", "Edited", "Portraits", "Panoramas"], ["Open {o} and show only {t}."]),
        ("T", ["Adjust", "Enhance", "Retouch"], "Choose a look", "pick", ["Auto", "Warm", "Cool", "Vivid", "Mono", "Fade"], ["Open {o} and apply the {t} look."]),
        ("T", ["Delete Photos", "Remove Photos"], "Delete 3 photos?", "sure", ["Delete", "Remove", "Delete them"], []),
        ("N", ["Albums", "Memories", "Trips"], "Made by you", "pick", ["Autumn walk", "New flat", "Oslo weekend", "Baking", "Allotment", "Graduation"], ["Go to {o} and open {t}."]),
        ("F", ["Slideshow", "Thumbnails", "Grid options"], "Display", "turn", ["Show captions", "Live previews", "Show dates", "Loop videos", "Square thumbnails"], []),
    ]),
    "tables": dict(app="Tables", menu="Data", titles=["Household", "Budget 2026", "Costs"], nav=["Summary", "Income", "Outgoings", "Forecast"], tools=["Undo", "Share"], body=b_tables, flows=[
        ("T", ["Insert", "Add"], "Insert", "pick", ["Row above", "Row below", "Column left", "Column right", "Chart", "Pivot table"], ["Open {o} and choose {t}."]),
        ("T", ["Number Format", "Format Cells"], "Show numbers as", "pick", ["Automatic", "Currency", "Percent", "Date", "Scientific", "Text"], ["Open {o} and set the cells to {t}."]),
        ("T", ["Sort Rows", "Sort Range"], "Sort the selected rows", "pick", ["A to Z", "Z to A", "Smallest first", "Largest first", "By colour"], ["Click {o} and sort {t}."]),
        ("T", ["Clear Sheet", "Reset Sheet"], "Clear every cell in this sheet?", "sure", ["Clear", "Erase", "Clear all"], []),
        ("N", ["Charts", "Named ranges", "Templates"], "In this workbook", "pick", ["Monthly totals", "Year on year", "Cost split", "Headcount", "Cash flow", "Top ten"], ["Go to {o} and open {t}."]),
        ("F", ["Formula options", "Calculation", "Sheet options"], "This sheet", "turn", ["Show formulas", "Gridlines", "Freeze header", "Iterative calculation", "Protect sheet"], []),
    ]),
    "boards": dict(app="Boards", menu="Card", titles=["Website", "Launch plan", "Team board"], nav=["My tasks", "This week", "Backlog", "Timeline"], tools=["New Card", "Invite"], body=b_boards, flows=[
        ("T", ["Assign", "Assign To", "Owner"], "Give this card to", "pick", ["Hana", "Ivo", "Jorge", "Kirra", "Lev", "Mina", "Noor"], ["Click {o} and give the card to {t}."]),
        ("T", ["Label", "Labels", "Tag"], "Label this card", "pick", ["Bug", "Feature", "Design", "Research", "Urgent", "Blocked"], ["Open {o} and mark the card as {t}."]),
        ("T", ["Move Card", "Send To"], "Move this card to", "pick", ["Top of column", "Bottom of column", "Next sprint", "Icebox", "Another board"], ["Click {o} and choose {t}."]),
        ("T", ["Archive Board", "Close Board"], "Archive this board?", "sure", ["Archive", "Close it", "Archive it"], []),
        ("N", ["All Boards", "Projects", "Sprints"], "Your boards", "pick", ["Website refresh", "Mobile app", "Q1 planning", "Hiring", "Office move", "Support queue"], ["Go to {o} and open {t}."]),
        ("F", ["Board settings", "Card display", "Automation"], "On this board", "turn", ["Show due dates", "Card covers", "Compact cards", "Show avatars", "Auto-archive done"], []),
    ]),
    "weather": dict(app="Weather", menu="Places", titles=["Elmfield", "Harbour Point", "Stonebridge"], nav=["Now", "Hourly", "10-day", "Radar"], tools=["Refresh", "Locate Me"], body=b_weather, flows=[
        ("T", ["Units", "Measure In"], "Units", "pick", ["Celsius", "Fahrenheit", "Metres per second", "Miles per hour", "Knots"], ["Open {o} and switch to {t}."]),
        ("T", ["Add Place", "Add City", "New Location"], "Add a place", "pick", ["North Ridge", "Lake Varna", "Port Amelia", "Greenhollow", "Castle Rock", "Sandy Bay"], ["Click {o} and add {t}."]),
        ("T", ["Map Layer", "Layers", "Overlay"], "Show on the map", "pick", ["Temperature", "Rain", "Wind", "Clouds", "Air quality", "Pressure"], ["Open {o} and show {t} on the map."]),
        ("T", ["Remove Place", "Delete Place"], "Remove this place from your list?", "sure", ["Remove", "Delete", "Remove it"], []),
        ("N", ["Saved places", "My List", "Locations"], "Your places", "pick", ["Grandma's house", "Office", "Campsite", "Ski lodge", "Riverside", "Marina"], ["Go to {o} and open {t}."]),
        ("F", ["Notifications", "Warnings", "Tell me about"], "Tell me about", "turn", ["Rain in the next hour", "Severe weather", "Daily summary", "Frost warning", "High pollen"], []),
    ]),
    "contacts": dict(app="Contacts", menu="Card", titles=["Address Book", "People", "Everyone"], nav=["All contacts", "Family", "Colleagues", "Neighbours"], tools=["New Contact", "Merge"], body=b_contacts, flows=[
        ("T", ["Add Field", "Add Info"], "Add a field", "pick", ["Phone", "Email", "Birthday", "Address", "Website", "Nickname"], ["Click {o} and add a {t} field."]),
        ("T", ["Share Card", "Send Card"], "Share this card", "pick", ["Copy link", "As a file", "Message", "Print", "QR code"], ["Open {o} and choose {t}."]),
        ("T", ["Add to Group", "Group"], "Add to a group", "pick", ["Book club", "Football", "Choir", "Parents", "Volunteers", "Old flatmates"], ["Click {o} and add this person to {t}."]),
        ("T", ["Delete Contact", "Remove Contact"], "Delete this contact?", "sure", ["Delete", "Remove", "Delete card"], []),
        ("N", ["Duplicates", "Suggestions", "Recently added"], "Take a look at these", "pick", ["Otto Lind", "Pia Moreau", "Quinn Rader", "Rosa Tamm", "Sven Aho", "Tariq Bell"], ["Go to {o} and open {t}."]),
        ("F", ["Card options", "Display", "Sorting"], "Cards", "turn", ["Show nicknames", "Sort by surname", "Show birthdays", "Short names", "Private card"], []),
    ]),
    # The kinds below are for the test set only.
    "call": dict(app="Huddle", menu="Call", titles=["Weekly catch-up", "Design review", "Planning"], nav=["Meeting", "People", "Messages", "Agenda"], tools=["Invite", "Record"], body=b_call, flows=[
        ("T", ["Camera", "Video Source"], "Use this camera", "pick", ["Built-in camera", "Desk camera", "Phone camera", "Virtual camera", "No camera"], ["Open {o} and switch to {t}."]),
        ("T", ["Reactions", "React"], "Send a reaction", "pick", ["Clap", "Thumbs up", "Heart", "Laugh", "Raise hand", "Wave"], ["Click {o} and send {t}."]),
        ("T", ["Background", "Backdrop"], "Behind you", "pick", ["Blur", "Bookshelf", "Beach", "Office loft", "Plain grey", "Nothing"], ["Open {o} and choose {t}."]),
        ("T", ["End Call", "Hang Up"], "End this call?", "sure", ["End for everyone", "Leave quietly", "End now"], []),
        ("N", ["Breakout rooms", "Rooms", "Side rooms"], "Join a room", "pick", ["Room Maple", "Room Birch", "Room Cedar", "Room Willow", "Room Aspen"], ["Go to {o} and join {t}."]),
        ("F", ["Call settings", "Audio settings", "More options"], "During calls", "turn", ["Noise removal", "Captions", "Mirror my video", "Mute on entry", "Hide self view"], []),
    ]),
    "editor": dict(app="Codepad", menu="Selection", titles=["orders.py", "report.py", "main.py"], nav=["Explorer", "Find in Files", "Source control", "Extensions"], tools=["Split", "Terminal"], body=b_editor, flows=[
        ("T", ["Run", "Run Task", "Tasks"], "Run a task", "pick", ["Build project", "Run tests", "Start server", "Lint files", "Format document", "Clean build"], ["Open {o} and start {t}."]),
        ("T", ["Language", "Syntax", "File Type"], "Treat this file as", "pick", ["Python", "Rust", "TypeScript", "Go", "Kotlin", "Markdown", "JSON"], ["Open {o} and set it to {t}."]),
        ("T", ["Theme", "Colour Theme"], "Colour theme", "pick", ["Solar Dawn", "Midnight Ink", "Paperwhite", "Forest Floor", "High contrast"], ["Click {o} and choose {t}."]),
        ("T", ["Discard Changes", "Revert File"], "Throw away your changes to this file?", "sure", ["Discard", "Revert", "Throw away"], []),
        ("N", ["Problems", "Outline", "Bookmarks"], "In this file", "pick", ["Unused variable", "Missing return type", "Line too long", "Unreachable code", "Shadowed name"], ["Go to {o} and open {t}."]),
        ("F", ["Editor settings", "Editor options", "Text options"], "Editor", "turn", ["Word wrap", "Minimap", "Line numbers", "Format on save", "Auto save"], []),
    ]),
    "podcasts": dict(app="Podcasts", menu="Episode", titles=["Up Next", "This Week", "On the Go"], nav=["Home", "Following", "Latest", "Saved"], tools=["Play", "Skip"], body=b_podcasts, flows=[
        ("T", ["Speed", "Playback Speed"], "Play at", "pick", ["0.8x", "1x", "1.25x", "1.5x", "2x"], ["Open {o} and set it to {t}."]),
        ("T", ["Sleep Timer", "Stop After"], "Stop playing after", "pick", ["5 minutes", "15 minutes", "30 minutes", "45 minutes", "End of episode"], ["Click {o} and choose {t}."]),
        ("T", ["Share Episode", "Send Episode"], "Share this episode", "pick", ["Copy link", "Email", "Message", "Post to feed", "Embed code"], ["Open {o} and choose {t}."]),
        ("T", ["Unfollow", "Unsubscribe"], "Stop following this show?", "sure", ["Unfollow show", "Stop following", "Unfollow now"], []),
        ("N", ["Shows", "Categories", "Charts"], "Your shows", "pick", ["Kitchen Science", "The Long Walk", "Tiny Histories", "Night Garden", "Code and Coffee", "Maps of Nowhere"], ["Go to {o} and open {t}."]),
        ("F", ["Episode options", "Listening", "Queue options"], "When listening", "turn", ["Skip silences", "Boost voices", "Auto-download", "Hide played episodes", "Continuous play"], []),
    ]),
    "clock": dict(app="Clock", menu="Timer", titles=["Stopwatch", "Laps", "Training"], nav=["World clock", "Timers", "Bedtime", "Countdown"], tools=["Lap", "Start"], body=b_clock, flows=[
        ("T", ["Add Alarm", "New Alarm"], "Repeat this alarm", "pick", ["Every day", "Weekdays", "Weekends", "Mondays", "Never"], ["Click {o} and make it repeat {t}."]),
        ("T", ["Alarm Sound", "Tone", "Ringtone"], "Sound", "pick", ["Chimes", "Radar", "Birdsong", "Marimba", "Slow rise", "Bell tower"], ["Open {o} and choose {t}."]),
        ("T", ["Add City", "Add Clock"], "Add a clock for", "pick", ["Port Selene", "Arden Bay", "Mount Olwen", "Saffron Hill", "Greywater"], ["Click {o} and add {t}."]),
        ("T", ["Reset All", "Clear Laps"], "Clear all the laps?", "sure", ["Reset", "Clear", "Reset laps"], []),
        ("N", ["Alarms", "Presets", "Routines"], "Saved", "pick", ["Wake up", "Gym", "School run", "Take medicine", "Tea break", "Wind down"], ["Go to {o} and open {t}."]),
        ("F", ["Timer options", "When a timer ends", "Clock options"], "Clock", "turn", ["24-hour time", "Show seconds", "Vibrate", "Gradual volume", "Keep screen on"], []),
    ]),
    "downloads": dict(app="Fetcher", menu="Transfer", titles=["Transfers", "Queue", "This Week"], nav=["Everything", "Active", "Finished", "Scheduled"], tools=["Add Link", "Pause"], body=b_downloads, flows=[
        ("T", ["Speed Limit", "Limit", "Throttle"], "Limit speed to", "pick", ["No limit", "500 KB a second", "1 MB a second", "5 MB a second", "10 MB a second"], ["Open {o} and choose {t}."]),
        ("T", ["Save To", "Destination", "Folder"], "Save new files to", "pick", ["Desktop", "Documents", "Downloads", "External disk", "Ask every time"], ["Click {o} and choose {t}."]),
        ("T", ["Schedule", "Start At"], "Start downloads", "pick", ["Now", "Tonight", "Off-peak hours", "When idle", "Tomorrow morning"], ["Open {o} and choose {t}."]),
        ("T", ["Cancel All", "Stop All"], "Stop every download?", "sure", ["Stop downloads", "Stop them", "Cancel them"], []),
        ("N", ["Failed", "History", "Bin"], "Not finished", "pick", ["atlas-maps.zip", "lecture-07.mp4", "fonts-pack.tar", "drivers-2.4.pkg", "survey-data.csv", "backup-may.img"], ["Go to {o} and open {t}."]),
        ("F", ["Transfer settings", "Connection", "Advanced"], "Transfers", "turn", ["Resume automatically", "Verify checksums", "Use mobile data", "Open when done", "Limit on battery"], []),
    ]),
}
TRAIN_KINDS = ["calendar", "music", "chat", "notes", "photos", "tables", "boards", "weather", "contacts"]
TEST_KINDS = ["call", "editor", "podcasts", "clock", "downloads"]
TRAIN_ACCENTS = ["blue", "purple", "pink", "red", "orange"]
MENUS = ["File", "Edit", "View", "Window", "Help"]
KEEP = ["Cancel", "Not Now", "Go Back", "Keep"]  # the button that is not the one asked for
CLOSE = ["Done", "OK", "Apply"]

# Ways of asking, when the flow has none of its own or to vary it.
ASK = {
    ("T", "pick"): ["Click {o} and choose {t}.", "Open {o} and pick {t}.", "Press {o}, then select {t}."],
    ("T", "turn"): ["Click {o} and turn on {t}.", "Open {o} and switch on {t}.", "Press {o}, then enable {t}."],
    ("T", "sure"): ["Click {o}, then press {t} to confirm.", "Press {o} and confirm with {t}.", "Choose {o} and then click {t}."],
    ("N", "pick"): ["Go to {o} and open {t}.", "Open {o} and choose {t}.", "Switch to {o}, then click {t}."],
    ("F", "turn"): ["Expand {o} and turn on {t}.", "Open {o} and switch on {t}.", "Show {o}, then enable {t}."],
}
FIRST = {"T": ["Click {o}", "Press {o}", "Open {o}"], "N": ["Go to {o}", "Open {o}", "Switch to {o}"], "F": ["Expand {o}", "Open {o}", "Show {o}"]}
THEN = {"T": [", then click {b}.", " and then press {b}.", ", and after that click {b}."], "N": [", then go to {b}.", " and then open {b}.", ", and after that switch to {b}."], "F": [", then expand {b}.", " and then open {b}."]}


def check_words():
    """No two controls of one app may share a label, or a task that names one could be read two ways."""
    for name, k in KINDS.items():
        shell = MENUS + [k["app"], k["menu"], *k["titles"], *k["nav"], *k["tools"], *KEEP, *CLOSE] + [o for f in k["flows"] for o in f[1]]
        low = [s.lower() for s in shell]
        assert len(set(low)) == len(low), (name, [s for s in low if low.count(s) > 1])
        for f in k["flows"]:
            options = [o.lower() for o in f[4]]
            assert len(set(options)) == len(options) and not set(options) & set(low), (name, f[1], set(options) & set(low))
            assert (f[0], f[3]) in ASK, (name, f[1])


# ---------------------------------------------------------------- one episode

def other_window(r):
    """A second, small window that has nothing to do with the task."""
    x, y, which = r.randint(20, 1560), r.randint(50, 640), r.choice(["note", "meter", "sums"])
    if which == "note":
        text = "".join(f"<div>{t}</div>" for t in r.sample(["Parcel arrives Thursday", "Water the fern", "Bins out on Tuesday", "Ring the plumber", "Return library books", "Passport photos!"], 4))
        return f'<div class="win" style="left:{x}px;top:{y}px;width:250px;height:210px;background:{r.choice(["#fdf1a0", "#cfe8ff", "#ffd6e0"])};color:#3d3a2a;padding:14px 16px;font-size:14px;line-height:1.9">{text}</div>'
    if which == "meter":
        bars = "".join(f'<i style="display:block;flex:1;height:{r.randint(8, 100)}%;background:#4f9cf0;border-radius:2px"></i>' for _ in range(24))
        return f'<div class="win" style="left:{x}px;top:{y}px;width:320px;height:210px;background:#202024;color:#dcdce0;padding:12px 14px"><div class="lights"><i></i><i></i><i></i></div><div style="margin:10px 0 6px;font-weight:600">Processor load</div><div style="display:flex;align-items:flex-end;gap:3px;height:120px">{bars}</div></div>'
    keys = "".join(f'<div style="height:44px;border-radius:22px;background:{"#f59e0b" if k in "/*-+=" else "#55555c"};display:flex;align-items:center;justify-content:center;font-size:18px">{k}</div>' for k in "789/456*123-0.=+")
    return f'<div class="win" style="left:{x}px;top:{y}px;width:232px;height:320px;background:#2b2b30;color:#fff;padding:12px"><div class="lights"><i></i><i></i><i></i></div><div style="text-align:right;font-size:34px;font-weight:300;margin:6px 4px 10px">{r.randint(1, 9999)}</div><div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px">{keys}</div></div>'


def episode(split, i, kind, outside, attempt, seed):
    """Every choice for one episode, made from the seed. `attempt` counts how often it has been drawn before."""
    r = random.Random(f"{seed}/{split}/{i}/{attempt}")
    k, test = KINDS[kind], split == "test"
    e = SimpleNamespace(name=f"{split}-{i + 1:04d}-{kind}", kind=kind, outside=outside, app=k["app"], menus=MENUS[:3] + [k["menu"]] + MENUS[3:])
    e.dark = r.random() < 0.4
    e.family = "green" if test and r.random() < 0.5 else r.choice(TRAIN_ACCENTS)
    e.accent, e.shadow, e.wall, e.fs = r.choice(ACCENTS[e.family]), r.choice(SHADOWS), r.choice(WALLS), r.choice([13, 13.5, 14, 14.5, 15, 15.5, 16])
    e.title, e.layout = r.choice(k["titles"]), r.choice(["side", "side", "side", "tabs", "tabs"])

    # The flows of this kind, each with one of its names. The folding bar is sometimes a toolbar button instead.
    flows = [SimpleNamespace(where="T" if w == "F" and r.random() < 0.4 else w, opener=r.choice(names), heading=heading, verb=verb, options=options, say=say) for w, names, heading, verb, options, say in k["flows"]]
    f = r.choice([f for f in flows if not (outside and f.verb == "sure")])
    e.where, e.opener, e.heading, e.verb = f.where, f.opener, f.heading, f.verb

    # How what appears is shown. Nothing that blocks the rest of the window when the second click is outside it.
    if f.where == "N":
        e.style = "page"
    elif f.where == "F":
        e.style = "section"
    elif f.verb == "sure":
        e.style = r.choice(["dialog", "dialog", "sheet", "popover"])
    else:
        e.style = r.choice(["menu", "menu", "popover", "popover", "panel"] + ([] if outside else ["dialog", "dialog", "sheet"]) + (["palette"] * 3 if test else []))
    if e.style in ("menu", "palette"):
        e.mode = "rows"
    elif f.verb == "sure":
        e.mode = "buttons"
    elif f.verb == "turn":
        e.mode = r.choice(["switches", "checks"])
    else:
        e.mode = r.choice(["rows", "cards", "cards"] if e.style == "page" else ["rows", "radio", "chips"])
    e.dim = e.style == "dialog" and r.random() < 0.4
    e.foldat = r.choice(["top", "bottom", "bottom"])

    # The window: smaller when most of it is going to change, so the count of changed squares stays in range.
    large = e.style == "page" or e.dim or (e.style == "section" and e.foldat == "top")
    e.w, e.h = r.randint(760, 1080 if large else 1500), r.randint(480, 700 if large else 900)
    e.x, e.y = r.randint(8, W - e.w - 8), r.randint(36, 1000 - e.h)
    e.extra = other_window(r) if r.random() < 0.55 else ""
    e.body = k["body"](r)

    # The controls of the window. Toolbar buttons that would not fit are left out, never the one that is needed.
    tools = [f.opener for f in flows if f.where == "T"] + r.sample(k["tools"], r.randint(0, 2))
    r.shuffle(tools)
    room = lambda: 70 + e.fs * (5 + 0.68 * len(e.title) + sum(0.58 * len(t) + 2.4 for t in tools))
    while room() > e.w:
        tools.remove(next(t for t in tools if t != e.opener))
    cut = r.randint(0, min(len(tools), 2 if e.w < 1000 else 3))
    e.left, e.right = tools[:cut], tools[cut:]
    e.side = "left" if e.opener in e.left else "right"
    e.here = r.choice(k["nav"])
    e.nav = [f.opener for f in flows if f.where == "N"] + [e.here] + r.sample([n for n in k["nav"] if n != e.here], 2 if e.layout == "tabs" else r.randint(2, len(k["nav"]) - 1))
    r.shuffle(e.nav)
    e.fold = next((f.opener for f in flows if f.where == "F"), None)

    # What appears, and the control in it that is asked for.
    most = {"menu": 7, "palette": 7, "panel": 6, "popover": 6, "page": 6}.get(e.style, 5)
    e.options = [r.choice(f.options)] if f.verb == "sure" else r.sample(f.options, r.randint(2 if e.style == "menu" else 3, min(most, len(f.options))))
    e.target = r.choice(e.options)
    e.on = {o for o in e.options if o != e.target and r.random() < 0.4}
    e.current = r.choice([o for o in e.options if o != e.target] or [None])
    e.keep, e.close, e.swap = r.choice(KEEP), r.choice(CLOSE), r.random() < 0.25
    e.dx = {s: r.randint(-max(0, min(260, int(e.w / 2 - half * e.fs - 24))), max(0, min(260, int(e.w / 2 - half * e.fs - 24)))) for s, half in [("dialog", 11), ("sheet", 12), ("palette", 13.5)]}.get(e.style, 0)
    e.dy, e.pside = r.randint(10, 22), r.choice(["right", "right", "left"])
    e.hues = [r.randrange(360) for _ in e.options]
    e.keys = r.sample("BDEGJKLMRTUY", len(e.options))

    if outside:
        # The second click is on a control that was there before the first: another button, tab or bar.
        others = [("T", t) for t in tools if t != e.opener] + [("N", n) for n in e.nav if n not in (e.opener, e.here)] + [("F", e.fold)] * (e.fold not in (None, e.opener))
        place, e.target = r.choice(others)
        e.task = r.choice(FIRST[f.where]).format(o=e.opener) + r.choice(THEN[place]).format(b=e.target)
    else:
        e.task = r.choice(f.say + ASK[f.where, f.verb]).format(o=e.opener, t=e.target)
    return e


def choices(e, mark):
    """The choices inside what appears, in the form this episode shows them."""
    if e.mode == "rows":
        hint = lambda n: f'<span class="mut" style="margin-left:auto;padding-left:2em">&#8984;{e.keys[n]}</span>' if e.style == "palette" else ""
        out = "".join(f'<div class="opt"{mark(o)}>{o}{hint(n)}</div>' for n, o in enumerate(e.options))
    elif e.mode == "radio":
        out = "".join(f'<div class="opt"{mark(o)}><i class="dot{" on" if o == e.current else ""}"></i>{o}</div>' for o in e.options)
    elif e.mode == "chips":
        out = '<div class="chips">' + "".join(f'<div class="chip"{mark(o)}>{o}</div>' for o in e.options) + "</div>"
    elif e.mode == "switches":
        out = "".join(f'<div class="opt"><span>{o}</span><span class="switch{" on" if o in e.on else ""}"{mark(o)}></span></div>' for o in e.options)
    elif e.mode == "checks":
        out = "".join(f'<div class="opt"{mark(o)}><i class="box{" on" if o in e.on else ""}"></i>{o}</div>' for o in e.options)
    elif e.mode == "cards":
        out = '<div class="cards">' + "".join(f'<div class="card"{mark(o)}><i style="background:linear-gradient(180deg,hsl({h} 50% 64%),hsl({(h + 40) % 360} 45% 44%))"></i>{o}</div>' for o, h in zip(e.options, e.hues)) + "</div>"
    else:
        out = ""
    return f'<div class="list">{out}</div>' if e.style == "page" and e.mode == "rows" else out


def popup(e, mark):
    """What the first click brings up, for the ways of showing it that sit on top of the window."""
    head, inner = f'<div class="head">{e.heading}</div>', choices(e, mark)
    if e.verb == "sure":
        buttons = [f'<div class="pb">{e.keep}</div>', f'<div class="pb go"{mark(e.target)}>{e.target}</div>']
        foot = '<div class="foot">' + "".join(buttons[::-1] if e.swap else buttons) + "</div>"
        inner = f'<div class="pn">{"You can&rsquo;t undo this." if e.swap else "This cannot be undone."}</div>'
    elif e.style in ("dialog", "sheet"):
        foot = f'<div class="foot"><div class="pb">{e.keep}</div><div class="pb go">{e.close}</div></div>'
    else:
        foot = ""
    if e.style == "menu":
        return f'<div class="pop menu" style="{e.side}:0">{inner}</div>'
    if e.style == "popover":
        return f'<div class="pop over" style="{e.side}:0">{head}{inner}{foot}</div>'
    if e.style == "dialog":
        return ('<div class="dim"></div>' if e.dim else "") + f'<div class="pop dialog" style="left:calc(50% - 11em + {e.dx}px);top:{e.dy}%">{head}{inner}{foot}</div>'
    if e.style == "sheet":
        return f'<div class="pop sheet" style="left:calc(50% - 12em + {e.dx}px)">{head}{inner}{foot}</div>'
    if e.style == "palette":
        return f'<div class="pop palette" style="left:calc(50% - 13.5em + {e.dx}px);top:{e.dy}%"><div class="find">{GLASS}<span class="mut">Type a command</span></div>{inner}</div>'
    return f'<div class="panel" style="{e.pside}:0"><div class="head" style="display:flex">{e.heading}<span class="mut" style="margin-left:auto;font-weight:400">&#10005;</span></div>{inner}</div>'


def screen(e, opened, ids):
    """One screen of an episode, as a web page: before the first click or after it. `ids` names the controls to measure."""
    mark = lambda label: f" id={ids[label]}" if label in ids else ""
    up = popup(e, mark) if opened and e.where == "T" else ""

    def tool(label):
        lit = opened and label == e.opener
        return f'<div class="anchor"><div class="tool{" on" if lit else ""}"{mark(label)}>{label}</div>{up if lit and e.style in ("menu", "popover") else ""}</div>'

    bar = f'<div class="tbar"><div class="lights"><i></i><i></i><i></i></div><h1>{e.title}</h1>{"".join(map(tool, e.left))}<span style="flex:1"></span>{"".join(map(tool, e.right))}</div>'
    chosen = e.opener if opened and e.where == "N" else e.here
    nav = "".join(f'<div class="navi{" on" if n == chosen else ""}"{mark(n)}><i></i>{n}</div>' for n in e.nav)
    fold = ""
    if e.fold:
        unfolded = opened and e.where == "F"
        fold = f'<div class="foldbar"><div class="foldbtn"{mark(e.fold)}><span class="mut">{"&#9662;" if unfolded else "&#9656;"}</span>{e.fold}</div></div>' + (f'<div class="sect">{choices(e, mark)}</div>' if unfolded else "")
    body = f'<div class="body">{f"""<div class="page"><h2>{e.heading}</h2>{choices(e, mark)}</div>""" if opened and e.where == "N" else e.body}</div>'
    win = (
        f'<div class="win app" style="left:{e.x}px;top:{e.y}px;width:{e.w}px;height:{e.h}px;font-size:{e.fs}px;--a:{e.accent};--sh:{e.shadow};{DARK if e.dark else LIGHT}">'
        f'{bar}{f"""<div class="tabs">{nav}</div>""" if e.layout == "tabs" else ""}<div class="main">{f"""<div class="sidebar">{nav}</div>""" if e.layout == "side" else ""}'
        f'<div class="content">{fold + body if e.foldat == "top" else body + fold}{up if e.style == "panel" else ""}</div></div>{up if e.style in ("dialog", "sheet", "palette") else ""}</div>'
    )
    want = json.dumps([[i, label] for label, i in ids.items()])
    return desktop(e.app, e.menus, f"<style>{APP_CSS}body{{background:{e.wall}}}</style>{e.extra}{win}<script>const WANT={want};{CHECK}</script>", e.dark)


# ---------------------------------------------------------------- photographing and checking

def squares(a, b):
    """Which 32-pixel squares differ at all between two pictures, as rows and columns of yes and no."""
    return (a != b).any(2).reshape(H // UNIT, UNIT, W // UNIT, UNIT).any((1, 3))


def judge(e, out, first, second):
    """What is wrong with an episode as photographed, or nothing. Also fills in its two click boxes."""
    if len(first or []) != 12 or len(second or []) != 6:
        return "not measured"
    a, b = (np.asarray(Image.open(out / f"{e.name}-{n}.png")) for n in (0, 1))
    if a.shape != (H, W, 3) or b.shape != (H, W, 3):
        return "wrong size"
    (opener, later), (target,) = (first[:6], first[6:]), (second,)
    for box, seen in [(opener, 1), (target, 1)]:
        x0, y0, x1, y1, clear, count = box
        if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H):
            return "off the screen"
        if not clear:
            return "covered"
        if count != seen:
            return "label not unique"
    changed = squares(a, b)
    e.changed = int(changed.sum())
    if not FEWEST <= e.changed <= MOST:
        return "too few squares changed" if e.changed < FEWEST else "too many squares changed"
    e.boxes = [[x0, y0, x1 - 1, y1 - 1] for x0, y0, x1, y1, *_ in (opener, target)]
    x0, y0, x1, y1 = e.boxes[1]
    inside = bool(changed[(y0 + y1) // 2 // UNIT, (x0 + x1) // 2 // UNIT])
    if e.outside:
        # It was there before, in the same place, looking the same, and its label was there once.
        if later != target or not (a[y0 : y1 + 1, x0 : x1 + 1] == b[y0 : y1 + 1, x0 : x1 + 1]).all():
            return "the control outside changed"
        e.untouched = not changed[y0 // UNIT : y1 // UNIT + 1, x0 // UNIT : x1 // UNIT + 1].any()
        return "the control outside is in a changed square" if inside else None
    if later[5] != 0:
        return "the label was on the first screen"
    return None if inside else "the control inside is in a square that did not change"


def build(out, split, count, seed, kinds, pool):
    """Draws, photographs and checks the episodes of one set, drawing again those that fail, and writes the set."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "pages").mkdir(exist_ok=True)
    plan = random.Random(f"{seed}/{split}/plan")
    kind = [kinds[n % len(kinds)] for n in range(count)]
    outside = [n < round(count * OUTSIDE) for n in range(count)]
    plan.shuffle(kind)
    plan.shuffle(outside)
    kept, attempt, again = {}, [0] * count, Counter()
    todo = list(range(count))
    while todo:
        episodes, jobs = [], []
        for i in todo:
            e = episode(split, i, kind[i], outside[i], attempt[i], seed)
            later = {e.target: "later"}  # on the first screen: where the second control is, if it is there at all
            for n, ids in enumerate([{e.opener: "target", **later}, {e.target: "target"}]):
                path = out / "pages" / f"{e.name}-{n}.html"
                path.write_text(screen(e, n == 1, ids))
                jobs.append((str(path), str(out / f"{e.name}-{n}.png")))
            episodes.append(e)
        boxes = list(pool.map(shoot, jobs))
        todo = []
        for n, e in enumerate(episodes):
            i = int(e.name.split("-")[1]) - 1
            wrong = judge(e, out, boxes[2 * n], boxes[2 * n + 1])
            if wrong:
                again[wrong] += 1
                attempt[i] += 1
                assert attempt[i] < 30, f"{e.name}: {wrong}, thirty times over"
                todo.append(i)
            else:
                e.attempts = attempt[i] + 1
                kept[i] = e
    done = [kept[i] for i in range(count)]

    cases = [{"name": e.name, "task": e.task, "steps": [{"screen": f"{e.name}-{n}.png", "expect": {"click": e.boxes[n]}} for n in (0, 1)]} for e in done]
    (out / "cases.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False) + "\n")
    about = [{"name": e.name, "kind": e.kind, "second_click": "outside" if e.outside else "inside", "appears": e.style, "choices": e.mode, "opened_from": {"T": "toolbar", "N": e.layout, "F": "bar"}[e.where], "first_label": e.opener, "second_label": e.target, "accent": e.family, "dark": e.dark, "font": e.fs, "window": [e.x, e.y, e.w, e.h], "squares_changed": e.changed, "times_drawn": e.attempts} for e in done]
    (out / "about.json").write_text(json.dumps(about, indent=1, ensure_ascii=False) + "\n")

    shown, cols, small = done[:48], 6, (480, 272)
    sheet = Image.new("RGB", (cols * small[0], ((len(shown) + cols - 1) // cols) * (small[1] + 22)), (20, 20, 22))
    draw = ImageDraw.Draw(sheet)
    for n, e in enumerate(shown):
        im = Image.open(out / f"{e.name}-1.png")
        ImageDraw.Draw(im).rectangle(e.boxes[1], outline=(255, 0, 60) if not e.outside else (0, 200, 255), width=5)
        x, y = (n % cols) * small[0], (n // cols) * (small[1] + 22)
        sheet.paste(im.resize(small, Image.LANCZOS), (x, y + 22))
        draw.text((x + 6, y + 5), f"{e.name[len(split) + 1:]}: {e.task}"[:78], fill=(235, 235, 235))
    sheet.save(out / "sheet.png")

    n = np.array([e.changed for e in done])
    outs = [e for e in done if e.outside]
    print(f"{split}: {len(done)} episodes, {len(set(e.kind for e in done))} kinds ({', '.join(kinds)})")
    print(f"  second click inside what appeared: {len(done) - len(outs)}, outside it: {len(outs)} (of those, {sum(e.untouched for e in outs)} touch no changed square at all)")
    print(f"  squares changed, of {(W // UNIT) * (H // UNIT)}: least {n.min()}, median {int(np.median(n))}, 90th percentile {int(np.percentile(n, 90))}, most {n.max()}")
    print(f"  appears as: {dict(Counter(e.style for e in done).most_common())}")
    print(f"  drawn again: {sum(again.values())} {dict(again.most_common())}")


def main():
    ask = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("out")
    ask.add_argument("--train", type=int, default=400)
    ask.add_argument("--test", type=int, default=150)
    ask.add_argument("--seed", type=int, default=1)
    args = ask.parse_args()
    check_words()
    assert not set(TRAIN_KINDS) & set(TEST_KINDS) and set(TRAIN_KINDS) | set(TEST_KINDS) == set(KINDS)
    began, out = time.time(), Path(args.out).resolve()
    with ThreadPoolExecutor(8) as pool:
        build(out / "train", "train", args.train, args.seed, TRAIN_KINDS, pool)
        build(out / "test", "test", args.test, args.seed, TEST_KINDS, pool)
    print(f"{args.train + args.test} episodes in {out}, in {time.time() - began:.0f} seconds")


if __name__ == "__main__":
    main()
