"""Picks the made-up pages that test whether what was learned on photographs carries to screens.

    python3 reference/pick_pages.py assets/tune/test assets/tune/unseen

The fine-tune never trains on a screen. These 85 episodes of `make_pages.py`'s test set are answered before and after
it. 65 are those whose place to click is inside what appeared and cannot be worked out from the first screen: the
palette, dialog, sheet and panel are put somewhere new each time, where a menu or a popover hangs from the control
that opened it. 20 have the place to click outside what appeared, to see that nothing was lost there.
"""

import json
import shutil
import sys
from pathlib import Path

FREE = ("palette", "dialog", "sheet", "panel")


def main():
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    about = {a["name"]: a for a in json.loads((source / "about.json").read_text())}
    cases = json.loads((source / "cases.json").read_text())
    inside = [c for c in cases if about[c["name"]]["second_click"] == "inside" and about[c["name"]]["appears"] in FREE]
    outside = [c for c in cases if about[c["name"]]["second_click"] == "outside"][:20]
    picked = []
    for group, some in (("free", inside), ("outside", outside)):
        for case in some:
            for step in case["steps"]:
                shutil.copyfile(source / step["screen"], out / step["screen"])
            picked.append({**case, "name": f"{case['name']}-{group}"})
    (out / "cases.json").write_text(json.dumps(picked, indent=1))
    print(f"{len(inside)} with the place to click inside what appeared, placed freely; {len(outside)} with it outside -> {out}")


if __name__ == "__main__":
    main()
