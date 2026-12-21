"""Speaks every phrase the cases have someone say, into `CASES/sound/NAME-STEP.wav`, for `play` to send as sound.

    python3 reference/make_sounds.py assets/cases

Uses the Mac's own `say`. The files are one channel of 16-bit samples at 24,000 a second, which is what the ears take.
"""

import json
import subprocess
import sys
from pathlib import Path

folder = Path(sys.argv[1])
(folder / "sound").mkdir(exist_ok=True)
for case in json.loads((folder / "cases.json").read_text()):
    for n, step in enumerate(case["steps"]):
        if "heard" in step:
            file = folder / "sound" / f"{case['name']}-{n}.wav"
            subprocess.run(["say", "-o", str(file), "--data-format=LEI16@24000", step["heard"]], check=True)
            print(file.name, "|", step["heard"])
