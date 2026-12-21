"""Downloads only the vision encoder (about 0.9 GB) out of the 114 GB checkpoint, using byte ranges.

    .venv/bin/python fetch_vision.py
"""

import json
import struct
import subprocess
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent
QWEN = ENGINE / "assets" / "qwen4"
OUT = ENGINE / "assets" / "vision"
BASE = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{(QWEN / 'REVISION').read_text().strip()}"


def fetch(file, start, end):
    r = subprocess.run(["curl", "-sSfL", "--retry", "5", "-r", f"{start}-{end - 1}", f"{BASE}/{file}"], capture_output=True, check=True)
    assert len(r.stdout) == end - start, (file, len(r.stdout), end - start)
    return r.stdout


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = {k: f for k, f in json.loads((QWEN / "model.safetensors.index.json").read_text())["weight_map"].items() if ".visual." in k}
    header, blobs, at = {}, [], 0
    for file in sorted(set(names.values())):
        size = struct.unpack("<Q", fetch(file, 0, 8))[0]
        index = json.loads(fetch(file, 8, 8 + size))
        mine = sorted((index[k]["data_offsets"], k) for k, f in names.items() if f == file)
        # Neighbouring tensors are fetched together.
        runs = []
        for (a, b), k in mine:
            if runs and a - runs[-1][1] < 1 << 20:
                runs[-1][1] = b
                runs[-1][2].append(k)
            else:
                runs.append([a, b, [k]])
        for a, b, keys in runs:
            data = fetch(file, 8 + size + a, 8 + size + b)
            for k in keys:
                s, e = index[k]["data_offsets"]
                blobs.append(data[s - a:e - a])
                header[k] = dict(dtype=index[k]["dtype"], shape=index[k]["shape"], data_offsets=[at, at + e - s])
                at += e - s
        print(f"{file}: {len(mine)} tensors in {len(runs)} requests, {at / 1e6:.0f} MB so far", flush=True)
    assert len(header) == len(names)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    with open(OUT / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for b in blobs:
            f.write(b)
    print(f"{len(header)} tensors, {sum(int(__import__('math').prod(v['shape'])) for v in header.values()) / 1e6:.1f} million parameters")


if __name__ == "__main__":
    main()
