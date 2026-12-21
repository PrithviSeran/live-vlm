"""Answer key for the real vision encoder: 20 drawn screens, run through the official code.

    .venv/bin/python make_screens.py
"""

import json
import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from safetensors.torch import load_file, save_file
from transformers import AutoImageProcessor, Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel

ENGINE = Path(__file__).resolve().parent.parent
ASSETS = ENGINE / "assets"
WORDS = "File Edit View Window Help Settings Appearance Dark Light Auto Save Cancel Delete Send Reply Archive Search".split()


def screen(seed, w, h):
    """A drawn stand-in for a desktop, so nobody's real screen is stored."""
    r = random.Random(seed)
    img = Image.new("RGB", (w, h), tuple(r.randrange(256) for _ in range(3)))
    d = ImageDraw.Draw(img)
    fonts = [ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", s) for s in (9, 12, 16, 24)]
    d.rectangle([0, 0, w, 22], fill=(236, 236, 236))
    for i, word in enumerate(WORDS[:5]):
        d.text((12 + 60 * i, 4), word, font=fonts[1], fill=(20, 20, 20))
    for _ in range(r.randrange(2, 5)):
        x, y = r.randrange(0, w // 2), r.randrange(30, h // 2)
        ww, hh = r.randrange(w // 4, w // 2), r.randrange(h // 4, h // 2)
        dark = r.random() < 0.4
        d.rounded_rectangle([x, y, x + ww, y + hh], 8, fill=(32, 32, 36) if dark else (250, 250, 250), outline=(120, 120, 120))
        for line in range(y + 12, y + hh - 24, r.choice([14, 20, 30])):
            text = " ".join(r.choices(WORDS, k=r.randrange(1, 6))) + f" {r.randrange(10000)}"
            d.text((x + 12, line), text, font=r.choice(fonts[:3]), fill=(230, 230, 230) if dark else (30, 30, 30))
        d.rounded_rectangle([x + ww - 80, y + hh - 30, x + ww - 10, y + hh - 8], 6, fill=(0, 122, 255))
        d.text((x + ww - 66, y + hh - 27), r.choice(WORDS), font=fonts[1], fill="white")
    return img


@torch.no_grad()
def main():
    config = Qwen4MoeConfig.from_pretrained(ASSETS / "qwen4").vision_config
    model = Qwen4MoeVisionModel(config).float().eval()
    weights = {k.removeprefix("model.visual."): v.float() for k, v in load_file(str(ASSETS / "vision" / "model.safetensors")).items()}
    model.load_state_dict(weights, strict=True)
    proc = AutoImageProcessor.from_pretrained(ASSETS / "qwen4")
    sizes = [(960, 608)] * 14 + [(640, 416), (1280, 800), (320, 256), (416, 960)] + [(1920, 1216)] * 2
    gold = {}
    for i, (w, h) in enumerate(sizes):
        img = screen(i, w, h)
        x = proc(images=[img], return_tensors="pt")
        assert x["image_grid_thw"].tolist() == [[1, h // 16, w // 16]], x["image_grid_thw"]
        out = model(x["pixel_values"], grid_thw=x["image_grid_thw"]).pooler_output
        gold[f"{i:02}.rgb"] = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).reshape(h, w, 3).clone()
        gold[f"{i:02}.tokens"] = out.contiguous()
        print(f"{i:02} {w} x {h}: {out.shape[0]} tokens, size {out.abs().mean():.3f}", flush=True)
    save_file(gold, str(ASSETS / "vision" / "gold.safetensors"))


if __name__ == "__main__":
    main()
