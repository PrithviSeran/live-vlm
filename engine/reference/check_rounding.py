"""How far rounding alone moves the real vision encoder: the official code in 32-bit against itself in 64-bit.

Saves every block's 64-bit output for a few of the screens, so the Rust encoder can be held to the same yardstick.

    .venv/bin/python check_rounding.py
"""

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoImageProcessor, Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel

from make_screens import ASSETS, screen

SCREENS = {14: (640, 416), 16: (320, 256), 17: (416, 960), 10: (960, 608), 8: (960, 608)}


@torch.no_grad()
def run(dtype):
    model = Qwen4MoeVisionModel(Qwen4MoeConfig.from_pretrained(ASSETS / "qwen4").vision_config).to(dtype).eval()
    weights = load_file(str(ASSETS / "vision" / "model.safetensors"))
    model.load_state_dict({k.removeprefix("model.visual."): v.to(dtype) for k, v in weights.items()}, strict=True)
    if dtype == torch.float64:
        # The rotation angles are made in 32-bit by default.
        for m in model.modules():
            for name, b in list(m.named_buffers(recurse=False)):
                if "inv_freq" in name:
                    n = b.numel() * 2
                    setattr(m, name, 1.0 / 10000.0 ** (torch.arange(0, n, 2, dtype=torch.float64) / n))
    proc = AutoImageProcessor.from_pretrained(ASSETS / "qwen4")
    out = {}
    for i, size in SCREENS.items():
        hooks = [b.register_forward_hook(lambda m, a, o, k=k: out.__setitem__(f"{i:02}.block{k:02}", (o[0] if isinstance(o, tuple) else o).double().clone())) for k, b in enumerate(model.blocks)]
        x = proc(images=[screen(i, *size)], return_tensors="pt")
        out[f"{i:02}.tokens"] = model(x["pixel_values"].to(dtype), grid_thw=x["image_grid_thw"]).pooler_output.double()
        [h.remove() for h in hooks]
    return out


def off(a, b):
    return ((a - b).abs().max() / b.pow(2).mean().sqrt()).item(), ((a - b).norm() / b.norm()).item()


if __name__ == "__main__":
    exact = run(torch.float64)
    single = run(torch.float32)
    for i in SCREENS:
        rows = [f"{off(single[f'{i:02}.{k}'], exact[f'{i:02}.{k}'])[0]:.1e}" for k in ("block00", "block08", "block17", "block26", "tokens")]
        worst, mean = off(single[f"{i:02}.tokens"], exact[f"{i:02}.tokens"])
        print(f"screen {i:02}, official 32-bit against 64-bit: blocks 0, 8, 17, 26 and result {rows}, overall {mean:.1e}")
    save_file({k: v.float().contiguous() for k, v in exact.items() if "tokens" in k or k.startswith(("14", "16"))}, str(ASSETS / "vision" / "exact.safetensors"))
