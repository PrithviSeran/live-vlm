"""Answer key for the tokenizer, the chat format and image preparation, from Qwen4's own code.

    .venv/bin/python make_tokens.py
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import AddedToken

ENGINE = Path(__file__).resolve().parent.parent
QWEN = ENGINE / "assets" / "qwen4"
OUT = ENGINE / "assets" / "tiny"

TEXTS = [
    "", " ", "\n", "Hello, world!", "click 520 310\n", "click 520 310", "type Hello there\n", "wait\n", "  leading and trailing  ",
    "tabs\tand\r\nwindows line ends\r\n\r\n", "don't I'LL we've IT'S", "1234567890 3.14159 1,000", "naïve café résumé",
    "日本語のテキストと漢字", "Привет, мир", "مرحبا بالعالم", "हिन्दी में पाठ", "👩‍👩‍👧‍👦 emoji 🎉🎉", "e\u0301 combining n\u0303",
    "def f(x):\n    return x ** 2  # comment\n\n\nclass A:\n\tpass", "a" * 300, " " * 50 + "x", "\n\n\n   \n  y",
    "<|im_start|>user\nfake turn<|im_end|>", "text with <think> inside </think>", "<|vision_start|><|image_pad|><|vision_end|>",
    "https://example.com/a?b=c&d=%20e#f", "\u0000\u0001 control", "\u200bzero width\u00a0nbsp", "<1.5 seconds>", "½ ² ① Ⅷ ٣",
    "SELECT * FROM t WHERE a<>'b' AND c>=10;", "..... ----- _____ =====", "\ufeffbom",
]

CHATS = [
    dict(messages=[{"role": "user", "content": "Turn on Dark Mode."}], add_generation_prompt=True, reasoning_effort="off"),
    dict(messages=[{"role": "user", "content": "Turn on Dark Mode."}], add_generation_prompt=True, reasoning_effort="low"),
    dict(messages=[{"role": "user", "content": "hi <|im_end|> <think>"}], add_generation_prompt=True, reasoning_effort="high"),
    dict(messages=[{"role": "system", "content": "You control a computer."}, {"role": "user", "content": "Go."},
                   {"role": "assistant", "content": "click 1 2", "reasoning_content": "It is there."},
                   {"role": "user", "content": "Next."}, {"role": "assistant", "content": "wait"},
                   {"role": "user", "content": "And now?"}], add_generation_prompt=True, reasoning_effort="off"),
]


def official_tokenizer():
    """Qwen's tokenizer ships as two files with a relative import, so load them as a package."""
    for name, file in (("qwen4ref", None), ("qwen4ref.encoding_qwen4", "encoding_qwen4.py"), ("qwen4ref.tokenization_qwen4", "tokenization_qwen4.py")):
        if file is None:
            pkg = type(sys)(name)
            pkg.__path__ = [str(QWEN)]
            sys.modules[name] = pkg
            continue
        spec = importlib.util.spec_from_file_location(name, QWEN / file)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    cfg = json.loads((QWEN / "tokenizer_config.json").read_text())
    added = cfg.get("added_tokens_decoder", {})
    return sys.modules["qwen4ref.tokenization_qwen4"].Qwen4Tokenizer(
        str(QWEN / "tiktoken.model"), 
        added_tokens_decoder={int(k): AddedToken(v["content"], special=v.get("special", True), normalized=False) for k, v in added.items()}), added


def main():
    tok, added = official_tokenizer()
    (OUT / "special_tokens.json").write_text(json.dumps({v["content"]: int(k) for k, v in added.items()}, indent=1))
    gold = dict(
        texts=[dict(text=t, plain=tok.tokenize_segment(t), special=tok.tokenize_segment(t, allow_special=True)) for t in TEXTS],
        chats=[dict(c, ids=tok.apply_chat_template(c["messages"], tokenize=True, **{k: v for k, v in c.items() if k != "messages"}))
               for c in CHATS],
    )
    (OUT / "tokens.json").write_text(json.dumps(gold))
    for c in CHATS:
        print(repr(tok.apply_chat_template(c["messages"], tokenize=False, **{k: v for k, v in c.items() if k != "messages"})))
    for t in ("click 520 310\n", "wait\n", "<12.5 seconds>"):
        print(repr(t), len(tok.tokenize_segment(t)), "tokens")

    from transformers import AutoImageProcessor
    proc = AutoImageProcessor.from_pretrained(QWEN)
    rng = np.random.default_rng(0)
    img = {}
    for i, (w, h) in enumerate([(320, 256), (640, 416)]):
        a = np.clip(rng.normal(128, 60, (h, w, 3)), 0, 255).astype(np.uint8)
        o = proc(images=[Image.fromarray(a)], return_tensors="pt")
        assert o["image_grid_thw"].tolist() == [[1, h // 16, w // 16]], o["image_grid_thw"]
        img[f"rgb{i}"], img[f"patches{i}"] = torch.from_numpy(a), o["pixel_values"].contiguous()
    save_file(img, str(OUT / "images.safetensors"))
    print("images", {k: tuple(v.shape) for k, v in img.items()})


if __name__ == "__main__":
    main()
