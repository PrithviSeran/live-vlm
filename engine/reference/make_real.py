"""The answer key for a real checkpoint: what the official Qwen4 code computes for the inputs the engine wrote down.

    target/release/real inputs --model MODEL --screen SCREEN.png --out inputs.safetensors
    .venv/bin/python reference/make_real.py MODEL inputs.safetensors gold.safetensors --device cuda --dtype bf16
    target/release/real match --model MODEL --inputs inputs.safetensors --gold gold.safetensors --device cuda --dtype bf16

It records the final values and the most likely next token at every place, for a prompt of text and for the same prompt
with a screen in it, and 48 tokens written one at a time. It also reads the text in pieces, the way a stream arrives:
how far that is from reading it at once is how far the official code is from itself, and is the yardstick for the
engine.
"""

import argparse

import torch
from safetensors.torch import load_file, save_file
from transformers import DynamicCache, Qwen4MoeForConditionalGeneration
from transformers.models.qwen4_moe import modeling_qwen4_moe as official

DTYPES = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}


def settle_ties():
    """Sparse attention keeps the best-scoring past tokens, and the official code picks among exact ties arbitrarily.
    Its own `deterministic` option keeps the oldest. The answer key and the engine both use that: see make_tiny.py."""
    pick = official.select_topk_indices
    official.select_topk_indices = lambda scores, budget, deterministic=True: pick(scores, budget, True)


class Final:
    """Collects the model's final values, before they are turned into scores for the next token."""

    def __init__(self, model):
        self.parts = []
        self.handle = model.model.language_model.hyper_connection_mixer.register_forward_hook(self.keep)

    def keep(self, _module, _inputs, out):
        out = out[0] if isinstance(out, tuple) else out
        self.parts.append(out.detach().float().reshape(-1, out.shape[-1]).cpu())

    def take(self):
        self.handle.remove()
        return torch.cat(self.parts, 0)


class Layers:
    """Keeps what every part of every layer puts out, at the last few places of the prompt. If the engine and the
    official code disagree at the end, this shows in which layer they first part. With `whole`, each layer's output is
    also kept at every place, so that the engine can try each of its layers on exactly what the official one was given."""

    def __init__(self, model, last, whole=False):
        self.out, self.handles, self.last, self.whole = {}, [], last, whole
        text = model.model.language_model
        for i, layer in enumerate(text.layers):
            parts = {"layer": layer, "mlp": layer.mlp, "attn_mix": layer.attn_hyper_connection, "ple": layer.ple}
            parts["mixer"] = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
            for key, m in parts.items():
                if m is not None:
                    self.handles.append(m.register_forward_hook(self.keep(f"layers.{i}.{key}")))

    def keep(self, key):
        def f(_module, _inputs, out):
            out = out[0] if isinstance(out, tuple) else out
            rows = out.detach().reshape(-1, out.shape[-1] if out.dim() < 4 else out.shape[-2] * out.shape[-1])
            self.out[key] = rows.float()[-self.last:].cpu()
            if self.whole and key.endswith(".layer"):
                self.out["whole." + key.removesuffix(".layer")] = rows.cpu()
        return f

    def take(self):
        for h in self.handles:
            h.remove()
        return self.out


def scores(logits):
    """The most likely token at each place, how far it leads the runner-up, and the scores at the last place."""
    logits = logits.float()
    best = logits.topk(2, -1)
    return best.indices[:, 0].cpu(), (best.values[:, 0] - best.values[:, 1]).cpu(), logits[-1].cpu()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("inputs")
    p.add_argument("out")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="f32", choices=DTYPES)
    p.add_argument("--write", type=int, default=48)
    a = p.parse_args()
    dtype = DTYPES[a.dtype]
    # Straight onto the GPU: the real checkpoint is 114 GB.
    where = {} if a.device == "cpu" else {"device_map": {"": a.device}}
    model = Qwen4MoeForConditionalGeneration.from_pretrained(a.model, dtype=dtype, **where).eval()
    settle_ties()
    inp = load_file(a.inputs)
    gold = {}

    # 1. Text, all at once.
    ids = inp["text_ids"][None].to(a.device)
    n = ids.shape[1]
    final, layers = Final(model), Layers(model, 8, whole=True)
    logits = model(input_ids=ids, use_cache=False).logits[0]
    gold["text.final"] = final.take()
    kept = layers.take()
    gold.update({k: v for k, v in kept.items() if k.startswith("whole.")})
    gold.update({f"part.{k}": v for k, v in kept.items() if not k.startswith("whole.")})
    gold["text.top"], gold["text.lead"], gold["text.last"] = scores(logits)

    # 2. The same text in pieces, as a stream arrives.
    sizes = [1, 2, 5, 64, 100, 3]
    sizes = [s for s in sizes if s < n - sum(sizes[: sizes.index(s)])]
    sizes.append(n - sum(sizes))
    # Each layer is kept from the last piece, which is the measure of how far a layer may be off through rounding alone.
    cache, parts, final, layers = DynamicCache(config=model.config), [], Final(model), Layers(model, min(8, sizes[-1]))
    for part in ids.split(sizes, 1):
        parts.append(model(input_ids=part, cache=cache, use_cache=True).logits[0])
    gold["text.pieces_final"] = final.take()
    gold.update({f"pieces.{k}": v for k, v in layers.take().items()})
    gold["text.pieces_top"], _, gold["text.pieces_last"] = scores(torch.cat(parts, 0))

    # 3. Writing, one token at a time, always the most likely.
    cache = DynamicCache(config=model.config)
    logits = model(input_ids=ids, cache=cache, use_cache=True).logits[:, -1]
    wrote, lead = [], []
    for _ in range(a.write):
        best = logits.float().topk(2, -1).values[0]
        lead.append((best[0] - best[1]).item())
        nxt = logits.argmax(-1, keepdim=True)
        wrote.append(nxt.item())
        logits = model(input_ids=nxt, cache=cache, use_cache=True).logits[:, -1]
    gold["greedy.ids"], gold["greedy.lead"] = torch.tensor(wrote), torch.tensor(lead)

    # 4. A screen inside text.
    patches = inp["patches"].to(a.device, dtype)
    grid = inp["grid"].to(a.device)
    seq = inp["image_ids"][None].to(a.device)
    kinds = (seq == model.config.image_token_id).int()
    gold["image.features"] = model.model.visual(patches, grid_thw=grid).pooler_output.float().cpu()
    final = Final(model)
    logits = model(input_ids=seq, pixel_values=patches, image_grid_thw=grid, mm_token_type_ids=kinds, use_cache=False).logits[0]
    gold["image.final"] = final.take()
    gold["image.top"], gold["image.lead"], gold["image.last"] = scores(logits)

    save_file({k: v.contiguous().clone() for k, v in gold.items()}, a.out)
    same = (gold["text.pieces_top"] == gold["text.top"]).sum().item()
    print(f"text: {n} tokens; in pieces the official code picks the same next token at {same} of {n} places")
    print(f"wrote {len(wrote)} tokens; smallest lead {min(lead):.3f}")
    print(f"screen: {gold['image.features'].shape[0]} image tokens in a prompt of {seq.shape[1]}")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
