"""Step 1: a tiny copy of Qwen4 and the answer key.

Builds a small random-weight Qwen4 with the official code, saves it under the same tensor names as the real
checkpoint, and records what the official code computes: every layer, the logits, 500 greedy tokens, and a prompt
with two images. The Rust engine is tested against these files.

    .venv/bin/python make_tiny.py
"""

import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import DynamicCache, Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
from transformers.models.qwen4_moe import modeling_qwen4_moe as official

ENGINE = Path(__file__).resolve().parent.parent
OUT = ENGINE / "assets" / "tiny"
EOS, IMAGE, VIDEO, VSTART, VEND = 1, 990, 991, 992, 993
VOCAB = 1000

TEXT = dict(
    vocab_size=VOCAB, hidden_size=64, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    hidden_act="silu", max_position_embeddings=65536, rms_norm_eps=1e-6, tie_word_embeddings=False,
    rope_parameters=dict(mrope_interleaved=True, mrope_section=[2, 1, 1], partial_rotary_factor=0.25,
                         rope_theta=10000000, rope_type="default"),
    linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
    linear_num_value_heads=4, moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=8,
    num_experts_per_tok=3, hc_count=4, hc_lowrank=16, ple_layer_ids=[2], ple_embed_dim=64, ple_conv_kernel_size=4,
    ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=1000, make_ngram_vocab_size_divisible_by=512,
    split_ngram_parts=4, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=32,
    indexer_compress_ratio=4, output_gate_type="sigmoid", eos_token_id=EOS, bos_token_id=EOS,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2,
)
VISION = dict(
    depth=2, hidden_size=32, hidden_act="gelu_pytorch_tanh", intermediate_size=64, num_heads=2, in_channels=3,
    patch_size=16, spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=64, num_position_embeddings=36,
)


def settle_ties():
    """Sparse attention keeps the best-scoring past tokens. Scores of exactly zero are common, and the official code
    picks among such ties arbitrarily, so reading the same text in pieces gave different answers (0.05 in the logits).
    Its own `deterministic` option keeps the oldest of the tied groups. The answer key and our engine both use that."""
    pick = official.select_topk_indices
    official.select_topk_indices = lambda scores, budget, deterministic=True: pick(scores, budget, True)


def randomise(model, seed):
    """Every weight gets a value that matters: the official init leaves several at zero, which would hide bugs."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("A_log"):
                p.copy_(torch.log(0.01 + 2 * torch.rand(p.shape, generator=g)))
            elif name.endswith("dt_bias"):
                p.copy_(-3 + torch.randn(p.shape, generator=g))
            elif "norm" in name.split(".")[-2] and p.ndim == 1:
                base = 1.0 if ("linear_attn.norm" in name or "visual" in name) and name.endswith("weight") else 0.0
                p.copy_(base + 0.1 * torch.randn(p.shape, generator=g))
            elif "conv1d" in name:
                p.copy_(0.4 * torch.randn(p.shape, generator=g))
            elif "embed" in name:
                p.copy_(torch.randn(p.shape, generator=g))
            elif p.ndim == 1:
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
            else:
                fan_in = p[0].numel() if p.ndim != 3 else p.shape[-1]
                scale = 3.0 if "gate.weight" in name else 1.0  # spread the experts' scores, so rounding can't flip them
                p.copy_(scale * torch.randn(p.shape, generator=g) / math.sqrt(fan_in))


def checkpoint_tensors(model):
    """state_dict, under the names used by the released checkpoint."""
    out = {}
    for name, t in model.state_dict().items():
        if name.endswith("ngram_embedding.weight"):
            parts = TEXT["split_ngram_parts"]
            for i, part in enumerate(t.chunk(parts, 0)):
                out[name.replace(".weight", f".shard_{i}.weight")] = part.clone()
        else:
            out[name] = t.clone()
    return out


class Recorder:
    """Records the output of every interesting module."""

    def __init__(self, text_model):
        self.out, self.handles = {}, []
        for i, layer in enumerate(text_model.layers):
            mods = {"layer": layer, "mlp": layer.mlp, "attn_mix": layer.attn_hyper_connection, "ple": layer.ple}
            mods["mixer"] = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
            for key, m in mods.items():
                if m is not None:
                    self.handles.append(m.register_forward_hook(self.hook(f"layers.{i}.{key}")))
        self.handles.append(text_model.hyper_connection_mixer.register_forward_hook(self.hook("final")))

    def hook(self, key):
        def f(_m, _i, o):
            self.out[key] = (o[0] if isinstance(o, tuple) else o).detach().float().clone().contiguous()
        return f

    def close(self):
        for h in self.handles:
            h.remove()


def test_ids():
    ids = torch.randint(2, 980, (1, 300), generator=torch.Generator().manual_seed(1))
    ids[0, [0, 57, 58, 200]] = EOS  # the n-gram table treats end-of-turn specially
    return ids


def drift(model):
    """How far the official code drifts from itself when it reads the same text in pieces: our yardstick."""
    ids, cache, pieces = test_ids(), DynamicCache(config=model.config), []
    whole = model(input_ids=ids, use_cache=False).logits
    for part in ids.split([1, 2, 5, 64, 100, 3, 125], 1):
        pieces.append(model(input_ids=part, cache=cache, use_cache=True).logits)
    return (torch.cat(pieces, 1) - whole).abs().max().item()


def greedy(model, ids, steps):
    cache = DynamicCache(config=model.config)
    logits = model(input_ids=ids, cache=cache, use_cache=True).logits[:, -1]
    toks, gaps = [], []
    for _ in range(steps):
        top = logits.topk(2, -1).values[0]
        gaps.append((top[0] - top[1]).item())
        nxt = logits.argmax(-1, keepdim=True)
        toks.append(nxt.item())
        logits = model(input_ids=nxt, cache=cache, use_cache=True).logits[:, -1]
    return toks, gaps


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = dict(text_config=TEXT, vision_config=VISION, image_token_id=IMAGE, video_token_id=VIDEO,
               vision_start_token_id=VSTART, vision_end_token_id=VEND, tie_word_embeddings=False,
               model_type="qwen4_moe", architectures=["Qwen4MoeForConditionalGeneration"])
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2))
    config = Qwen4MoeConfig(**{k: v for k, v in json.loads(json.dumps(cfg)).items() if k not in ("model_type", "architectures")})
    model = Qwen4MoeForConditionalGeneration(config).eval().float()
    randomise(model, 0)
    save_file(checkpoint_tensors(model), str(OUT / "model.safetensors"), metadata={"format": "pt"})

    # The saved files must load back through the official loader with identical weights.
    again, info = Qwen4MoeForConditionalGeneration.from_pretrained(OUT, dtype=torch.float32, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    for (n, a), (_, b) in zip(model.state_dict().items(), again.state_dict().items()):
        assert torch.equal(a, b), n
    model = again.eval()
    arbitrary = drift(model)
    settle_ties()
    settled = drift(model)
    gold = {}

    # 1. Text, all at once.
    g = torch.Generator().manual_seed(1)
    ids = test_ids()
    rec = Recorder(model.model.language_model)
    logits = model(input_ids=ids, use_cache=False).logits
    rec.close()
    gold["text.ids"] = ids[0]
    gold["text.logits"] = logits[0]
    gold.update({f"text.{k}": v[0].reshape(300, -1) if v.shape[0] == 1 else v.reshape(300, -1) for k, v in rec.out.items()})

    # 2. 500 greedy tokens, from a prompt where the best token always wins clearly, so rounding cannot change it.
    for seed in range(2, 60):
        prompt = torch.randint(2, 980, (1, 40), generator=torch.Generator().manual_seed(seed))
        toks, gaps = greedy(model, prompt, 500)
        if min(gaps) > 1e-4 and len(set(toks)) > 100:
            break
    else:
        raise SystemExit("no clear greedy prompt found")
    gold["greedy.prompt"] = prompt[0]
    gold["greedy.ids"] = torch.tensor(toks)
    gold["greedy.gaps"] = torch.tensor(gaps)

    # 3. Two images of different sizes inside text.
    grids = torch.tensor([[1, 6, 10], [1, 4, 8]])
    patches = torch.randn(int(grids.prod(-1).sum()), 3 * 2 * 16 * 16, generator=g)
    n1, n2 = 15, 8
    seq = ids[0, 2:12].tolist() + [VSTART] + [IMAGE] * n1 + [VEND] + ids[0, 20:27].tolist() + [VSTART] + [IMAGE] * n2 \
        + [VEND] + ids[0, 30:50].tolist()
    img_ids = torch.tensor([seq])
    types = (img_ids == IMAGE).int()
    features = model.model.visual(patches, grid_thw=grids)
    pos, _ = model.model.get_rope_index(img_ids, mm_token_type_ids=types, image_grid_thw=grids)
    rec = Recorder(model.model.language_model)
    out = model(input_ids=img_ids, pixel_values=patches, image_grid_thw=grids, mm_token_type_ids=types, use_cache=False)
    rec.close()
    gold["image.ids"], gold["image.patches"], gold["image.grids"] = img_ids[0], patches, grids
    gold["image.features"] = features.pooler_output
    gold["image.positions"] = pos[:, 0].contiguous()
    gold["image.logits"] = out.logits[0]
    gold.update({f"image.{k}": v.reshape(len(seq), -1) for k, v in rec.out.items()})

    gold = {k: v.contiguous().clone() for k, v in gold.items()}
    save_file(gold, str(OUT / "gold.safetensors"))
    selected = TEXT["indexer_budget"]
    print(f"parameters            {sum(p.numel() for p in model.parameters()):,}")
    print(f"recorded tensors      {len(gold)}")
    print(f"logit size            {logits.abs().mean():.3f} mean, {logits.abs().max():.3f} max")
    print(f"official vs itself    {arbitrary:.2e} as released, {settled:.2e} with ties settled (whole vs in pieces)")
    print(f"smallest greedy gap   {min(gaps):.2e}; distinct tokens {len(set(toks))} of {len(toks)}")
    print(f"attention limit       {selected} tokens, so most of the 300-token test is sparse")
    (OUT / "summary.json").write_text(json.dumps(dict(drift_as_released=arbitrary, drift_ties_settled=settled, min_gap=min(gaps), greedy_seed=seed), indent=2))


if __name__ == "__main__":
    main()
