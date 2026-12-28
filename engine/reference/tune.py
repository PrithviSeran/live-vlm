"""Teaches Qwen4 to use the squares of a picture that changed, and measures whether it has learned.

The engine gives the model a whole picture once and after that only the squares that changed. The model as it comes
reads what is in those squares but takes them for another, smaller picture. Here the same model, given whole pictures,
is the teacher, and a small addition to it is trained until the model given squares writes what the teacher wrote.

Everything the model is given comes from the engine, which writes it down with `real export`: the tokens, the
squares, and the position of each piece. Nothing of the engine's loop is rebuilt here. This file reads those pieces
with the official Qwen4 code.

    real export --model MODEL --cases CASES --out samples.json [--values 3]
    tune.py check --model MODEL --samples samples.json --screens CASES --values samples.values.safetensors
    tune.py score --model MODEL --samples samples.json --screens CASES --way whole --last-only --out teacher.json
    real judge  --model MODEL --samples samples.json --answers teacher.json --out teacher.judged.json
    tune.py train --model MODEL --samples samples.json --screens CASES --teacher teacher.judged.json --out adapter.safetensors
    tune.py score --model MODEL --samples samples.json --screens CASES --way squares --thoughts teacher.json --adapter adapter.safetensors --out tuned.json
    tune.py loss  --model MODEL --samples samples.json --screens CASES --way squares --teacher teacher.judged.json --adapter adapter.safetensors --out tuned.loss.json

`check` is the proof that this file reads the pieces as the engine does: the picture values and the scores for the
next token have to agree with the ones the engine wrote down. `score` writes the model's thought and answer, the
right answer standing at every earlier moment as in the engine's own behaviour check; `real judge` says which are
right. `loss` says how far the model is from writing the teacher's own words, for questions with no one right answer.

What is trained is kept in 32-bit and saved on its own, and the model's own weights are never changed permanently:

- rank-r strips (default rank 16: 21.2 million values on Qwen4-35B-A3B) across all 310 dense language-model
  projections: every recurrent mixer (`linear_attn`: `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`),
  every full attention layer (`self_attn`: `q_proj`, `k_proj`, `v_proj`, `o_proj`), and every always-on shared expert
  (`mlp.shared_expert`: `gate_proj`, `up_proj`, `down_proj`). During evaluation, strips are merged into the base
  weights with a bit-exact CPU backup so inference runs at full stock speed with zero extra GPU memory.

`train --kl` blends hard cross-entropy with forward KL distillation against the frozen whole-picture teacher logits
(computed free in the same teacher pass). `train --states` adds LLM-JEPA state alignment from `--state-from` onward
(default 0.0; 0.5 aligns only the upper half of layers so lower layers stay free to re-anchor changed squares).
`train --accum` accumulates gradients across multiple lessons per optimiser step.

`probe` trains a lightweight 3-class trigger head (`quiet` / `act` / `speak`) on frozen last-token hidden states to
measure how cleanly silence and action triggering can be decided before generating a single token.

`gate` stops everything when what has been measured says that going on would be money wasted.

The real model takes minutes to load, so several of these can be done with it loaded once:

    tune.py many --model MODEL --jobs jobs.json

where the file is a list such as `[{"what": "score", "samples": ..., "way": "whole", "out": ...}, {"what": "judge",
...}]`, each with the options it would have on the command line. `judge` there runs the engine's own judge.
"""

import argparse
import contextlib
import copy
import functools
import json
import math
import random
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from make_real import DTYPES, settle_ties
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import DynamicCache, Qwen4MoeForConditionalGeneration, cache_utils, vision_utils


def _downscale_max_width_u8(arr: np.ndarray, max_width: int, unit: int) -> np.ndarray:
    """Bit-exact NumPy match to Rust `Image::downscale_max_width` (separable box filter + zero-pad to `unit`)."""
    h, w, _ = arr.shape
    if max_width == 0 or w <= max_width:
        cap_w, cap_h = w, h
    else:
        cap_w = max_width
        cap_h = max(1, int(math.floor(h * max_width / w + 0.5)))
    pic_w = ((cap_w + unit - 1) // unit) * unit
    pic_h = ((cap_h + unit - 1) // unit) * unit
    if (cap_w, cap_h) == (w, h) and (pic_w, pic_h) == (w, h):
        return arr
    if (cap_w, cap_h) == (w, h):
        out = np.zeros((pic_h, pic_w, 3), dtype=np.uint8)
        out[:h, :w] = arr
        return out

    def build_matrix(src: int, dst: int) -> np.ndarray:
        scale = src / dst
        mat = np.zeros((dst, src), dtype=np.float32)
        for d in range(dst):
            lo, hi = d * scale, (d + 1) * scale
            start = int(math.floor(lo))
            end = min(int(math.ceil(hi)), src)
            ws = [max(0.0, min(hi, s + 1.0) - max(lo, float(s))) for s in range(start, end)]
            inv = np.float32(1.0 / max(sum(ws), 1e-12))
            for k, val in enumerate(ws):
                mat[d, start + k] = np.float32(val) * inv
        return mat

    wx = build_matrix(w, cap_w)  # (cap_w, w)
    wy = build_matrix(h, cap_h)  # (cap_h, h)
    # Horizontal pass (h, cap_w, 3) in float32, then vertical pass (cap_h, cap_w, 3) in float32.
    horiz = np.einsum("dw,hwc->hdc", wx, arr.astype(np.float32), optimize=True)
    vert = np.einsum("dh,hwc->dwc", wy, horiz, optimize=True)
    # Match Rust `f32::round()` (half away from zero) + clamp to 0..255.
    rounded = np.floor(np.clip(vert, 0.0, 255.0) + np.float32(0.5)).astype(np.uint8)
    out = np.zeros((pic_h, pic_w, 3), dtype=np.uint8)
    out[:cap_h, :cap_w] = rounded
    return out

# ---------------------------------------------------------------- the low-rank strips


def write_json(path, obj, **kwargs):
    """Atomic JSON write via sibling temp file + rename so SIGTERM/timeout never truncates saved progress."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, **kwargs))
    tmp.replace(path)


class Strip(nn.Module):
    """A dense linear table with a 32-bit low-rank addition. Starts as zero so untrained strips change nothing.
    Can optionally be folded into `linear.weight` with an exact CPU backup via `--merge`."""

    def __init__(self, linear, rank):
        super().__init__()
        assert isinstance(linear, nn.Linear), f"expected nn.Linear, got {type(linear)}"
        self.linear, self.on, self.merged, self._base = linear, False, False, None
        new = lambda *shape: nn.Parameter(torch.zeros(*shape, device=linear.weight.device), requires_grad=False)
        self.into, self.out = new(rank, linear.in_features), new(linear.out_features, rank)

    def start(self):
        self.unmerge()
        nn.init.normal_(self.into, std=self.into.shape[-1] ** -0.5)
        nn.init.zeros_(self.out)

    def merge(self):
        if not self.on or self.merged:
            return 0.0, 0.0
        with torch.no_grad():
            self._base = self.linear.weight.detach().to(device="cpu", copy=True)
            base_f = self.linear.weight.detach().float()
            dw = self.out.detach().float() @ self.into.detach().float()
            merged = (base_f + dw).to(self.linear.weight.dtype)
            err_sq = ((merged.float() - base_f) - dw).pow(2).sum().item()
            dw_sq = dw.pow(2).sum().item()
            self.linear.weight.data.copy_(merged)
        self.merged = True
        return err_sq, dw_sq

    def unmerge(self):
        if not self.merged:
            return
        with torch.no_grad():
            self.linear.weight.data.copy_(self._base.to(self.linear.weight.device))
        self._base = None
        self.merged = False

    def forward(self, x):
        y = self.linear(x)
        if not self.on or self.merged:
            return y
        return y + nn.functional.linear(nn.functional.linear(x.float(), self.into), self.out).to(y.dtype)

    def named(self):
        return {"into": self.into, "out": self.out}


def keep_states_while_learning():
    """The official code writes each layer's new running state over the old one. Learning needs the old one once more,
    on the way back. So while learning, the cache is handed a copy to write over, and the old state is left as it was."""
    layer = cache_utils.LinearAttentionLayer
    if getattr(layer, "_kept_states", False):
        return
    for name, held in (("update_conv_state", "conv_states"), ("update_recurrent_state", "recurrent_states")):

        def update(self, states, state_idx=0, write=getattr(layer, name), held=held, **more):
            kept = getattr(self, held)
            if torch.is_grad_enabled() and torch.is_tensor(kept[state_idx]):
                kept[state_idx] = kept[state_idx].clone()
            return write(self, states, state_idx, **more)

        setattr(layer, name, update)
    layer._kept_states = True


# ---------------------------------------------------------------- reading what the engine wrote down


class Reader:
    """The model, loaded once, with the strips on its experts and attention layers switched off."""

    def __init__(self, a):
        # Straight onto the GPU: the real checkpoint is 114 GB.
        where = {} if a.device == "cpu" else {"device_map": {"": a.device}}
        self.model = Qwen4MoeForConditionalGeneration.from_pretrained(a.model, dtype=DTYPES[a.dtype], **where).eval()
        self.model.requires_grad_(False)
        settle_ties()
        keep_states_while_learning()
        self.device, self.text, self.max_thought = a.device, self.model.model.language_model, a.max_thought
        # How part of a picture is encoded. As the engine does it: with nothing around it.
        self.placed = False
        # Every dense LLM strip by the name it is saved under.
        self.strips = {}

        def wrap(parent, attr, key):
            strip = Strip(getattr(parent, attr), a.rank)
            setattr(parent, attr, strip)
            self.strips[key] = strip

        for i, layer in enumerate(self.text.layers):
            if hasattr(layer, "linear_attn"):
                for table in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                    wrap(layer.linear_attn, table, f"layers.{i}.linear_attn.{table}")
            if hasattr(layer, "self_attn"):
                for table in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    wrap(layer.self_attn, table, f"layers.{i}.self_attn.{table}")
            for table in ("gate_proj", "up_proj", "down_proj"):
                wrap(layer.mlp.shared_expert, table, f"layers.{i}.shared_expert.{table}")
        # What each layer hands to the next, kept from `keep_from` onward while a reading asks for it.
        self.kept, self.keep_from, self.streams = None, 0, self.model.config.text_config.hc_count
        for i, layer in enumerate(self.text.layers):

            def keep(layer, given, made, i=i):
                if self.kept is not None and i >= self.keep_from:
                    self.kept.append(made[0])

            layer.register_forward_hook(keep)
        # The tiny model knows fewer tokens than the tokenizer has, and folds them into its range as the engine does.
        self.vocab = self.model.config.text_config.vocab_size

    def use(self, samples, screens):
        """Which of the engine's files to read, and where its screens are."""
        samples_path = Path(samples)
        samples = json.loads(samples_path.read_text())
        self.marks, self.cases, self.screens = samples["marks"], samples["cases"], Path(screens)
        self.samples_dir = samples_path.parent
        self.rgb.cache_clear()
        self.patches.cache_clear()
        self.whole.cache_clear()
        self.see_crop.cache_clear()
        self.see_zoom_png.cache_clear()
        if self.max_thought:
            self.marks["max_thought"] = self.max_thought

    def strips_from(self, path):
        """Puts trained strips on, or with no path leaves the model as it came."""
        for s in self.strips.values():
            s.unmerge()
        if path:
            saved = load_file(path)
            expected = self.values()
            assert set(saved) == set(expected), f"{path}: adapter keys do not match this model's strips"
            with torch.no_grad():
                for name, value in expected.items():
                    assert saved[name].shape == value.shape, f"{path}: {name} has shape {tuple(saved[name].shape)}, expected {tuple(value.shape)}"
                    value.copy_(saved[name])
        for s in self.strips.values():
            s.on = bool(path)

    @contextlib.contextmanager
    def merged_strips(self):
        """Folds active strips into base weights and restores exact base weights on exit."""
        try:
            err_sq, dw_sq = 0.0, 0.0
            for s in self.strips.values():
                e, d = s.merge()
                err_sq += e
                dw_sq += d
            if dw_sq > 0:
                rel = (err_sq / dw_sq) ** 0.5
                print(f"merged {sum(s.merged for s in self.strips.values())} strips: relative dtype quantization error {100 * rel:.2f}%", flush=True)
            yield
        finally:
            for s in self.strips.values():
                s.unmerge()

    def values(self):
        """Everything that is trained, by the name it is saved under."""
        return {f"{where}.{name}": value for where, s in self.strips.items() for name, value in s.named().items()}

    def save_strips(self, path):
        save_file({name: value.detach().cpu() for name, value in self.values().items()}, path)

    def fold(self, ids):
        return [t if t < self.vocab else 2 + t % (self.vocab - 100) for t in ids]

    @functools.lru_cache(maxsize=64)
    def rgb(self, name):
        """Loads screen `name` as uint8 RGB, applying the suite's `max_width` box downscale + UNIT padding."""
        arr = np.asarray(Image.open(self.screens / name).convert("RGB"), dtype=np.uint8)
        mw = int(self.marks.get("max_width") or 0)
        unit = int(self.marks.get("unit") or 32)
        return _downscale_max_width_u8(arr, mw, unit)

    def _pack_patches(self, arr_u8):
        v = self.model.config.vision_config
        p, m, frames = v.patch_size, v.spatial_merge_size, v.temporal_patch_size
        a = (arr_u8.astype(np.float32) / 255.0 - 0.5) / 0.5
        rows, cols = a.shape[0] // p, a.shape[1] // p
        a = a.reshape(rows // m, m, p, cols // m, m, p, 3).transpose(0, 3, 1, 4, 6, 2, 5).reshape(-1, 3, 1, p, p)
        return torch.from_numpy(np.ascontiguousarray(a.repeat(frames, axis=2).reshape(a.shape[0], -1))), rows, cols

    @functools.lru_cache(maxsize=16)
    def patches(self, name):
        """A screen cut into patches as the engine cuts it: in blocks of four, each a colour at a time, the picture
        standing in both of the encoder's two frames."""
        return self._pack_patches(self.rgb(name))

    @functools.lru_cache(maxsize=128)
    @torch.no_grad()
    def whole(self, name):
        """The encoder's values for every square of a screen, the encoder given the whole screen."""
        visual = self.model.model.visual
        pixels, rows, cols = self.patches(name)
        return visual(pixels.to(self.device, visual.dtype), grid_thw=torch.tensor([[1, rows, cols]], device=self.device)).pooler_output

    @functools.lru_cache(maxsize=256)
    @torch.no_grad()
    def see_crop(self, name, rect):
        """Encodes a rectangular crop `(x0, y0, x1, y1)` (pixels on the scaled screen) as a standalone ViT image."""
        if rect is None:
            return self.whole(name)
        x0, y0, x1, y1 = rect
        crop_u8 = self.rgb(name)[y0:y1, x0:x1]
        pixels, rows, cols = self._pack_patches(crop_u8)
        visual = self.model.model.visual
        return visual(pixels.to(self.device, visual.dtype), grid_thw=torch.tensor([[1, rows, cols]], device=self.device)).pooler_output

    @functools.lru_cache(maxsize=256)
    @torch.no_grad()
    def see_zoom_png(self, rel_path):
        """Encodes an exported bit-exact zoomed crop PNG (`zoom_crops/...`) as a standalone ViT image."""
        arr_u8 = np.asarray(Image.open(self.samples_dir / rel_path).convert("RGB"), dtype=np.uint8)
        pixels, rows, cols = self._pack_patches(arr_u8)
        visual = self.model.model.visual
        return visual(pixels.to(self.device, visual.dtype), grid_thw=torch.tensor([[1, rows, cols]], device=self.device)).pooler_output

    @torch.no_grad()
    def see(self, name, squares):
        """The encoder's values for these squares of a screen, given those squares and nothing around them, each at
        the place it has on the whole screen. `None` is the whole screen. With `placed`, the encoder is given the
        whole screen and the squares' values are taken out of that."""
        if squares is None:
            return self.whole(name)
        if self.placed:
            return self.whole(name)[torch.tensor(squares, device=self.device)]
        visual = self.model.model.visual
        pixels, rows, cols = self.patches(name)
        grid = torch.tensor([[1, rows, cols]], device=self.device)
        unit = visual.spatial_merge_unit
        keep = (torch.tensor(squares, device=self.device)[:, None] * unit + torch.arange(unit, device=self.device)).flatten()
        index, weight = vision_utils.get_vision_interpolation_indices_and_weights(
            grid, visual.num_grid_per_side, visual.interpolation_mode, visual.interpolation_align_corners, visual.spatial_merge_size
        )
        places = vision_utils.get_vision_position_ids(grid, visual.spatial_merge_size)
        given = {"interp_indices": index[keep], "interp_weights": weight[keep], "position_ids": places[keep], "cu_seqlens": torch.tensor([0, len(keep)], device=self.device)}
        pixels = pixels[keep.cpu()]
        return visual(pixels.to(self.device, visual.dtype), grid_thw=grid, **given).pooler_output

    def lay(self, case, moment, thoughts, more=()):
        """One moment's pieces as the model reads them: ids, three positions for each, and the values. `thoughts` are
        the model's own thoughts at earlier moments, which the engine's file leaves out: each goes where it stood, and
        everything after moves along by its length. `more` is written after it all, as the model's own turn."""
        cols, rows = case["width"] // self.marks["unit"], case["height"] // self.marks["unit"]
        ids, places, values, moved, at, last = [], [], [], 0, 0, 0
        embed = self.model.get_input_embeddings()

        def text(tokens):
            nonlocal at
            if tokens:
                ids.extend(tokens)
                places.extend([p, p, p] for p in range(at, at + len(tokens)))
                values.append(embed(torch.tensor(self.fold(tokens), device=self.device)))
                at += len(tokens)

        for piece in moment["pieces"]:
            if "thought" in piece:
                text(thoughts[piece["thought"]])
                moved += len(thoughts[piece["thought"]])
                continue
            # The engine's own count of where this piece starts has to be where the pieces before it end.
            assert piece["at"] + moved == at, f"{case['name']} moment {moment['step']}: a piece starts at {piece['at'] + moved}, after pieces that end at {at}"
            if "t" in piece:
                text(piece["t"])
            elif "zoom_png" in piece:
                c_sq, r_sq = int(piece["cols"]), int(piece["rows"])
                last = len(ids)
                ids.extend([self.marks["image"]] * (r_sq * c_sq))
                places.extend([at, at + r, at + c] for r in range(r_sq) for c in range(c_sq))
                values.append(self.see_zoom_png(piece["zoom_png"]).to(embed.weight.dtype))
                at += max(r_sq, c_sq)
            elif "rect" in piece:
                x0, y0, x1, y1 = piece["rect"]
                unit = self.marks["unit"]
                c_sq, r_sq = (x1 - x0) // unit, (y1 - y0) // unit
                last = len(ids)
                ids.extend([self.marks["image"]] * (r_sq * c_sq))
                places.extend([at, at + r, at + c] for r in range(r_sq) for c in range(c_sq))
                values.append(self.see_crop(case["screens"][piece["p"]], tuple(piece["rect"])).to(embed.weight.dtype))
                at += max(r_sq, c_sq)
            else:
                # The engine gives part of a picture as a picture is read, row by row.
                some = piece["s"]
                squares = some if some is not None else list(range(rows * cols))
                last = len(ids)
                ids.extend([self.marks["image"]] * len(squares))
                places.extend([at, at + s // cols, at + s % cols] for s in squares)
                values.append(self.see(case["screens"][piece["p"]], some).to(embed.weight.dtype))
                at += max(rows, cols)
        assert moment["next"] + moved == at
        text(list(more))
        return Laid(ids, torch.tensor(places, device=self.device).T.contiguous(), torch.cat(values), at, last)

    def read(self, laid, cache=None, start=0, stop=None, states=False, state_from=0.0):
        """Scores for the next token after each of these places. With `states`, also layer outputs from `state_from` onward."""
        part = slice(start, stop)
        folded = torch.tensor(self.fold(laid.ids[part]), device=self.device)
        self.keep_from = int(len(self.text.layers) * state_from) if states else 0
        self.kept = [] if states else None
        try:
            out = self.text(inputs_embeds=laid.values[None, part], position_ids=laid.places[:, None, part], ple_input_ids=folded[None], cache=cache, use_cache=cache is not None)
            scores, kept = self.model.lm_head(out.last_hidden_state[0]), self.kept
        finally:
            # Whatever happened, nothing is kept for the next reading.
            self.kept, self.keep_from = None, 0
        return (scores, kept) if states else scores

    @torch.no_grad()
    def hidden_last(self, laid):
        """Final normalized hidden state at the last token position, without running `lm_head`."""
        folded = torch.tensor(self.fold(laid.ids), device=self.device)
        out = self.text(inputs_embeds=laid.values[None], position_ids=laid.places[:, None], ple_input_ids=folded[None], use_cache=False)
        return out.last_hidden_state[0, -1].float().cpu()

    @torch.no_grad()
    def write(self, laid, answer=True):
        """The model's thought and its answer after what it was given, always the most likely token, cut where the
        engine's check cuts them. Without `answer`, the thought only."""
        close, end = self.marks["close"], self.marks["end"]
        cache, at = DynamicCache(config=self.model.config), laid.next
        scores = self.read(laid, cache)[-1]
        embed = self.model.get_input_embeddings()

        def give(token):
            nonlocal at
            one = torch.tensor(self.fold([token]), device=self.device)
            place = torch.full((3, 1, 1), at, device=self.device)
            at += 1
            return self.model.lm_head(self.text(inputs_embeds=embed(one)[None], position_ids=place, ple_input_ids=one[None], cache=cache, use_cache=True).last_hidden_state[0, -1])

        thought, wrote = [], []
        while len(thought) < self.marks["max_thought"]:
            token = scores.argmax().item()
            # A turn ended inside the thought closes the thought instead.
            if token in (close, end):
                break
            thought.append(token)
            scores = give(token)
        if not answer:
            return thought, None
        scores = give(close)
        while len(wrote) < self.marks["longest"]:
            token = scores.argmax().item()
            if token == end:
                break
            wrote.append(token)
            scores = give(token)
        return thought, wrote


class Laid:
    def __init__(self, ids, places, values, next, last):
        # `last` is where the newest picture begins.
        self.ids, self.places, self.values, self.next, self.last = ids, places, values, next, last


# ---------------------------------------------------------------- check


def cuts(ids, image):
    """Where the engine starts a new reading: at each picture, and at the text after it."""
    edges = [0] + [i for i in range(1, len(ids)) if (ids[i] == image) != (ids[i - 1] == image)] + [len(ids)]
    return list(zip(edges, edges[1:]))


@torch.no_grad()
def in_pieces(r, laid):
    """The scores after the last place, the moment read in the engine's pieces, as a stream arrives."""
    cache = DynamicCache(config=r.model.config)
    for start, stop in cuts(laid.ids, r.marks["image"]):
        scores = r.read(laid, cache, start, stop)
    return scores[-1]


def check(r, a):
    """Against the engine's own values for the same pieces. In 32-bit they should agree to rounding. In 16-bit both
    round, and on the real model rounding alone changes the most likely next token at many moments: the official code
    read in the engine's pieces agreed with itself read at once at 28 of 40 (2026-12-20). So the engine is held to
    the official code's agreement with itself. With `least`, it stops if the engine's share of moments with the same
    next token is more than `least` below that of the official code read in pieces. Rounding shows as the two shares
    being alike. On the real model the first token is nearly always one of two, so this catches only a mistake that
    moves the model off both. With `pictures`, it also stops if any picture's values from this file's encoder are
    further than that from the engine's, as a share of their size: 0.04 to 0.06 on the real model (2026-12-20), and
    about 1 for a wrong square or a wrong screen. That is the check that does not depend on a close race."""
    r.use(a.samples, a.screens)
    r.strips_from(None)
    key = load_file(a.values)
    worst_picture, worst_scores, same, itself, moments = 0.0, 0.0, 0, 0, 0
    for case in r.cases:
        ways = ("regions",) if "regions" in case else ("whole", "squares")
        for way in ways:
            for moment in case[way]:
                name = f"{case['name']}.{way}.{moment['step']}"
                if f"{name}.scores" not in key:
                    continue
                pictures = [p for p in moment["pieces"] if "p" in p or "zoom_png" in p]
                for n, piece in enumerate(pictures):
                    want = key[f"{name}.picture.{n}"]
                    if "zoom_png" in piece:
                        got = r.see_zoom_png(piece["zoom_png"]).float().cpu()
                    elif "rect" in piece:
                        got = r.see_crop(case["screens"][piece["p"]], tuple(piece["rect"])).float().cpu()
                    else:
                        got = r.see(case["screens"][piece["p"]], piece["s"]).float().cpu()
                    worst_picture = max(worst_picture, ((got - want).norm() / want.norm()).item())
                laid = r.lay(case, moment, [[]] * moment["step"])
                with torch.no_grad():
                    got = r.read(laid)[-1].float().cpu()
                pieces = in_pieces(r, laid).float().cpu()
                want = key[f"{name}.scores"]
                off = ((got - want).abs().max() / want.std()).item()
                agree, kept = (got.argmax() == want.argmax()).item(), (got.argmax() == pieces.argmax()).item()
                worst_scores, same, itself, moments = max(worst_scores, off), same + agree, itself + kept, moments + 1
                print(f"{name}: {len(laid.ids)} tokens, {len(pictures)} pictures, scores off by {off:.2e} of their spread, most likely token {'the same' if agree else 'ANOTHER'}; this file in pieces: {'the same' if kept else 'ANOTHER'}", flush=True)
    assert moments, "the engine wrote no values for any moment of these samples"
    print(f"\n{moments} moments. Picture values off by at most {worst_picture:.2e} of their size, scores by at most {worst_scores:.2e} of their spread.")
    print(f"The most likely next token is the same as this file's at once: the engine at {same} of {moments}, this file in pieces at {itself} of {moments}.", flush=True)
    if a.pictures is not None and worst_picture > a.pictures:
        raise SystemExit(f"STOP: a picture's values from this file's encoder are {worst_picture:.2f} of their size from the engine's, and at most {a.pictures} was allowed")
    if a.least is not None and itself - same > a.least * moments:
        raise SystemExit(f"STOP: the engine agrees with this file on the next token at {same} of {moments} moments, and this file with itself in pieces at {itself}: more than {a.least:.0%} of the moments apart")


# ---------------------------------------------------------------- score


def chosen(r, a):
    """The cases a job is about: those whose name has `only` in it, and of those the first `limit`."""
    return [c for c in r.cases if not a.only or a.only in c["name"]][: a.limit]


def score(r, a):
    """The model's thought and answer for every case, written to a file after each case. Cases the file already has
    are not answered again, so nothing is paid for twice."""
    r.use(a.samples, a.screens)
    r.strips_from(a.adapter)
    r.placed = a.placed
    try:
        earlier = by_moment(a.thoughts) if a.thoughts else None
        name, out, done = a.name or a.way, [], set()
        if Path(a.out).exists():
            had = json.loads(Path(a.out).read_text())
            if had.get("name") == name:
                out = had["answers"]
                done = {x["case"] for x in out}
        start, cases = time.time(), chosen(r, a)
        if any(c["name"] not in done for c in cases):
            with (r.merged_strips() if a.merge else contextlib.nullcontext()):
                for n, case in enumerate(cases, 1):
                    if case["name"] not in done:
                        out.extend(answer_case(r, case, a.way, earlier, a.last_only))
                        write_json(a.out, {"name": name, "answers": out})
                    if n % a.every == 0 or n == len(cases):
                        print(f"{name}: {n} of {len(cases)} cases, {time.time() - start:.0f} s", flush=True)
        else:
            print(f"{name}: {len(cases)} of {len(cases)} cases already done", flush=True)
    finally:
        r.placed = False


def by_moment(path):
    return {(x["case"], x["step"]): x for x in json.loads(Path(path).read_text())["answers"]}


def standing(moment):
    """The earlier moments whose thoughts still stand in what the model is given at this one."""
    return {p["thought"] for p in moment["pieces"] if "thought" in p}


def answer_case(r, case, way, earlier, last_only):
    """One case. As it is, every moment is thought about and answered. With `last_only` only the last moment is
    answered: an earlier one is thought about if its thought still stands at the last, and not otherwise, and the
    right answer stands there whatever the model would have written. With `earlier`, those thoughts are taken from
    there instead, so that the same thoughts stand whoever answers."""
    thoughts, out, moments = {}, [], case[way]
    needed = standing(moments[-1])
    for moment in moments:
        final, step = moment is moments[-1], moment["step"]
        if not final and (earlier or last_only):
            if step not in needed:
                continue
            if earlier:
                thoughts[step] = earlier[(case["name"], step)]["thought"]
                continue
        start = time.time()
        laid = r.lay(case, moment, thoughts)
        thought, answer = r.write(laid, answer=final or not last_only)
        thoughts[step] = thought
        out.append({"case": case["name"], "step": step, "thought": thought, "answer": answer, "given": len(laid.ids), "seconds": round(time.time() - start, 2)})
    return out


def right(a):
    """The right answer at every moment as if a model had written it, with no thought. For trying the rest out. Where
    any words would be right, the answer is as long as an answer may be, made of the words the model was first given:
    then a trial of memory and speed has the largest lessons there will be."""
    samples = json.loads(Path(a.samples).read_text())
    end, longest = samples["marks"]["end"], samples["marks"]["longest"]
    words = lambda m: next(p["t"] for p in m["pieces"] if "t" in p)[40 : 40 + longest]
    said = lambda m: [t for t in m["right"] if t != end] or words(m)
    answers = [{"case": c["name"], "step": m["step"], "thought": [], "answer": said(m)} for c in samples["cases"][: a.limit] for m in c["squares"]]
    write_json(a.out, {"name": "the right answers", "answers": answers})


def judge(a):
    """The engine's own judge, on answers written here."""
    command = [a.real, "judge", "--model", a.model, "--samples", a.samples, "--answers", a.answers] + (["--out", a.out] if a.out else [])
    print(subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout, flush=True)


# ---------------------------------------------------------------- gate


def rate(path, only):
    """Of the judged answers for cases with `only` in their name: how many are right, and how many there are."""
    judged = [x for x in json.loads(Path(path).read_text())["answers"] if x.get("right") is not None and only in x["case"]]
    return sum(x["right"] for x in judged), len(judged)


def gate(a):
    """Stops everything when what has been measured says that going on would be money wasted.

    `landed`: of the answers for cases with `only` in their name, at least `least` have to be right.
    `gap`: on those cases, the answers in `answers` have to be right more often than those in `against`, by at
    least `least` points in a hundred. Otherwise there is nothing here for the model to learn.
    `signal`: both are files of `loss --states`. `against` is the model given whole pictures, measured against
    itself: what rounding alone puts between the states. The model given squares, in `answers`, has to be at least
    `least` times as far from them, or training on states would be training on rounding."""
    if a.rule == "signal":
        apart = lambda path: (lambda rows: sum(sum(x["apart"]) / len(x["apart"]) for x in rows) / len(rows))(json.loads(Path(path).read_text())["losses"])
        squares, rounding = apart(a.answers), apart(a.against)
        print(f"gate: given squares the states are {squares:.2e} apart from whole pictures', and rounding alone makes {rounding:.2e}, where {a.least:.0f} times that is needed", flush=True)
        if squares < a.least * rounding:
            raise SystemExit(f"STOP: the states given squares are no further from whole pictures' than {a.least:.0f} times what rounding makes")
        return
    good, asked = rate(a.answers, a.only or "")
    if a.rule == "landed":
        print(f"gate: {good} of {asked} right in {a.answers}, where {a.least:.0f} are needed", flush=True)
        if good < a.least:
            raise SystemExit(f"STOP: only {good} of {asked} were right")
    else:
        other, asked_other = rate(a.against, a.only or "")
        gap = 100 * (good / asked - other / asked_other)
        print(f"gate: {good} of {asked} right in {a.answers} against {other} of {asked_other} in {a.against}: {gap:.0f} points apart, where {a.least:.0f} are needed", flush=True)
        if gap < a.least:
            raise SystemExit(f"STOP: the two are only {gap:.0f} points apart")


# ---------------------------------------------------------------- train


def taught_at_last(r, case, way, teacher):
    """What the teacher wrote at the last moment of a case, as the pupil is to write it: its thought, its answer and
    the end of its turn. With it, the moment and the teacher's thoughts that stand at it. The pupil is given the same
    thoughts at the earlier moments, so that only what it is shown differs."""
    moment = case[way][-1]
    taught = teacher.get((case["name"], moment["step"]))
    if taught is None or taught["answer"] is None:
        return None
    thoughts = {step: teacher[(case["name"], step)]["thought"] for step in standing(moment)}
    # An answer that was cut for length did not end there, so no end of turn is taught after it.
    ended = [] if len(taught["answer"]) >= r.marks["longest"] else [r.marks["end"]]
    return moment, thoughts, taught["thought"] + [r.marks["close"]] + taught["answer"] + ended, taught


def lessons(r, teacher):
    """One lesson for every case at whose last moment the teacher, given whole pictures, was right. The pupil is given
    that moment as the engine gives it, squares only, and is to write what the teacher wrote."""
    out = []
    for case in r.cases:
        found = taught_at_last(r, case, "squares", teacher)
        if found and found[3].get("right"):
            out.append((case, *found[:3]))
    return out


def learned_from(moment, target, total_squares=0):
    """How many tokens a lesson is learned from: the newest picture and all that follows it."""
    pieces = moment["pieces"]
    newest = max(i for i, p in enumerate(pieces) if "p" in p)
    assert not any("thought" in p for p in pieces[newest:]), "a thought stands after the newest picture"
    return sum(len(p["t"]) if "t" in p else (len(p["s"]) if p["s"] is not None else total_squares) for p in pieces[newest:]) + len(target)


def follows(moment, target):
    """How many tokens follow the newest picture: the words after it and what is to be written."""
    pieces = moment["pieces"]
    newest = max(i for i, p in enumerate(pieces) if "p" in p)
    return sum(len(p["t"]) for p in pieces[newest + 1 :]) + len(target)


@torch.no_grad()
def states_whole(r, case, thoughts, target, laid, count, state_from=0.0, need_states=True):
    """What the model as it came makes of the last `count` places, given whole pictures and the same words:
    target-aligned teacher logits, and (when `need_states`) each kept layer's output from `state_from` onward.
    `laid` is the same moment as the pupil is given it, and the two have to hold the same tokens at the same
    positions there."""
    assert not any(s.merged for s in r.strips.values()), "states_whole cannot run while strips are merged"
    assert count > len(target), f"{case['name']}: expected prefix tokens before target ({count} <= {len(target)})"
    whole = r.lay(case, case["whole"][-1], thoughts, more=target)
    same = whole.ids[-count:] == laid.ids[-count:] and torch.equal(whole.places[:, -count:], laid.places[:, -count:])
    assert same, f"{case['name']}: what follows the newest picture is not the same given whole pictures and given squares"
    was = [s.on for s in r.strips.values()]
    for s in r.strips.values():
        s.on = False
    try:
        cache, before = DynamicCache(config=r.model.config), len(whole.ids) - count
        r.read(whole, cache, 0, before)
        res = r.read(whole, cache, before, states=need_states, state_from=state_from)
        t_scores, t_states = res if need_states else (res, None)
        return t_scores[-len(target) - 1 : -1].detach(), t_states
    finally:
        # The strips go back on whatever happened, a reading that did not fit in memory included.
        for s, on in zip(r.strips.values(), was):
            s.on = on


def loss_of(r, case, moment, thoughts, target, learn=True, states=False, kl=0.0, state_from=0.0):
    """How far the pupil is from writing the target. Everything before the newest picture is read without keeping
    what learning needs: only the picture and what follows it are learned from. With `kl > 0`, blends hard
    cross-entropy with forward KL to the frozen whole-picture teacher logits. With `states`, also returns per-layer
    cosine distance from `state_from` onward against the frozen whole-picture states."""
    laid = r.lay(case, moment, thoughts, more=target)
    count = follows(moment, target)
    t_logits, like = states_whole(r, case, thoughts, target, laid, count, state_from=state_from, need_states=states) if (states or kl > 0) else (None, None)
    cache = DynamicCache(config=r.model.config)
    with torch.no_grad():
        r.read(laid, cache, 0, laid.last)
    with torch.set_grad_enabled(learn):
        res = r.read(laid, cache, laid.last, states=states, state_from=state_from)
        scores, own = res if states else (res, None)
        s_logits = scores[-len(target) - 1 : -1].float()
        want = torch.tensor(r.fold(target), device=r.device)
        # The score at each place is for the token after it.
        ce = nn.functional.cross_entropy(s_logits, want)
        if kl > 0:
            s_logp = nn.functional.log_softmax(s_logits, dim=-1)
            t_logp = nn.functional.log_softmax(t_logits.float(), dim=-1)
            kl_loss = nn.functional.kl_div(s_logp, t_logp, reduction="batchmean", log_target=True)
            words = (1.0 - kl) * ce + kl * kl_loss
        else:
            words = ce
        if not states:
            return words
        streams = lambda x: x[-count:].float().unflatten(-1, (r.streams, -1))
        apart = torch.stack([(1 - nn.functional.cosine_similarity(streams(x), streams(y), dim=-1)).mean() for x, y in zip(own, like, strict=True)])
        return words, apart


def loss(r, a):
    """For every case, how far the model is from writing what the teacher wrote at its last moment, given whole
    pictures or squares. This is the measure for questions that have no one right answer."""
    if Path(a.out).exists():
        print(f"{a.out} is there already: not measured again", flush=True)
        return
    r.use(a.samples, a.screens)
    r.strips_from(a.adapter)
    r.placed = a.placed
    try:
        teacher, out, start, cases = by_moment(a.teacher), [], time.time(), chosen(r, a)
        for n, case in enumerate(cases, 1):
            found = taught_at_last(r, case, a.way, teacher)
            if found:
                moment, thoughts, target, _ = found
                words = loss_of(r, case, moment, thoughts, target, learn=False, states=a.states, kl=0.0, state_from=0.0)
                row = {"case": case["name"], "step": moment["step"], "tokens": len(target)}
                if a.states:
                    # Layer by layer, how far the states are from the model's own given whole pictures.
                    words, apart = words
                    row["apart"] = apart.tolist()
                out.append({**row, "loss": words.item()})
            if n % a.every == 0 or n == len(cases):
                print(f"{a.name or a.way}: the teacher's words in {n} of {len(cases)} cases, {time.time() - start:.0f} s", flush=True)
        write_json(a.out, {"name": a.name or a.way, "losses": out})
        print(f"{a.name or a.way}: {sum(x['loss'] for x in out) / max(1, len(out)):.3f} a token on average over {len(out)} cases", flush=True)
        if a.states and out:
            print(f"{a.name or a.way}: states {sum(sum(x['apart']) / len(x['apart']) for x in out) / len(out):.4f} apart from whole pictures' on average", flush=True)
    finally:
        r.placed = False


def train(r, a):
    if Path(a.out).exists():
        # A run that was stopped and started again does not pay for training twice.
        print(f"{a.out} is there already: not trained again", flush=True)
        return
    assert a.accum >= 1, f"--accum must be >= 1, got {a.accum}"
    assert a.warm >= 1, f"--warm must be >= 1, got {a.warm}"
    assert 0.0 <= a.kl <= 1.0, f"--kl must be in [0, 1], got {a.kl}"
    assert 0.0 <= a.state_from < 1.0, f"--state-from must be in [0, 1), got {a.state_from}"
    r.use(a.samples, a.screens)
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    # Every training starts from the same strips and takes the lessons in the same order, so that two trainings
    # differ only in what they were told to learn from.
    torch.manual_seed(a.seed)
    todo = lessons(r, by_moment(a.teacher))
    unit = r.marks["unit"]
    lesson_len = lambda x: learned_from(x[1], x[3], (x[0]["width"] // unit) * (x[0]["height"] // unit))
    # More than this does not fit in the GPU's memory beside the model.
    fit = [x for x in todo if lesson_len(x) <= a.most_tokens]
    print(f"{len(todo)} lessons the teacher got right; {len(todo) - len(fit)} left out as longer than {a.most_tokens} tokens", flush=True)
    todo = fit
    rng = random.Random(a.seed)
    rng.shuffle(todo)
    if a.largest_first:
        todo.sort(key=lambda x: -lesson_len(x))
    base = todo[: a.limit]
    if a.least is not None and len(base) < a.least:
        raise SystemExit(f"STOP: {len(base)} distinct lessons, and {a.least:.0f} were needed")
    todo = list(base)
    for _ in range(a.passes - 1):
        extra = list(base)
        if not a.largest_first:
            rng.shuffle(extra)
        todo.extend(extra)
    held_thoughts = by_moment(a.held_teacher) if a.held else None
    stops = [int(n) for n in a.at.split(",")] if a.at else []
    values = list(r.values().values())
    for s in r.strips.values():
        s.start()
        s.on = True
    for v in values:
        v.requires_grad_(True)
    mode = f"kl {a.kl}, states {'from ' + str(a.state_from) if a.states else 'off'}, accum {a.accum}"
    print(f"{len(todo)} lessons ({len(base)} x {a.passes}), {sum(v.numel() for v in values) / 1e6:.1f} million values to train, rate {a.rate}, {mode}", flush=True)
    optimiser = torch.optim.AdamW(values, lr=a.rate, weight_decay=0.0)
    start, recent, log, lost, micro = time.time(), [], [], 0, 0
    # With `states`: how many times harder the teacher's words pulled on the strips than the states did, lesson by
    # lesson while that is measured, and the weight the states are given to make the two pull equally.
    ratios, weight = [], 0.0
    numbered = lambda n: Path(a.out).with_suffix(f".at-{n}.safetensors")
    try:
        for n, (case, moment, thoughts, target) in enumerate(todo, 1):
            began = time.time()
            cost, apart, pulls = None, None, None
            cost_val, apart_val, sizes = None, None, None
            total_sq = (case["width"] // unit) * (case["height"] // unit)
            try:
                if not a.states:
                    cost = loss_of(r, case, moment, thoughts, target, kl=a.kl)
                    if not torch.isfinite(cost):
                        write_json(Path(a.out).with_suffix(".log.json"), log)
                        raise SystemExit(f"STOP: the loss at lesson {n} ({case['name']}) is not a number")
                    cost_val = cost.item()
                    cost.backward()
                else:
                    cost, apart = loss_of(r, case, moment, thoughts, target, states=True, kl=a.kl, state_from=a.state_from)
                    apart = apart.mean()
                    if not torch.isfinite(cost) or not torch.isfinite(apart):
                        write_json(Path(a.out).with_suffix(".log.json"), log)
                        raise SystemExit(f"STOP: the loss at lesson {n} ({case['name']}) is not a number")
                    cost_val, apart_val = cost.item(), apart.item()
                    if n <= a.warm or n % 50 == 0:
                        # Measured apart, each by its own gradient, and added with the weight. Over the first lessons
                        # this sets the weight. Every fiftieth lesson after that it only shows, in the log, whether the
                        # two still pull alike.
                        pulls = [torch.autograd.grad(x, values, retain_graph=x is cost) for x in (cost, apart)]
                        sizes = [torch.sqrt(sum((g.double() ** 2).sum() for g in pull)).item() for pull in pulls]
                        if sizes[1] > 0 and n <= a.warm:
                            ratios.append(sizes[0] / sizes[1])
                            weight = float(np.median(ratios))
                        for v, by_words, by_states in zip(values, *pulls):
                            if v.grad is None:
                                v.grad = by_words + weight * by_states
                            else:
                                v.grad.add_(by_words).add_(by_states, alpha=weight)
                        pulls = None
                    else:
                        (cost + weight * apart).backward()
                cost, apart = None, None
            except torch.OutOfMemoryError:
                # Clear live graph refs and partial micro-batch before freeing CUDA memory.
                cost, apart, pulls = None, None, None
                cost_val, apart_val, sizes = None, None, None
                optimiser.zero_grad(set_to_none=True)
                micro = 0
                if a.device == "cuda":
                    torch.cuda.empty_cache()
                lost += 1
                print(f"lesson {n} ({case['name']}, {learned_from(moment, target, total_sq)} tokens) did not fit in memory and was left out: {lost} so far", flush=True)
                if lost > a.most_lost:
                    raise SystemExit(f"STOP: {lost} lessons did not fit in memory, and {a.most_lost} is the most allowed")
            if a.states and n == min(a.warm, len(todo)):
                if not ratios:
                    raise SystemExit(f"STOP: in {n} lessons the states pulled on nothing, so this would be training on the words alone")
                print(f"the states are weighed {weight:.3g}: over {len(ratios)} lessons the teacher's words pulled that many times harder", flush=True)
            if cost_val is not None:
                micro += 1
                recent.append(cost_val)
                log.append({"lesson": n, "case": case["name"], "loss": cost_val, "learned_from": learned_from(moment, target, total_sq), "seconds": time.time() - began})
                if apart_val is not None:
                    log[-1].update(apart=apart_val, weight=weight)
                if sizes:
                    log[-1]["pulls"] = sizes
                    if n > a.warm:
                        print(f"lesson {n}: the words pull {sizes[0]:.2e} and the states, weighed, {weight * sizes[1]:.2e}", flush=True)
            if micro > 0 and (micro >= a.accum or n == len(todo) or n in stops):
                if micro > 1:
                    for v in values:
                        if v.grad is not None:
                            v.grad.div_(micro)
                # The rate climbs over the first lessons and decays linearly to the last.
                lr = a.rate * min(1.0, n / a.warm) * (1 - (n - 1) / len(todo))
                for group in optimiser.param_groups:
                    group["lr"] = lr
                torch.nn.utils.clip_grad_norm_(values, 1.0)
                optimiser.step()
                optimiser.zero_grad(set_to_none=True)
                micro = 0
            if recent and (n % a.every == 0 or n == len(todo)):
                memory = f", {torch.cuda.max_memory_allocated() / 2**30:.0f} GB at most" if a.device == "cuda" else ""
                apart_now = f", states {sum(x['apart'] for x in log[-len(recent):]) / len(recent):.4f} apart" if a.states else ""
                print(f"lesson {n}: loss {sum(recent) / len(recent):.3f} over the last {len(recent)}{apart_now}, {(time.time() - start) / n:.1f} s a lesson{memory}", flush=True)
                recent = []
            # While training goes on the strips are kept under another name, so that a run that was stopped is never
            # taken for a finished one.
            if n % 50 == 0 or n in stops:
                r.save_strips(Path(a.out).with_suffix(".part.safetensors"))
                write_json(Path(a.out).with_suffix(".log.json"), log)
            if n in stops:
                r.save_strips(numbered(n))
            if a.falls_by == n and len(log) >= 2:
                some = min(40, len(log) // 2)
                first, last = [x["loss"] for x in log[:some]], [x["loss"] for x in log[-some:]]
                print(f"loss over the first {some} lessons {sum(first) / some:.3f}, over the last {some} {sum(last) / some:.3f}", flush=True)
                # The lessons are of several kinds and the two sets are not the same ones, so only a rise that no mix of
                # kinds explains stops it: half again above where it began.
                if sum(last) / len(last) > 1.5 * sum(first) / len(first):
                    raise SystemExit(f"STOP: after {n} lessons the loss has risen by half")
            if n in stops and a.held:
                # Held-out cases are answered with the strips as they are now, then training resumes.
                for v in values:
                    v.requires_grad_(False)
                try:
                    r.use(a.held, a.held_screens)
                    cases = [c for c in r.cases if not a.held_only or a.held_only in c["name"]][: a.held_cases]
                    with (r.merged_strips() if a.merge else contextlib.nullcontext()):
                        answers = [x for case in cases for x in answer_case(r, case, "squares", held_thoughts, True)]
                    write_json(Path(a.out).with_suffix(f".held-{n}.json"), {"name": f"squares, after {n} lessons", "answers": answers})
                    print(f"after {n} lessons: {len(answers)} held-out cases answered", flush=True)
                finally:
                    r.use(a.samples, a.screens)
                    for v in values:
                        v.requires_grad_(True)
    finally:
        optimiser.zero_grad(set_to_none=True)
        for v in values:
            v.requires_grad_(False)
            v.grad = None
    r.save_strips(a.out)
    write_json(Path(a.out).with_suffix(".log.json"), log)
    # The first lesson also pays for starting up, so it is not counted.
    seconds = sorted(x["seconds"] for x in log[1:]) or [0.0]
    print(f"saved {a.out}: {len(log)} lessons in {time.time() - start:.0f} s, {lost} left out for memory; the slowest took {seconds[-1]:.1f} s", flush=True)
    if a.most_seconds is not None and seconds[-1] > a.most_seconds:
        raise SystemExit(f"STOP: a lesson took {seconds[-1]:.1f} s, and {a.most_seconds:.0f} s is the most that fits the budget")


def sft_target(r, moment, preserve_think=False):
    """Ground-truth supervised assistant target tokens for a `regions` moment.

    When `preserve_think=True` and the prompt ends at an open `<think>`, `</think>` is placed in the
    input prefix (with zero CE loss on `</think>`) so SFT never trains the model to suppress thinking.
    Returns `(prefix_tokens, loss_target_tokens)`.
    """
    right = list(moment["right"])
    if moment.get("already_closed"):
        return [], right
    if preserve_think:
        return [r.marks["close"]], right
    return [], [r.marks["close"]] + right


def sft_piece_tokens(piece, unit, total_squares):
    if "t" in piece:
        return len(piece["t"])
    if "zoom_png" in piece:
        return int(piece["cols"]) * int(piece["rows"])
    if "rect" in piece:
        x0, y0, x1, y1 = piece["rect"]
        return ((x1 - x0) // unit) * ((y1 - y0) // unit)
    return len(piece["s"]) if piece["s"] is not None else total_squares


def sft_learned_from(moment, total_more, unit, total_squares):
    pieces = moment["pieces"]
    newest = max(i for i, p in enumerate(pieces) if "p" in p or "zoom_png" in p)
    return sum(sft_piece_tokens(p, unit, total_squares) for p in pieces[newest:]) + total_more


def sft_loss_of(r, case, moment, prefix_toks, target, learn=True, think_kl=0.0):
    """Direct SFT cross-entropy loss on `target` tokens only; prefix before newest image is no_grad cached.

    When `prefix_toks` contains `</think>` (from `--preserve-think`) and `think_kl > 0`, adds forward KL
    regularization at the open `<think>` position against frozen base weights (`s.on = False`) so Qwen4's
    native thinking distribution is mathematically preserved.
    Returns `(total_loss, diag_dict)`.
    """
    more = prefix_toks + target
    laid = r.lay(case, moment, [[]] * moment["step"], more=more)
    do_think_kl = bool(prefix_toks) and think_kl > 0.0

    base_think_logits = None
    if do_think_kl:
        think_idx = len(laid.ids) - len(more)
        was = [s.on for s in r.strips.values()]
        for s in r.strips.values():
            s.on = False
        try:
            with torch.no_grad():
                base_cache = DynamicCache(config=r.model.config)
                base_scores = r.read(laid, base_cache, 0, think_idx)
                base_think_logits = base_scores[-1].float().detach()
                del base_cache, base_scores
        finally:
            for s, on in zip(r.strips.values(), was):
                s.on = on

    cache = DynamicCache(config=r.model.config)
    with torch.no_grad():
        if laid.last > 0:
            r.read(laid, cache, 0, laid.last)
    with torch.set_grad_enabled(learn):
        scores = r.read(laid, cache, laid.last)
        s_logits = scores[-len(target) - 1 : -1].float()
        want = torch.tensor(r.fold(target), device=r.device)
        ce = nn.functional.cross_entropy(s_logits, want)
        diag = {
            "ce": ce.item(),
            "end_p": torch.softmax(s_logits[0].detach(), dim=-1)[r.fold([r.marks["end"]])[0]].item(),
            "think_kl": None,
            "base_close_p": None,
            "stud_close_p": None,
        }
        total = ce
        if do_think_kl and base_think_logits is not None:
            stud_think_logits = scores[-len(more) - 1].float()
            kl_val = nn.functional.kl_div(
                nn.functional.log_softmax(stud_think_logits, dim=-1),
                nn.functional.log_softmax(base_think_logits, dim=-1),
                reduction="sum",
                log_target=True,
            )
            close_id = r.fold([r.marks["close"]])[0]
            diag["think_kl"] = kl_val.item()
            diag["base_close_p"] = torch.softmax(base_think_logits, dim=-1)[close_id].item()
            diag["stud_close_p"] = torch.softmax(stud_think_logits.detach(), dim=-1)[close_id].item()
            total = ce + think_kl * kl_val
        return total, diag


def sft(r, a):
    """Direct ground-truth multi-turn SFT across exported `regions` moments."""
    if Path(a.out).exists():
        print(f"{a.out} is there already: not trained again", flush=True)
        return
    assert a.accum >= 1, f"--accum must be >= 1, got {a.accum}"
    assert a.warm >= 1, f"--warm must be >= 1, got {a.warm}"
    r.use(a.samples, a.screens)
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(a.seed)
    unit = r.marks["unit"]
    all_lessons = []
    skipped_quiet = 0
    skipped_setup = 0
    only_last_axes = {x.strip() for x in (a.only_last_axes or "").split(",") if x.strip()}
    for case in r.cases:
        way = "regions" if "regions" in case else "squares"
        moments = case[way]
        last_idx = len(moments) - 1
        axis = case.get("axis") or ""
        for idx, moment in enumerate(moments):
            kind = moment.get("kind")
            if a.no_quiet and kind in ("keep quiet", "no action"):
                skipped_quiet += 1
                continue
            # Never supervise intentional near-miss `refuse_action` setup steps (their `right` target is the deliberate miss).
            if moment.get("refuse_action") is not None:
                skipped_setup += 1
                continue
            if axis in only_last_axes and idx != last_idx:
                skipped_setup += 1
                continue
            prefix_toks, target = sft_target(r, moment, preserve_think=a.preserve_think)
            if not target:
                continue
            all_lessons.append((case, moment, prefix_toks, target))
    lesson_len = lambda x: sft_learned_from(x[1], len(x[2]) + len(x[3]), unit, (x[0]["width"] // unit) * (x[0]["height"] // unit))
    fit = [x for x in all_lessons if lesson_len(x) <= a.most_tokens]
    print(
        f"sft: {len(all_lessons)} kept moments (skipped_quiet={skipped_quiet}, skipped_setup={skipped_setup}, skipped_len={len(all_lessons) - len(fit)} > {a.most_tokens})",
        flush=True,
    )
    rng = random.Random(a.seed)
    rng.shuffle(fit)
    if a.largest_first:
        fit.sort(key=lambda x: -lesson_len(x))
    base = fit[: a.limit]
    if a.least is not None and len(base) < a.least:
        raise SystemExit(f"STOP: {len(base)} distinct moments, and {a.least:.0f} were needed")
    todo = []
    for p_idx in range(a.passes):
        extra = list(base)
        if p_idx > 0 and not a.largest_first:
            rng.shuffle(extra)
        todo.extend(extra)
    stops = [int(n) for n in a.at.split(",")] if a.at else []
    # Auto-save at end of every intermediate epoch when passes > 1.
    epoch_stops = {len(base) * p_idx for p_idx in range(1, a.passes)}
    values = list(r.values().values())
    for s in r.strips.values():
        s.start()
        s.on = True
    for v in values:
        v.requires_grad_(True)
    quiet_count = sum(1 for _, m, _, _ in base if m.get("kind") == "keep quiet")
    think_count = sum(1 for _, _, pt, _ in base if pt)
    print(
        f"sft: {len(todo)} steps ({len(base)} x {a.passes}, quiet={quiet_count}/{len(base)}, think_anchored={think_count}/{len(base)}), "
        f"{sum(v.numel() for v in values) / 1e6:.1f}M params, lr={a.rate}, accum={a.accum}, quiet_weight={a.quiet_weight}, "
        f"preserve_think={a.preserve_think}, think_kl={a.think_kl}, no_quiet={a.no_quiet}",
        flush=True,
    )
    optimiser = torch.optim.AdamW(values, lr=a.rate, weight_decay=0.0)
    start, recent, recent_q, recent_a, recent_kl, recent_bc, recent_sc, recent_ep, log, lost, micro = (
        time.time(), [], [], [], [], [], [], [], [], 0, 0
    )
    numbered = lambda n: Path(a.out).with_suffix(f".at-{n}.safetensors")
    try:
        for n, (case, moment, prefix_toks, target) in enumerate(todo, 1):
            began = time.time()
            cost_val = None
            diag = None
            is_quiet = moment.get("kind") == "keep quiet"
            scale_w = a.quiet_weight if is_quiet else 1.0
            try:
                cost, diag = sft_loss_of(r, case, moment, prefix_toks, target, learn=True, think_kl=a.think_kl)
                if not torch.isfinite(cost):
                    write_json(Path(a.out).with_suffix(".log.json"), log)
                    raise SystemExit(f"STOP: non-finite loss at step {n} ({case['name']}[{moment['step']}])")
                cost_val = cost.item()
                (cost * scale_w).backward()
                cost = None
            except torch.OutOfMemoryError:
                cost = None
                optimiser.zero_grad(set_to_none=True)
                micro = 0
                if a.device == "cuda":
                    torch.cuda.empty_cache()
                lost += 1
                print(f"sft step {n} ({case['name']}[{moment['step']}]) OOM: {lost} skipped", flush=True)
                if lost > a.most_lost:
                    raise SystemExit(f"STOP: {lost} OOM steps exceeded --most-lost {a.most_lost}")
            if cost_val is not None:
                micro += 1
                recent.append(diag["ce"])
                (recent_q if is_quiet else recent_a).append(diag["ce"])
                recent_ep.append(diag["end_p"])
                if diag["think_kl"] is not None:
                    recent_kl.append(diag["think_kl"])
                    recent_bc.append(diag["base_close_p"])
                    recent_sc.append(diag["stud_close_p"])
                log.append({
                    "step": n, "case": case["name"], "moment": moment["step"], "kind": moment.get("kind"),
                    "loss": cost_val, "ce": diag["ce"], "end_p": diag["end_p"],
                    "think_kl": diag["think_kl"], "base_close_p": diag["base_close_p"], "stud_close_p": diag["stud_close_p"],
                    "target_tokens": len(target), "seconds": time.time() - began,
                })
            if micro > 0 and (micro >= a.accum or n == len(todo) or n in stops or n in epoch_stops):
                if micro > 1:
                    for v in values:
                        if v.grad is not None:
                            v.grad.div_(micro)
                lr = a.rate * min(1.0, n / a.warm) * max(0.05, 1.0 - (n - 1) / max(1, len(todo)))
                for group in optimiser.param_groups:
                    group["lr"] = lr
                torch.nn.utils.clip_grad_norm_(values, 1.0)
                optimiser.step()
                optimiser.zero_grad(set_to_none=True)
                micro = 0
            if recent and (n % a.every == 0 or n == len(todo)):
                mem = f", {torch.cuda.max_memory_allocated() / 2**30:.0f} GB peak" if a.device == "cuda" else ""
                q_str = f"{sum(recent_q)/len(recent_q):.3f}" if recent_q else "-"
                a_str = f"{sum(recent_a)/len(recent_a):.3f}" if recent_a else "-"
                ep_str = f"{sum(recent_ep)/len(recent_ep):.4f}"
                kl_extra = ""
                if recent_kl:
                    kl_extra = (
                        f", think_kl={sum(recent_kl)/len(recent_kl):.4f}"
                        f" close_p={sum(recent_bc)/len(recent_bc):.3f}->{sum(recent_sc)/len(recent_sc):.3f}"
                    )
                print(
                    f"sft {n}/{len(todo)}: ce {sum(recent)/len(recent):.3f} (quiet={q_str}, active={a_str}, end_p={ep_str}{kl_extra}), "
                    f"{(time.time() - start)/n:.2f}s/step{mem}",
                    flush=True,
                )
                recent, recent_q, recent_a, recent_kl, recent_bc, recent_sc, recent_ep = [], [], [], [], [], [], []
            if n % 100 == 0 or n in stops or n in epoch_stops:
                r.save_strips(Path(a.out).with_suffix(".part.safetensors"))
                write_json(Path(a.out).with_suffix(".log.json"), log)
            if n in stops or n in epoch_stops:
                r.save_strips(numbered(n))
                print(f"saved intermediate adapter -> {numbered(n)}", flush=True)
    finally:
        optimiser.zero_grad(set_to_none=True)
        for v in values:
            v.requires_grad_(False)
            v.grad = None
    r.save_strips(a.out)
    write_json(Path(a.out).with_suffix(".log.json"), log)
    print(f"sft done: {len(log)} steps in {time.time() - start:.0f}s ({lost} OOM) -> {a.out}", flush=True)


# ---------------------------------------------------------------- grpo (Verifiable GUI-G2 + InfiGUI-R1)


_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n(.*?)\n</parameter>", re.DOTALL)
_FUNC_RE = re.compile(r"^\s*<function=([^>\n]+)>\n(.*?)</function>\s*$", re.DOTALL)


def _parse_point_1000(raw: str):
    """Exact Python mirror of Rust `action::parse_point`: accepts `[x, y]`, `(x, y)`, or `x, y` in `0..=1000`."""
    s = raw.strip()
    try:
        arr = json.loads(s)
        if isinstance(arr, list) and len(arr) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in arr):
            x, y = arr
            return (x, y) if (0 <= x <= 1000 and 0 <= y <= 1000) else None
    except Exception:
        pass
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
    parts = s.split(",")
    if len(parts) != 2:
        return None
    try:
        x, y = int(parts[0].strip()), int(parts[1].strip())
    except ValueError:
        return None
    return (x, y) if (0 <= x <= 1000 and 0 <= y <= 1000) else None


def _rect_map(box_1000, pt):
    """Exact Python mirror of Rust `patches::Rect::map`."""
    x0, y0, x1, y1 = box_1000
    rx, ry = pt
    x = x0 + (rx * (x1 - x0) + 500) // 1000
    y = y0 + (ry * (y1 - y0) + 500) // 1000
    return (min(1000, x), min(1000, y))


def _resolve_point(pt, region: int, regions, check_bezel: bool = True):
    """Exact Python mirror of Rust `Action::resolve_err` (including double-map edge-bezel guard on clicks).

    Returns `(resolved_pt, err_kind)` where `err_kind` is `None`, `"stale_region"`, or `"double_map"`.
    """
    if region == 0:
        return pt, None
    if not regions or region >= len(regions) or regions[region] is None:
        return None, "stale_region"
    box = regions[region]
    x0, y0, x1, y1 = box
    mapped = _rect_map(box, pt)
    if check_bezel:
        small_crop = (x1 - x0 <= 500) or (y1 - y0 <= 500)
        if small_crop and x0 <= pt[0] <= x1 and y0 <= pt[1] <= y1:
            collapsed = (
                (mapped[0] >= 992 and pt[0] < 992)
                or (mapped[0] <= 8 and pt[0] > 8)
                or (mapped[1] <= 12 and pt[1] > 12)
                or (mapped[1] >= 992 and pt[1] < 992)
            )
            if collapsed:
                return None, "double_map"
    return mapped, None


def _canonical_keys(keys):
    aliases = {
        "command": "cmd", "meta": "cmd", "super": "cmd", "control": "ctrl",
        "option": "alt", "opt": "alt", "return": "enter", "esc": "escape",
        "del": "delete", "spacebar": "space", "plus": "+",
        "arrowup": "up", "arrowdown": "down", "arrowleft": "left", "arrowright": "right",
    }
    norm = [aliases.get(k.strip().lower(), k.strip().lower()) for k in keys]
    mods = sorted(k for k in norm if k in ("alt", "cmd", "ctrl", "shift"))
    rest = [k for k in norm if k not in ("alt", "cmd", "ctrl", "shift")]
    return mods + rest


def parse_tool_calls_outside_think(text: str, already_closed: bool, regions):
    """Extracts and validates `<tool_call>` blocks strictly outside `<think>...</think>`.

    Returns a dict with keys: `answer_text`, `spoken`, `calls`, `malformed`, `stale_region`, `canvas_calls`, `xml_leak`.
    """
    clean = text.replace("<|im_end|>", "")
    if not already_closed:
        if "</think>" not in clean:
            return {
                "answer_text": "",
                "spoken": "",
                "calls": [],
                "malformed": 0,
                "stale_region": 0,
                "canvas_calls": 0,
                "xml_leak": False,
            }
        answer_text = clean.split("</think>", 1)[1]
    else:
        answer_text = clean

    calls = []
    malformed = 0
    stale_region = 0
    canvas_calls = 0

    for m in _TOOL_CALL_RE.finditer(answer_text):
        body = m.group(1)
        fm = _FUNC_RE.match(body)
        if not fm:
            malformed += 1
            continue
        fname = fm.group(1).strip()
        pbody = fm.group(2)
        params = {}
        dup = False
        pos = 0
        for pm in _PARAM_RE.finditer(pbody):
            if pbody[pos : pm.start()].strip():
                dup = True
                break
            k, v = pm.group(1).strip(), pm.group(2)
            if k in params:
                dup = True
                break
            params[k] = v
            pos = pm.end()
        if dup or pbody[pos:].strip():
            malformed += 1
            continue

        if fname in ("canvas_draw", "canvas"):
            canvas_calls += 1
            calls.append({"func": fname, "region": 0, "point": None, "err": None, "params": params})
            continue

        uses_region = fname in ("click", "double_click", "right_click", "drag", "scroll")
        region = 0
        if "region" in params:
            if not uses_region:
                malformed += 1
                continue
            try:
                region = int(params.pop("region").strip())
                if region < 0:
                    raise ValueError
            except ValueError:
                malformed += 1
                continue

        if fname in ("click", "double_click", "right_click"):
            if set(params.keys()) != {"coordinate"}:
                malformed += 1
                continue
            pt = _parse_point_1000(params["coordinate"])
            if pt is None:
                malformed += 1
                continue
            resolved, err = _resolve_point(pt, region, regions, check_bezel=False)
            if err is not None:
                stale_region += 1
                calls.append({"func": fname, "region": region, "point": None, "err": err, "params": params})
            else:
                calls.append({"func": fname, "region": region, "point": resolved, "err": None, "params": params})
        elif fname == "drag":
            params.pop("coordinate", None)
            if set(params.keys()) != {"start_coordinate", "end_coordinate"}:
                malformed += 1
                continue
            p0 = _parse_point_1000(params["start_coordinate"])
            p1 = _parse_point_1000(params["end_coordinate"])
            if p0 is None or p1 is None or p0 == p1:
                malformed += 1
                continue
            r0, e0 = _resolve_point(p0, region, regions, check_bezel=False)
            r1, e1 = _resolve_point(p1, region, regions, check_bezel=False)
            if e0 or e1:
                stale_region += 1
                calls.append({"func": fname, "region": region, "point": None, "err": e0 or e1, "params": params})
            else:
                calls.append({"func": fname, "region": region, "point": (r0, r1), "err": None, "params": params})
        elif fname == "scroll":
            if not {"coordinate", "amount"}.issubset(params.keys()) or not set(params.keys()).issubset({"coordinate", "amount", "direction"}):
                malformed += 1
                continue
            pt = _parse_point_1000(params["coordinate"])
            try:
                amt = int(params["amount"].strip())
            except ValueError:
                amt = 0
            if pt is None or amt == 0:
                malformed += 1
                continue
            if "direction" in params:
                d = params["direction"].strip().strip('"').lower()
                if d == "down":
                    amt = abs(amt)
                elif d == "up":
                    amt = -abs(amt)
                else:
                    malformed += 1
                    continue
            resolved, err = _resolve_point(pt, region, regions, check_bezel=False)
            if err is not None:
                stale_region += 1
                calls.append({"func": fname, "region": region, "point": None, "err": err, "params": params})
            else:
                calls.append({"func": fname, "region": region, "point": resolved, "amount": amt, "err": None, "params": params})
        elif fname == "key":
            if set(params.keys()) != {"keys"}:
                malformed += 1
                continue
            try:
                ks = json.loads(params["keys"].strip())
                if not isinstance(ks, list) or not ks or not all(isinstance(k, str) and k.strip() for k in ks):
                    raise ValueError
            except Exception:
                malformed += 1
                continue
            calls.append({"func": fname, "region": 0, "keys": ks, "err": None, "params": params})
        elif fname == "type":
            if set(params.keys()) != {"text"} or not params["text"]:
                malformed += 1
                continue
            calls.append({"func": fname, "region": 0, "text": params["text"], "err": None, "params": params})
        else:
            malformed += 1

    spoken = _TOOL_CALL_RE.sub("", answer_text).strip()
    xml_leak = any(tok in spoken for tok in ("<tool_call>", "</tool_call>", "<function=", "<parameter=", "<think>", "</think>"))
    return {
        "answer_text": answer_text,
        "spoken": spoken,
        "calls": calls,
        "malformed": malformed,
        "stale_region": stale_region,
        "canvas_calls": canvas_calls,
        "xml_leak": xml_leak,
    }


def _box_edge_dist(px: float, py: float, box) -> float:
    x0, y0, x1, y1 = box
    dx = (x0 - px) if px < x0 else ((px - x1) if px > x1 else 0.0)
    dy = (y0 - py) if py < y0 else ((py - y1) if py > y1 else 0.0)
    return math.hypot(dx, dy)


def score_grpo_rollout(completion: dict, moment: dict, width: int, height: int) -> dict:
    """Verifiable `GUI-G2` + `UI-R1` + `InfiGUI-R1` reward for one rollout completion.

    Returns `{reward, hit, pixel_error, r_point, r_region, r_format, r_hygiene, used_region, expected_inside}`.
    """
    regions = moment.get("regions") or []
    already_closed = bool(moment.get("already_closed", False))
    finished = bool(completion.get("finished", False))
    thought_tokens = int(completion.get("thought_tokens", 0))
    forced_close = completion.get("forced_close_idx") is not None
    parsed = parse_tool_calls_outside_think(completion.get("text", ""), already_closed, regions)

    expect = moment.get("expect")
    r_point, r_region, r_format, r_hygiene = 0.0, 0.0, 0.0, 0.0
    hit = False
    pixel_error = None
    used_region = None
    expected_inside = bool(moment.get("inside"))

    calls = parsed["calls"]
    non_canvas = [c for c in calls if c["func"] not in ("canvas_draw", "canvas")]
    first = calls[0] if calls else None

    click_map = {"click": "click", "double": "double_click", "right": "right_click"}
    if isinstance(expect, dict) and any(k in expect for k in click_map):
        exp_key = next(k for k in click_map if k in expect)
        want_func = click_map[exp_key]
        box = expect[exp_key]
        x0, y0, x1, y1 = box
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        cx_1000 = int(round(cx * 1000.0 / max(1, width - 1)))
        cy_1000 = int(round(cy * 1000.0 / max(1, height - 1)))
        active_covering = [
            rid for rid in range(1, len(regions))
            if regions[rid] is not None
            and regions[rid] != [0, 0, 1000, 1000]
            and regions[rid][0] <= cx_1000 <= regions[rid][2]
            and regions[rid][1] <= cy_1000 <= regions[rid][3]
        ]
        if active_covering:
            expected_inside = True

        if first is None:
            # Explicit silence penalty on action steps so silence is always strictly worse than attempting a click.
            r_hygiene -= 0.35
        elif first.get("err") is not None:
            used_region = first.get("region")
            r_region = -0.35
        elif first["func"] == want_func and first.get("point") is not None:
            gx, gy = first["point"]
            used_region = first["region"]
            px = gx * max(0, width - 1) // 1000
            py = gy * max(0, height - 1) // 1000
            d_edge = _box_edge_dist(px, py, box)
            d_center = math.hypot(px - cx, py - cy)
            pixel_error = d_edge
            hit = d_edge == 0.0
            if hit:
                r_point = 1.0 + 0.10 * math.exp(-((d_center / 30.0) ** 2))
            else:
                r_point = 0.50 * math.exp(-((d_edge / 80.0) ** 2))

            if active_covering:
                r_region = 0.25 if used_region in active_covering else -0.25
            else:
                r_region = 0.10 if used_region == 0 else -0.35
        else:
            # Wrong tool type on a click step.
            r_point = 0.0
    elif isinstance(expect, dict) and "key" in expect:
        want = expect["key"]
        if first is None:
            r_hygiene -= 0.35
        elif first["func"] == "key" and first.get("err") is None:
            got_norm = _canonical_keys(first["keys"])
            alts = [_canonical_keys(alt.split("+")) for alt in want.split("|")]
            hit = got_norm in alts
            r_point = 1.0 if hit else 0.0
    elif isinstance(expect, dict) and "type" in expect:
        want = expect["type"].strip().lower()
        if first is None:
            r_hygiene -= 0.35
        elif first["func"] == "type" and first.get("err") is None:
            hit = first["text"].strip().lower() == want
            r_point = 1.0 if hit else 0.0
    elif isinstance(expect, dict) and "scroll" in expect:
        want_dir = 1 if expect["scroll"] > 0 else -1
        if first is None:
            r_hygiene -= 0.35
        elif first["func"] == "scroll" and first.get("err") is None:
            got_dir = 1 if first["amount"] > 0 else -1
            hit = got_dir == want_dir
            r_point = 1.0 if hit else 0.0
    elif isinstance(expect, dict) and "scroll_at" in expect:
        want_dir = 1 if expect["scroll_at"]["dir"] > 0 else -1
        area = expect["scroll_at"]["area"]
        if first is None:
            r_hygiene -= 0.35
        elif first["func"] == "scroll" and first.get("err") is None and first.get("point") is not None:
            gx, gy = first["point"]
            px = gx * max(0, width - 1) // 1000
            py = gy * max(0, height - 1) // 1000
            d_edge = _box_edge_dist(px, py, area)
            pixel_error = d_edge
            got_dir = 1 if first["amount"] > 0 else -1
            hit = (d_edge == 0.0) and (got_dir == want_dir)
            r_point = 1.0 if hit else (0.40 * math.exp(-((d_edge / 80.0) ** 2)) if got_dir == want_dir else 0.0)
    elif isinstance(expect, dict) and "drag" in expect:
        b0, b1 = expect["drag"]["from"], expect["drag"]["to"]
        if first is None:
            r_hygiene -= 0.35
        elif first["func"] == "drag" and first.get("err") is None and first.get("point") is not None:
            (g0x, g0y), (g1x, g1y) = first["point"]
            d0 = _box_edge_dist(g0x * max(0, width - 1) // 1000, g0y * max(0, height - 1) // 1000, b0)
            d1 = _box_edge_dist(g1x * max(0, width - 1) // 1000, g1y * max(0, height - 1) // 1000, b1)
            d_edge = max(d0, d1)
            pixel_error = d_edge
            hit = d_edge == 0.0
            r_point = 1.0 if hit else 0.50 * math.exp(-((d_edge / 80.0) ** 2))

    # Format reward: clean finished single tool call with zero parse/region/XML errors.
    if finished and non_canvas and parsed["malformed"] == 0 and parsed["stale_region"] == 0 and not parsed["xml_leak"]:
        r_format = 0.15

    # Hygiene penalties (prevent canvas spam, rambling <think>, truncation, multi-call batching, zero-think collapse).
    if parsed["canvas_calls"] > 0:
        r_hygiene -= 0.50
    if forced_close or thought_tokens > 112:
        r_hygiene -= 0.20
    if not finished:
        r_hygiene -= 0.25
    if len(calls) > 1:
        r_hygiene -= 0.15
    if not already_closed and thought_tokens == 0:
        r_hygiene -= 0.10

    total = r_point + r_region + r_format + r_hygiene
    return {
        "reward": total,
        "hit": hit,
        "pixel_error": pixel_error,
        "r_point": r_point,
        "r_region": r_region,
        "r_format": r_format,
        "r_hygiene": r_hygiene,
        "used_region": used_region,
        "expected_inside": expected_inside,
    }


@torch.no_grad()
def _grpo_prefill_caches(r, case, moment):
    """Prefills `0..laid.last` once for frozen reference (`s.on=False`) and student (`s.on=True`) per GRPO group."""
    assert not any(s.merged for s in r.strips.values()), "grpo cannot run while strips are merged"
    prompt_laid = r.lay(case, moment, [[]] * moment["step"])
    ref_cache = DynamicCache(config=r.model.config)
    stud_cache = DynamicCache(config=r.model.config)
    if prompt_laid.last > 0:
        was = [s.on for s in r.strips.values()]
        for s in r.strips.values():
            s.on = False
        try:
            r.read(prompt_laid, ref_cache, 0, prompt_laid.last)
        finally:
            for s, on in zip(r.strips.values(), was):
                s.on = on
        r.read(prompt_laid, stud_cache, 0, prompt_laid.last)
    return ref_cache, stud_cache


def grpo_loss_of(
    r,
    case,
    moment,
    tokens,
    advantage: float,
    old_logprobs=None,
    forced_close_idx=None,
    kl_beta: float = 0.04,
    clip_eps: float = 0.2,
    learn: bool = True,
    ref_prefix_cache=None,
    stud_prefix_cache=None,
    precomputed_ref_logp=None,
):
    """Clipped GRPO policy surrogate (dual-clip on negative advantage) + Schulman `k3` KL anchor to frozen base Qwen4.

    Prefix before the newest image (`0..laid.last`) is cached under `no_grad` (or reused across a group via
    `ref_prefix_cache` / `stud_prefix_cache`), matching `sft_loss_of`.
    Returns `(total_loss, diag_dict)`.
    """
    assert tokens, "grpo_loss_of requires non-empty completion tokens"
    assert not any(s.merged for s in r.strips.values()), "grpo_loss_of cannot run while strips are merged"
    laid = r.lay(case, moment, [[]] * moment["step"], more=tokens)
    want = torch.tensor(r.fold(tokens), device=r.device, dtype=torch.long)

    mask = torch.ones(len(tokens), device=r.device, dtype=torch.float32)
    if forced_close_idx is not None and 0 <= forced_close_idx < len(tokens):
        mask[forced_close_idx] = 0.0
    denom = mask.sum().clamp(min=1.0)

    # 1. Exact frozen base log-probs using identical prefix/tail split so untrained `kl == 0.0` bit-identically.
    if precomputed_ref_logp is not None:
        ref_logp = precomputed_ref_logp
    else:
        was = [s.on for s in r.strips.values()]
        for s in r.strips.values():
            s.on = False
        try:
            with torch.no_grad():
                if ref_prefix_cache is not None:
                    ref_cache = copy.deepcopy(ref_prefix_cache)
                else:
                    ref_cache = DynamicCache(config=r.model.config)
                    if laid.last > 0:
                        r.read(laid, ref_cache, 0, laid.last)
                ref_scores = r.read(laid, ref_cache, laid.last)
                assert ref_scores.shape[0] >= len(tokens) + 1, "tail shorter than completion + 1"
                ref_logits = ref_scores[-len(tokens) - 1 : -1].float()
                ref_logp = nn.functional.log_softmax(ref_logits, dim=-1).gather(-1, want[:, None]).squeeze(-1).detach()
                del ref_cache, ref_scores, ref_logits
        finally:
            for s, on in zip(r.strips.values(), was):
                s.on = on

    # 2. Student forward pass with gradients through newest image + completion.
    if stud_prefix_cache is not None:
        cache = copy.deepcopy(stud_prefix_cache)
    else:
        cache = DynamicCache(config=r.model.config)
        with torch.no_grad():
            if laid.last > 0:
                r.read(laid, cache, 0, laid.last)
    with torch.set_grad_enabled(learn):
        scores = r.read(laid, cache, laid.last)
        assert scores.shape[0] >= len(tokens) + 1, "tail shorter than completion + 1"
        s_logits = scores[-len(tokens) - 1 : -1].float()
        s_logp = nn.functional.log_softmax(s_logits, dim=-1).gather(-1, want[:, None]).squeeze(-1)

        lp_diff_abs = 0.0
        if old_logprobs is not None:
            old_lp = torch.tensor(old_logprobs, device=r.device, dtype=torch.float32)
            assert old_lp.shape == s_logp.shape, f"old_logprobs len {len(old_logprobs)} != tokens len {len(tokens)}"
            lp_diff_abs = ((s_logp.detach() - old_lp).abs() * mask).sum().item() / denom.item()
            ratio = torch.exp((s_logp - old_lp).clamp(-2.0, 2.0))
            clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
            surr = torch.minimum(ratio * advantage, clipped * advantage)
            if advantage < 0.0:
                # Dual-clip PPO (Ye et al.): bounds negative-advantage spikes from BF16 MoE routing drift.
                surr = torch.maximum(surr, torch.full_like(surr, 3.0 * advantage))
            pg_tok = -surr
            clip_frac = (((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).float() * mask).sum().item() / denom.item()
        else:
            ratio = torch.exp(s_logp - s_logp.detach())
            pg_tok = -(ratio * advantage)
            clip_frac = 0.0

        pg_loss = (pg_tok * mask).sum() / denom
        log_diff = (ref_logp - s_logp).clamp(-5.0, 5.0)
        kl_tok = torch.exp(log_diff) - log_diff - 1.0
        kl_loss = (kl_tok * mask).sum() / denom
        total = pg_loss + kl_beta * kl_loss

        diag = {
            "loss": total.item(),
            "pg": pg_loss.item(),
            "kl": kl_loss.item(),
            "clip_frac": clip_frac,
            "lp_diff": lp_diff_abs,
            "tokens": int(denom.item()),
        }
        return total, diag


def grpo(r, a):
    """Verifiable GRPO optimizer consuming `real rollout` group completions and `samples.json`."""
    if Path(a.out).exists():
        print(f"{a.out} is there already: not trained again", flush=True)
        return
    assert a.rollouts, "grpo requires --rollouts <path from real rollout>"
    assert a.accum >= 1, f"--accum must be >= 1, got {a.accum}"
    assert a.warm >= 1, f"--warm must be >= 1, got {a.warm}"
    assert a.kl_beta >= 0.0, f"--kl-beta must be >= 0, got {a.kl_beta}"
    assert a.clip_eps > 0.0, f"--clip-eps must be > 0, got {a.clip_eps}"
    r.use(a.samples, a.screens)
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(a.seed)

    # Index exported moments by `(case_name, step)`.
    moment_index = {}
    for case in r.cases:
        way = "regions" if "regions" in case else "squares"
        for m in case[way]:
            moment_index[(case["name"], int(m["step"]))] = (case, m)

    rollout_doc = json.loads(Path(a.rollouts).read_text())
    raw_groups = rollout_doc.get("rollouts", [])
    unit = r.marks["unit"]

    # Score every rollout group deterministically before optimization.
    groups = []
    skipped_missing, skipped_zero_var, skipped_len = 0, 0, 0
    total_hits, total_comps, inside_hits, inside_comps, all_rewards = 0, 0, 0, 0, []

    for item in raw_groups:
        key = (item["case"], int(item["step"]))
        if key not in moment_index:
            skipped_missing += 1
            continue
        case, moment = moment_index[key]
        comps = [c for c in item.get("completions", []) if c.get("tokens")]
        if len(comps) < 2:
            skipped_zero_var += 1
            continue
        total_sq = (case["width"] // unit) * (case["height"] // unit)
        max_comp_len = max(len(c["tokens"]) for c in comps)
        if sft_learned_from(moment, max_comp_len, unit, total_sq) > a.most_tokens:
            skipped_len += 1
            continue

        scored = [score_grpo_rollout(c, moment, case["width"], case["height"]) for c in comps]
        rewards = [s["reward"] for s in scored]
        all_rewards.extend(rewards)
        for s in scored:
            total_comps += 1
            if s["hit"]:
                total_hits += 1
            if s["expected_inside"]:
                inside_comps += 1
                if s["hit"]:
                    inside_hits += 1

        mean_r = sum(rewards) / len(rewards)
        var_r = sum((x - mean_r) ** 2 for x in rewards) / len(rewards)
        std_r = math.sqrt(var_r)
        if std_r < a.min_std:
            skipped_zero_var += 1
            continue
        advs = [(x - mean_r) / (std_r + 1e-6) for x in rewards]
        groups.append((case, moment, comps, scored, advs, mean_r, std_r))

    hit_pct = 100.0 * total_hits / max(1, total_comps)
    in_pct = 100.0 * inside_hits / max(1, inside_comps)
    avg_r = sum(all_rewards) / max(1, len(all_rewards))
    print(
        f"grpo: {len(groups)} active groups from {len(raw_groups)} rollout moments "
        f"(skipped: zero_var={skipped_zero_var}, len={skipped_len}, missing={skipped_missing}) | "
        f"rollout mean_r={avg_r:.3f}, hit={total_hits}/{total_comps} ({hit_pct:.1f}%), "
        f"inside={inside_hits}/{inside_comps} ({in_pct:.1f}%)",
        flush=True,
    )
    if not groups:
        raise SystemExit("STOP: grpo found 0 active groups with reward variance >= --min-std")

    rng = random.Random(a.seed)
    rng.shuffle(groups)
    base = groups[: a.limit]
    todo = []
    for p_idx in range(a.passes):
        extra = list(base)
        if p_idx > 0:
            rng.shuffle(extra)
        todo.extend(extra)

    values = list(r.values().values())
    if a.init_adapter:
        r.strips_from(a.init_adapter)
        print(f"grpo: warm-started strips from {a.init_adapter} (KL anchored to frozen base Qwen4)", flush=True)
    else:
        for s in r.strips.values():
            s.start()
            s.on = True
    for v in values:
        v.requires_grad_(True)

    print(
        f"grpo: {len(todo)} group updates ({len(base)} x {a.passes}), "
        f"{sum(v.numel() for v in values) / 1e6:.1f}M params, lr={a.rate}, accum={a.accum}, "
        f"kl_beta={a.kl_beta}, clip_eps={a.clip_eps}",
        flush=True,
    )

    optimiser = torch.optim.AdamW(values, lr=a.rate, weight_decay=0.0)
    start, recent_loss, recent_kl, recent_clip, recent_r, log, lost, micro = time.time(), [], [], [], [], [], 0, 0

    try:
        for n, (case, moment, comps, scored, advs, mean_r, std_r) in enumerate(todo, 1):
            began = time.time()
            g_len = len(comps)
            g_loss, g_kl, g_clip, g_lp_diff, ok_count = 0.0, 0.0, 0.0, 0.0, 0
            loss_t, ref_pc, stud_pc = None, None, None
            try:
                ref_pc, stud_pc = _grpo_prefill_caches(r, case, moment)
                for comp, adv in zip(comps, advs):
                    loss_t, diag = grpo_loss_of(
                        r,
                        case,
                        moment,
                        comp["tokens"],
                        advantage=adv,
                        old_logprobs=comp.get("old_logprobs"),
                        forced_close_idx=comp.get("forced_close_idx"),
                        kl_beta=a.kl_beta,
                        clip_eps=a.clip_eps,
                        learn=True,
                        ref_prefix_cache=ref_pc,
                        stud_prefix_cache=stud_pc,
                    )
                    if not torch.isfinite(loss_t):
                        write_json(Path(a.out).with_suffix(".log.json"), log)
                        raise SystemExit(f"STOP: non-finite GRPO loss at group {n} ({case['name']}[{moment['step']}])")
                    (loss_t / g_len).backward()
                    g_loss += diag["loss"]
                    g_kl += diag["kl"]
                    g_clip += diag["clip_frac"]
                    g_lp_diff += diag["lp_diff"]
                    ok_count += 1
                    loss_t = None
                ref_pc, stud_pc = None, None
                if n == 1:
                    print(
                        f"grpo group 1 parity check: mean |s_logp - rust_old_logp|={g_lp_diff / g_len:.4f}, "
                        f"kl={g_kl / g_len:.4f}, clip={100 * g_clip / g_len:.1f}%",
                        flush=True,
                    )
            except torch.OutOfMemoryError:
                loss_t, ref_pc, stud_pc = None, None, None
                optimiser.zero_grad(set_to_none=True)
                micro = 0
                ok_count = 0
                if a.device == "cuda":
                    torch.cuda.empty_cache()
                lost += 1
                print(f"grpo group {n} ({case['name']}[{moment['step']}]) OOM: {lost} skipped", flush=True)
                if lost > a.most_lost:
                    raise SystemExit(f"STOP: {lost} OOM groups exceeded --most-lost {a.most_lost}")

            if ok_count == g_len:
                micro += 1
                avg_gl, avg_kl, avg_cl = g_loss / g_len, g_kl / g_len, g_clip / g_len
                recent_loss.append(avg_gl)
                recent_kl.append(avg_kl)
                recent_clip.append(avg_cl)
                recent_r.append(mean_r)
                log.append({
                    "group": n,
                    "case": case["name"],
                    "step": moment["step"],
                    "mean_reward": mean_r,
                    "std_reward": std_r,
                    "hits": sum(1 for s in scored if s["hit"]),
                    "group_size": g_len,
                    "loss": avg_gl,
                    "kl": avg_kl,
                    "clip_frac": avg_cl,
                    "seconds": time.time() - began,
                })

            if micro > 0 and (micro >= a.accum or n == len(todo)):
                if micro > 1:
                    for v in values:
                        if v.grad is not None:
                            v.grad.div_(micro)
                lr = a.rate * min(1.0, n / a.warm) * max(0.1, 1.0 - (n - 1) / max(1, len(todo)))
                for pg in optimiser.param_groups:
                    pg["lr"] = lr
                torch.nn.utils.clip_grad_norm_(values, 1.0)
                optimiser.step()
                optimiser.zero_grad(set_to_none=True)
                micro = 0

            if recent_loss and (n % a.every == 0 or n == len(todo)):
                mem = f", {torch.cuda.max_memory_allocated() / 2**30:.0f} GB peak" if a.device == "cuda" else ""
                print(
                    f"grpo {n}/{len(todo)}: loss={sum(recent_loss)/len(recent_loss):.4f}, "
                    f"kl={sum(recent_kl)/len(recent_kl):.4f}, clip={100*sum(recent_clip)/len(recent_clip):.1f}%, "
                    f"mean_r={sum(recent_r)/len(recent_r):.3f}, {(time.time() - start)/n:.2f}s/group{mem}",
                    flush=True,
                )
                recent_loss, recent_kl, recent_clip, recent_r = [], [], [], []
            if n % 50 == 0:
                r.save_strips(Path(a.out).with_suffix(".part.safetensors"))
                write_json(Path(a.out).with_suffix(".log.json"), log)
    finally:
        optimiser.zero_grad(set_to_none=True)
        for v in values:
            v.requires_grad_(False)
            v.grad = None

    r.save_strips(a.out)
    write_json(Path(a.out).with_suffix(".log.json"), log)
    print(f"grpo done: {len(log)} groups in {time.time() - start:.0f}s ({lost} OOM) -> {a.out}", flush=True)


def _strip_to_weight_key(where: str) -> str:
    """Maps a `tune.py` strip prefix (e.g. `layers.0.shared_expert.gate_proj`) to its safetensors weight key."""
    if ".shared_expert." in where:
        where = where.replace(".shared_expert.", ".mlp.shared_expert.")
    return f"model.language_model.{where}.weight"


def merge_checkpoint(a):
    """Folds a trained FP32 LoRA adapter permanently into a copy of the base safetensors checkpoint (shard-by-shard)."""
    src = Path(a.model)
    dst = Path(a.out_model)
    adapter = load_file(a.adapter)
    prefixes = sorted({k.rsplit(".", 1)[0] for k in adapter})
    deltas_by_key = {}
    for pref in prefixes:
        wkey = _strip_to_weight_key(pref)
        deltas_by_key[wkey] = (adapter[f"{pref}.into"], adapter[f"{pref}.out"])
    dst.mkdir(parents=True, exist_ok=True)
    # Copy all non-weight files (config, tokenizer, index, python modules, etc.)
    for item in src.iterdir():
        if item.name.endswith(".safetensors") or item.name.startswith("."):
            continue
        target = dst / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)
    shards = sorted(src.glob("model*.safetensors")) or sorted(src.glob("*.safetensors"))
    assert shards, f"no .safetensors shards found in {src}"
    dev = a.device if a.device != "cpu" else "cpu"
    matched, err_sq, dw_sq, t0 = 0, 0.0, 0.0, time.time()
    for i, shard in enumerate(shards, 1):
        out_tensors = {}
        shard_merged = 0
        with safe_open(shard, framework="pt", device="cpu") as f:
            metadata = f.metadata()
            for k in f.keys():
                t = f.get_tensor(k)
                if k in deltas_by_key:
                    into, out = deltas_by_key[k]
                    orig_dtype = t.dtype
                    delta = out.to(dev, torch.float32) @ into.to(dev, torch.float32)
                    merged = (t.to(dev, torch.float32) + delta).to(orig_dtype)
                    err = (merged.float() - (t.to(dev, torch.float32) + delta)).double()
                    err_sq += (err * err).sum().item()
                    dw_sq += (delta.double() ** 2).sum().item()
                    out_tensors[k] = merged.cpu().contiguous()
                    matched += 1
                    shard_merged += 1
                else:
                    out_tensors[k] = t
        save_file(out_tensors, dst / shard.name, metadata=metadata)
        print(f"merge shard {i}/{len(shards)} ({shard.name}): folded {shard_merged} strips ({time.time() - t0:.1f}s)", flush=True)
    assert matched == len(deltas_by_key), f"matched {matched}/{len(deltas_by_key)} adapter strips in {src}"
    rel = (err_sq / dw_sq) ** 0.5 if dw_sq > 0 else 0.0
    print(f"merged {matched} strips -> {dst} in {time.time() - t0:.1f}s (relative dtype rounding err {100 * rel:.2f}%)", flush=True)


# ---------------------------------------------------------------- probe


PROBE_LABELS = ("quiet", "act", "speak")


def probe_label(kind):
    """Maps `Expect::kind()` to 3-class `{quiet, act, speak}`, or `-1` for `"no action"` (`Still`, words allowed)."""
    if kind == "keep quiet":
        return 0
    if kind in ("click or scroll", "type or key"):
        return 1
    if kind == "speak to the user":
        return 2
    if kind == "no action":
        return -1
    raise ValueError(f"unknown moment kind: {kind!r}")


def auroc(labels, scores):
    """Exact ROC-AUC via Mann-Whitney U with average ranks for ties."""
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    pos_rank = sum(ranks[k] for k, y in enumerate(labels) if y)
    return (pos_rank - pos * (pos + 1) / 2.0) / (pos * neg)


@torch.no_grad()
def eval_probe(head, x, y, kinds):
    probs = torch.softmax(head(x), dim=-1)
    assert torch.isfinite(probs).all(), "probe produced non-finite probabilities"
    preds = probs.argmax(dim=-1)
    yt_all, yp_all = y.tolist(), preds.tolist()
    by_kind = {}
    for kind, p in zip(kinds, yp_all):
        row = by_kind.setdefault(kind, {"n": 0, "quiet": 0, "act": 0, "speak": 0})
        row["n"] += 1
        row[PROBE_LABELS[p]] += 1
    # Score 3-class metrics and quiet-vs-respond only on strictly labeled moments (excluding `no action` / Still).
    keep = [i for i, t in enumerate(yt_all) if t >= 0]
    yt, yp = [yt_all[i] for i in keep], [yp_all[i] for i in keep]
    p_quiet = [probs[i, 0].item() for i in keep]
    n = len(yt)
    conf = [[0] * 3 for _ in range(3)]
    for t, p in zip(yt, yp):
        conf[t][p] += 1
    per_class = {}
    for c, name in enumerate(PROBE_LABELS):
        tp = conf[c][c]
        total = sum(conf[c])
        pred_c = sum(conf[r][c] for r in range(3))
        rec = tp / total if total else None
        prec = tp / pred_c if pred_c else None
        f1 = 2 * prec * rec / (prec + rec) if (prec and rec) else (0.0 if total else None)
        per_class[name] = {"count": total, "recall": rec, "precision": prec, "f1": f1}
    is_quiet = [int(t == 0) for t in yt]
    respond_p = sorted(p for p, q in zip(p_quiet, is_quiet) if q == 0)
    quiet_p = [p for p, q in zip(p_quiet, is_quiet) if q == 1]
    quiet_at_95 = None
    if respond_p and quiet_p:
        misses = int(0.05 * len(respond_p))
        thr = respond_p[len(respond_p) - 1 - misses]
        quiet_at_95 = sum(p > thr for p in quiet_p) / len(quiet_p)
    return {
        "n": n,
        "n_total": len(yt_all),
        "accuracy": sum(t == p for t, p in zip(yt, yp)) / max(1, n),
        "per_class": per_class,
        "quiet_vs_respond": {
            "auroc": auroc(is_quiet, p_quiet),
            "acc_at_05": sum((p >= 0.5) == bool(q) for p, q in zip(p_quiet, is_quiet)) / max(1, n),
            "quiet_recall_at_95_respond": quiet_at_95,
        },
        "by_kind": by_kind,
        "confusion": conf,
    }


def probe(r, a):
    """Trains a regularized linear trigger head (`quiet` / `act` / `speak`) on frozen last-token hidden states."""
    if Path(a.out).exists():
        print(f"{a.out} is there already: not probed again", flush=True)
        return
    r.strips_from(a.adapter)
    way = a.way or "squares"

    def extract(samples_path, screens_path, only=None, limit=None):
        r.use(samples_path, screens_path)
        cases = [c for c in r.cases if not only or only in c["name"]][:limit]
        feats, labels, kinds = [], [], []
        start = time.time()
        for n, case in enumerate(cases, 1):
            for moment in case[way]:
                thoughts = {step: [] for step in standing(moment)}
                laid = r.lay(case, moment, thoughts)
                feats.append(r.hidden_last(laid))
                labels.append(probe_label(moment["kind"]))
                kinds.append(moment["kind"])
            if n % a.every == 0 or n == len(cases):
                print(f"probe features ({Path(samples_path).name}): {n} of {len(cases)} cases ({len(feats)} moments), {time.time() - start:.0f} s", flush=True)
        assert feats, f"probe: no moments extracted from {samples_path}"
        return torch.stack(feats), torch.tensor(labels, dtype=torch.long), kinds

    with (r.merged_strips() if a.merge else contextlib.nullcontext()):
        train_x, train_y, train_k = extract(a.samples, a.screens, a.only, a.limit)
        held = extract(a.held, a.held_screens) if a.held else None
        extra = extract(a.extra, a.extra_screens) if a.extra else None

    keep = train_y >= 0
    assert keep.any(), "probe: no labeled train moments after excluding `no action`"
    tx, ty = train_x[keep], train_y[keep]
    torch.manual_seed(a.seed)
    hidden = tx.shape[1]
    head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(0.2), nn.Linear(hidden, 3))
    counts = torch.bincount(ty, minlength=3).float()
    present = max(1, int((counts > 0).sum().item()))
    weights = torch.where(counts > 0, len(ty) / (present * counts.clamp(min=1)), torch.zeros_like(counts))
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=0.1)
    epochs, batch = 100, 64
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    head.train()
    for _ in range(epochs):
        perm = torch.randperm(len(tx))
        for i in range(0, len(tx), batch):
            idx = perm[i : i + batch]
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(head(tx[idx]), ty[idx], weight=weights).backward()
            opt.step()
        sched.step()
    head.eval()

    report = {"adapter": a.adapter, "way": way, "hidden": hidden, "train": eval_probe(head, train_x, train_y, train_k)}
    if held:
        report["held"] = eval_probe(head, *held)
    if extra:
        report["extra"] = eval_probe(head, *extra)
    save_file({k: v.detach().cpu() for k, v in head.state_dict().items()}, Path(a.out).with_suffix(".safetensors"))
    write_json(a.out, report, indent=2)
    for split in ("train", "held", "extra"):
        if split in report:
            m = report[split]
            q = m["quiet_vs_respond"]
            roc = f"{q['auroc']:.3f}" if q["auroc"] is not None else "-"
            q95 = f"{100 * q['quiet_recall_at_95_respond']:.1f}%" if q["quiet_recall_at_95_respond"] is not None else "-"
            print(f"probe {split}: {m['n']} moments, 3-class acc {100 * m['accuracy']:.1f}%, quiet AUROC {roc}, quiet skip @95% respond {q95}", flush=True)


# ---------------------------------------------------------------- main


WHAT = ["check", "score", "train", "sft", "grpo", "merge-checkpoint", "right", "judge", "loss", "gate", "probe"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=WHAT + ["many"])
    p.add_argument("--model", required=True)
    p.add_argument("--samples", help="what `real export` wrote")
    p.add_argument("--screens", help="the folder with the cases' screens")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="f32", choices=list(DTYPES))
    p.add_argument("--rank", type=int, default=16, help="of the strips on all dense LLM projections")
    p.add_argument("--max-thought", type=int, help="the longest thought, if not the engine's")
    p.add_argument("--jobs", help="many: a file with a list of things to do with the model loaded once")
    p.add_argument("--real", default=str(Path(__file__).parent.parent / "target/release/real"), help="judge: the engine's program")
    p.add_argument("--limit", type=int, default=None, help="only the first so many cases, or lessons")
    p.add_argument("--only", help="score, loss, gate, probe: only cases with this in their name")
    p.add_argument("--every", type=int, default=20, help="how often to say how far it has got")
    p.add_argument("--out")
    p.add_argument("--out-model", help="merge-checkpoint: output directory for permanently merged safetensors checkpoint")
    p.add_argument("--quiet-weight", type=float, default=1.0, help="sft: loss weight multiplier for keep-quiet turns")
    p.add_argument("--no-quiet", action="store_true", help="sft: exclude keep-quiet and still (`<|im_end|>`) moments so silence bias never forms")
    p.add_argument("--preserve-think", action="store_true", help="sft: place `</think>` in prefix (no CE loss on closing thought) so `<think>` stays intact")
    p.add_argument("--think-kl", type=float, default=0.0, help="sft: forward KL weight at open `<think>` against frozen base model")
    p.add_argument("--only-last-axes", help="sft: comma-separated case axes for which only the final step is supervised (skips synthetic setup step 0)")
    p.add_argument("--rollouts", help="grpo: JSON file written by `real rollout`")
    p.add_argument("--init-adapter", help="grpo: optional starting LoRA adapter (KL remains anchored to frozen base model)")
    p.add_argument("--kl-beta", type=float, default=0.04, help="grpo: weight on Schulman k3 KL penalty to frozen base model")
    p.add_argument("--clip-eps", type=float, default=0.2, help="grpo: PPO/GRPO ratio clipping epsilon when old_logprobs are present")
    p.add_argument("--min-std", type=float, default=1e-4, help="grpo: minimum reward std inside a group to avoid zero-variance steps")
    p.add_argument("--values", help="check: the engine's values, written beside the samples")
    p.add_argument("--way", choices=["whole", "squares"], help="score, loss, probe: what the model is shown")
    p.add_argument("--placed", action="store_true", help="score, loss: part of a picture has the values the encoder gives it in the whole picture")
    p.add_argument("--adapter", help="score, loss, probe: trained strips to put on")
    p.add_argument("--merge", action="store_true", help="score, probe: fold strips into base weights (faster, but rounds small deltas in bf16)")
    p.add_argument("--name", help="score: what to call these answers")
    p.add_argument("--thoughts", help="score: answers to take the earlier moments' thoughts from; only the last moment is answered")
    p.add_argument("--last-only", action="store_true", help="score: answer only the last moment of each case")
    p.add_argument("--answers", help="judge, gate: the answers")
    p.add_argument("--against", help="gate: the answers to compare them with")
    p.add_argument("--rule", choices=["landed", "gap", "signal"], help="gate: which rule")
    p.add_argument("--spares", help="many: if this job stops, only the jobs about files that start like this are left out, and the rest goes on")
    p.add_argument("--least", type=float, help="train, gate: stop everything below this many; check: if the engine agrees at this share of the moments fewer than this file does with itself in pieces")
    p.add_argument("--pictures", type=float, help="check: stop if any picture's values are further than this from the engine's, as a share of their size")
    p.add_argument("--teacher", help="train, loss: the teacher's answers, judged")
    p.add_argument("--most-tokens", type=int, default=600, help="train: lessons learned from more tokens than this are left out")
    p.add_argument("--most-seconds", type=float, help="train: stop everything if a lesson takes longer")
    p.add_argument("--largest-first", action="store_true", help="train: the largest lessons first, to find out whether they fit")
    p.add_argument("--falls-by", type=int, help="train: stop everything if after this many lessons the loss is half again above where it began")
    p.add_argument("--most-lost", type=int, default=20, help="train: stop everything if more lessons than this do not fit in memory")
    p.add_argument("--states", action="store_true", help="train: also pull the pupil's states towards the model's own given whole pictures; loss: also measure how far apart they are")
    p.add_argument("--kl", type=float, default=0.0, help="train: weight in [0, 1] on forward KL distillation to whole-picture teacher logits")
    p.add_argument("--state-from", type=float, default=0.0, help="train: fraction of layers skipped before applying JEPA state alignment")
    p.add_argument("--accum", type=int, default=1, help="train: lessons accumulated per optimiser step")
    p.add_argument("--rate", type=float, default=2e-4)
    p.add_argument("--warm", type=int, default=20)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--passes", type=int, default=1, help="train: how many times over the lessons")
    p.add_argument("--at", help="train: keep a copy, and answer the held-out cases, after these many lessons")
    p.add_argument("--held", help="train, probe: the held-out samples")
    p.add_argument("--held-screens")
    p.add_argument("--held-teacher", help="train: the teacher's answers for the held-out samples")
    p.add_argument("--held-cases", type=int, default=40)
    p.add_argument("--held-only", help="train: only held-out cases with this in their name")
    p.add_argument("--extra", help="probe: a second held-out samples file (e.g. zero-shot UI cases)")
    p.add_argument("--extra-screens")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    jobs = json.loads(Path(a.jobs).read_text()) if a.what == "many" else [{"what": a.what}]
    for job in jobs:
        unknown = set(job) - set(vars(a))
        assert not unknown, f"a job has options this program does not know: {unknown}"
        assert job["what"] in WHAT, f"a job asks for {job['what']}"
    # `gone` are the starts of the names of files that will not be there, because the job that was to decide on
    # them or make them stopped and spared the rest.
    reader, began, gone = None, time.time(), []
    for n, job in enumerate(jobs, 1):
        one = argparse.Namespace(**{**vars(a), **job})
        if len(jobs) > 1:
            print(f"--- job {n} of {len(jobs)}: {one.what}{' ' + one.name if one.name else ''}, {(time.time() - began) / 60:.0f} min in", flush=True)
        if any(isinstance(v, str) and v.startswith(g) for v in job.values() for g in gone):
            print("left out", flush=True)
            continue
        try:
            if one.what in ("right", "judge", "gate", "merge-checkpoint"):
                {"right": right, "judge": judge, "gate": gate, "merge-checkpoint": merge_checkpoint}[one.what](one)
            else:
                reader = reader or Reader(a)
                {"check": check, "score": score, "train": train, "sft": sft, "grpo": grpo, "loss": loss, "probe": probe}[one.what](reader, one)
        except SystemExit as stop:
            if not one.spares:
                raise
            gone.append(one.spares)
            print(f"{stop}\nEverything about {one.spares} is left out, and the rest goes on.", flush=True)


if __name__ == "__main__":
    main()
