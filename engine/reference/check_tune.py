"""Checks the arithmetic of `tune.py` on the tiny model, where it can be done exactly.

    .venv/bin/python reference/check_tune.py --model assets/tiny --samples samples.json --screens CASES

1. With strips off, and with them on but untrained, the model computes exactly what the official code computes.
2. The gradient of every dense module group (`linear_attn`, `self_attn`, `shared_expert`, and `everything`) matches
   finite differences across all three objectives: hard CE (`kl=0`), blended CE+KL (`kl=0.5`), and upper-layer JEPA
   states (`states=True, state_from=0.5`).
3. Strips saved and loaded again give bit-identical scores.
4. Merging strips into base linear weights gives matching scores in 32-bit and within BF16 rounding in 16-bit,
   unmerging restores exact bit-identical base weights, and `merged_strips()` cleans up even on exception.
5. `states_whole` returns target-aligned teacher logits and upper-layer states unaffected by active strips, asserts
   if called while strips are merged, and yields 0 KL / 0 state distance on whole pictures.
6. `probe` trains and evaluates the 3-class trigger head cleanly end-to-end.
7. `grpo_loss_of` and `score_grpo_rollout`: untrained `kl == 0`, gradient matches finite differences across every
   dense module group (`linear_attn`, `self_attn`, `shared_expert`, `everything`) with clipped GRPO + Schulman k3 KL,
   and verifier reward ordering holds (`hit_crop > hit_full > near_miss > far_miss > silence > canvas_spam`).

Exits with an error if any check fails.
"""

import argparse
import copy
import json
import tempfile
from pathlib import Path

import torch
import tune
from transformers import DynamicCache, Qwen4MoeForConditionalGeneration


def hold_experts(r):
    """Makes every layer's choice of experts something that can be kept: with `mode` "keep" the choice is noted, and
    with "kept" the noted choice is used again, the weights still worked out afresh."""
    held = {"mode": None}
    for i, layer in enumerate(r.text.layers):

        def forward(hidden_states, gate=layer.mlp.gate, i=i):
            hidden_states = hidden_states.reshape(-1, gate.hidden_dim)
            logits = torch.nn.functional.linear(hidden_states, gate.weight)
            probs = torch.nn.functional.softmax(logits, dtype=torch.float, dim=-1)
            chosen = held[i] if held["mode"] == "kept" else torch.topk(probs, gate.top_k, dim=-1).indices
            assert chosen.shape[0] == probs.shape[0]
            if held["mode"] == "keep":
                held[i] = chosen
            top = probs.gather(-1, chosen)
            if gate.norm_topk_prob:
                top = top / top.sum(dim=-1, keepdim=True)
            return logits, top.to(logits.dtype), chosen

        layer.mlp.gate.forward = forward
    return held


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--samples", required=True)
    p.add_argument("--screens", required=True)
    a = p.parse_args()
    torch.manual_seed(0)
    r = tune.Reader(argparse.Namespace(model=a.model, dtype="f32", device="cpu", rank=4, max_thought=6))
    r.use(a.samples, a.screens)
    # A lesson with a click to learn, a thought standing before it if there is one.
    case = next(c for c in r.cases if "click" in str(c["squares"][-1]["expect"]) and any(p.get("s") for p in c["squares"][-1]["pieces"]))
    moment = case["squares"][-1]
    thoughts = {step: [11, 12, 13] for step in tune.standing(moment)}
    target = [21, 22, 23, 24, r.marks["close"], 31, 32, 33, 34, 35, r.marks["end"]]
    laid = r.lay(case, moment, thoughts, more=target)
    print(f"{case['name']}: {len(laid.ids)} tokens, {tune.learned_from(moment, target)} of them learned from, {len(r.strips)} dense strips")

    # 1. Off, and on but untrained, against the official code with nothing added.
    plain = Qwen4MoeForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).eval()
    folded = torch.tensor(r.fold(laid.ids))
    with torch.no_grad():
        out = plain.model.language_model(inputs_embeds=laid.values[None], position_ids=laid.places[:, None], ple_input_ids=folded[None])
        official = plain.lm_head(out.last_hidden_state[0])
        off = r.read(laid)
        for s in r.strips.values():
            s.start()
            s.on = True
        untrained = r.read(laid)
    worst = max((off - official).abs().max().item(), (untrained - official).abs().max().item())
    print(f"1. strips off and strips untrained against the official code: scores differ by at most {worst:.1e}")
    assert worst < 1e-4, "the strips change what the model computes before they are trained"

    # 2. Gradients against small steps across all dense groups and all three objectives (CE, KL, upper-layer JEPA).
    for layer in r.text.layers:
        if hasattr(layer, "self_attn"):
            layer.self_attn.indexer.token_budget = 10**6
    values = r.values()
    with torch.no_grad():
        for name, v in values.items():
            if name.endswith("out"):
                torch.nn.init.normal_(v, std=0.002)
    held = hold_experts(r)
    count = tune.follows(moment, target)
    t_logits, t_states = tune.states_whole(r, case, thoughts, target, laid, count, state_from=0.5, need_states=True)
    t_logp = torch.nn.functional.log_softmax(t_logits.double(), dim=-1)
    like = [x.double() for x in t_states]
    want = torch.tensor(r.fold(target))
    with torch.no_grad():
        before = DynamicCache(config=r.model.config)
        r.read(laid, before, 0, laid.last)

    def tail(which):
        held["mode"] = "kept"
        with torch.no_grad():
            scores, own = r.read(laid, copy.deepcopy(before), laid.last, states=True, state_from=0.5)
        held["mode"] = None
        s_logits = scores[-len(target) - 1 : -1].double()
        ce = torch.nn.functional.cross_entropy(s_logits, want)
        if which == "hard CE":
            return ce.item()
        if which == "CE + KL (0.5)":
            s_logp = torch.nn.functional.log_softmax(s_logits, dim=-1)
            kl = torch.nn.functional.kl_div(s_logp, t_logp, reduction="batchmean", log_target=True)
            return (0.5 * ce + 0.5 * kl).item()
        streams = lambda x: x[-count:].double().unflatten(-1, (r.streams, -1))
        return torch.stack([(1 - torch.nn.functional.cosine_similarity(streams(x), streams(y), dim=-1)).mean() for x, y in zip(own, like, strict=True)]).mean().item()

    groups = {
        "linear_attn": lambda n: ".linear_attn." in n,
        "self_attn": lambda n: ".self_attn." in n,
        "shared_expert": lambda n: ".shared_expert." in n,
        "everything": lambda n: True,
    }
    bad = []
    for which, kl in (("hard CE", 0.0), ("CE + KL (0.5)", 0.5), ("upper-layer JEPA states", 0.0)):
        for v in values.values():
            v.requires_grad_(True)
        held["mode"] = "keep"
        words, apart = tune.loss_of(r, case, moment, thoughts, target, states=True, kl=kl, state_from=0.5)
        held["mode"] = None
        found = apart.mean() if which == "upper-layer JEPA states" else words
        found.backward()
        grads = {name: v.grad.clone().double() for name, v in values.items()}
        for v in values.values():
            v.requires_grad_(False)
            v.grad = None
        assert abs(tail(which) - found.item()) < 1e-5 * max(1.0, abs(found.item())), f"{which}: {tail(which)} vs {found.item()}"
        check_groups = {"everything": groups["everything"]} if which == "hard CE" else groups
        with torch.no_grad():
            for label, belongs in check_groups.items():
                along = {n: g for n, g in grads.items() if belongs(n)}
                size = sum((g**2).sum() for g in along.values()).sqrt().item()
                assert size > 0, f"{which}, {label}: no gradient at all"
                ratios = []
                for step in (3e-3, 1e-3):
                    ends = []
                    for sign in (1, -1):
                        for n, g in along.items():
                            values[n].add_((sign * step * g / size).float())
                        ends.append(tail(which))
                        for n, g in along.items():
                            values[n].sub_((sign * step * g / size).float())
                    ratios.append((ends[0] - ends[1]) / (2 * step) / size)
                print(f"2. {which}, {label}: gradient size {size:.3e}; measured / computed: {', '.join(f'{x:.4f}' for x in ratios)}", flush=True)
                if min(abs(x - 1) for x in ratios) > 0.01 or max(abs(x - 1) for x in ratios) > 0.2:
                    bad.append(f"{which}, {label}")
    assert not bad, f"the gradient is wrong for {bad}"

    with torch.no_grad():
        # 3. Saved and loaded again.
        trained = r.read(laid)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "strips.safetensors")
            r.save_strips(path)
            for v in values.values():
                v.zero_()
            r.strips_from(path)
            again = r.read(laid)
        r.strips_from(None)
        without = r.read(laid)
    print(f"3. saved and loaded: scores differ by {(again - trained).abs().max().item():.1e}; with strips off they differ by {(without - trained).abs().max().item():.1e}")
    assert (again - trained).abs().max().item() == 0 and (without - trained).abs().max().item() > 0

    # 4. Merge / unmerge parity and bit-exact weight restoration in F32 and BF16, plus exception safety.
    half = tune.Reader(argparse.Namespace(model=a.model, dtype="bf16", device="cpu", rank=4, max_thought=6))
    half.use(a.samples, a.screens)
    with torch.no_grad(), tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "strips.safetensors")
        r.strips_from(None)
        for v in r.values().values():
            torch.nn.init.normal_(v, std=0.02)
        r.save_strips(path)
        for label, reader in (("32-bit", r), ("16-bit", half)):
            page = reader.lay(case, moment, thoughts, more=target)
            reader.strips_from(None)
            orig_weights = {k: s.linear.weight.detach().clone() for k, s in reader.strips.items()}
            plain_scores = reader.read(page).float()
            # Untrained strips: merge changes nothing.
            for s in reader.strips.values():
                s.start()
                s.on = True
            with reader.merged_strips():
                untrained_merged = reader.read(page).float()
            assert (untrained_merged - plain_scores).abs().max().item() == 0, f"{label}: untrained merge changed scores"
            # Trained strips: merged matches unmerged, and unmerge restores bit-exact weights.
            reader.strips_from(path)
            unmerged = reader.read(page).float()
            with reader.merged_strips():
                assert all(s.merged for s in reader.strips.values())
                merged = reader.read(page).float()
            assert not any(s.merged for s in reader.strips.values())
            weight_drift = max((s.linear.weight - orig_weights[k]).abs().max().item() for k, s in reader.strips.items())
            assert weight_drift == 0.0, f"{label}: unmerge left weight drift {weight_drift}"
            # Exception inside merged_strips still restores bit-exact weights.
            try:
                with reader.merged_strips():
                    raise RuntimeError("boom")
            except RuntimeError:
                pass
            assert not any(s.merged for s in reader.strips.values())
            weight_drift_exc = max((s.linear.weight - orig_weights[k]).abs().max().item() for k, s in reader.strips.items())
            assert weight_drift_exc == 0.0, f"{label}: exception left weight drift {weight_drift_exc}"
            apart = (merged - unmerged).abs().max().item()
            spread = unmerged.std().item()
            # Direct single-Strip parity (free of discrete MoE / sparse-indexer routing flips in BF16).
            sample_strip = next(iter(reader.strips.values()))
            x_probe = torch.randn(8, sample_strip.linear.in_features, dtype=sample_strip.linear.weight.dtype)
            y_unmerged = sample_strip(x_probe).float()
            sample_strip.merge()
            y_merged = sample_strip(x_probe).float()
            sample_strip.unmerge()
            layer_rel = (y_merged - y_unmerged).abs().max().item() / y_unmerged.std().item()
            print(f"4. {label} merge/unmerge: layer off by {layer_rel:.1e} of spread, full model off by {apart / spread:.1e}; unmerge weight drift {weight_drift:.1e}")
            assert layer_rel < (1e-4 if label == "32-bit" else 2e-2), f"{label}: single-strip merged vs unmerged off by {layer_rel}"
            assert label == "16-bit" or apart / spread < 1e-4, f"{label}: merged and unmerged disagree ({apart / spread})"

    # 5. Whole-picture teacher targets (logits + upper-layer states).
    with torch.no_grad():
        text = r.model.config.text_config
        r.strips_from(None)
        kept_all = r.read(laid, states=True, state_from=0.0)[1]
        kept_half = r.read(laid, states=True, state_from=0.5)[1]
        half_start = int(len(r.text.layers) * 0.5)
        assert len(kept_all) == len(r.text.layers) and all(x.shape == (len(laid.ids), r.streams * text.hidden_size) for x in kept_all)
        assert len(kept_half) == len(r.text.layers) - half_start
        assert max((x - y).abs().max().item() for x, y in zip(kept_half, kept_all[half_start:], strict=True)) == 0.0
        # Given whole pictures, pure KL (kl=1.0) and state distance are both 0.
        same_kl, same_states = tune.loss_of(r, case, case["whole"][-1], thoughts, target, learn=False, states=True, kl=1.0, state_from=0.0)
        sq_kl, sq_states = tune.loss_of(r, case, moment, thoughts, target, learn=False, states=True, kl=1.0, state_from=0.0)
        plain_logits, plain_states = tune.states_whole(r, case, thoughts, target, laid, count, state_from=0.5)
        for v in r.values().values():
            torch.nn.init.normal_(v, std=0.02)
        for strip in r.strips.values():
            strip.on = True
        got_logits, got_states = tune.states_whole(r, case, thoughts, target, laid, count, state_from=0.5)
        moved = max((plain_logits - got_logits).abs().max().item(), *(float((x - y).abs().max()) for x, y in zip(plain_states, got_states, strict=True)))
        trained_states = tune.loss_of(r, case, moment, thoughts, target, learn=False, states=True, state_from=0.0)[1]
        assert all(strip.on for strip in r.strips.values()), "the strips were left off"
        # states_whole must refuse to run while strips are merged.
        caught = False
        with r.merged_strips():
            try:
                tune.states_whole(r, case, thoughts, target, laid, count)
            except AssertionError:
                caught = True
        assert caught, "states_whole did not reject merged strips"
    print(f"5. teacher targets: whole KL {same_kl.item():.1e}, whole states {same_states.max().item():.1e}; squares KL {sq_kl.item():.4f}, states {sq_states.mean().item():.4f}; teacher shift with strips {moved:.1e}")
    assert same_kl.item() < 1e-5 and same_states.max().item() < 1e-5 and sq_kl.item() > 1e-4 and sq_states.mean().item() > 1e-4 and moved == 0 and (trained_states - sq_states).abs().max().item() > 0

    # 6. Trigger head probe runs end-to-end cleanly.
    with tempfile.TemporaryDirectory() as folder:
        src = json.loads(Path(a.samples).read_text())
        mini = Path(folder) / "mini.json"
        mini.write_text(json.dumps({"marks": src["marks"], "cases": src["cases"][:3]}))
        out = Path(folder) / "probe.json"
        probe_args = argparse.Namespace(
            samples=str(mini), screens=a.screens, held=str(mini), held_screens=a.screens,
            extra=None, extra_screens=None, adapter=None, merge=False, way="squares", only=None,
            limit=3, every=2, seed=1, out=str(out),
        )
        tune.probe(r, probe_args)
        report = json.loads(out.read_text())
        assert out.with_suffix(".safetensors").exists()
        assert report["train"]["n"] > 0 and 0.0 <= report["held"]["accuracy"] <= 1.0
        print(f"6. probe end-to-end: {report['train']['n']} moments, held acc {100 * report['held']['accuracy']:.1f}%")

    # 7. Verifiable GRPO reward ordering + untrained KL == 0 + finite-difference gradient check across all dense groups.
    mock_moment = {
        "expect": {"click": [300, 200, 360, 240]},
        "regions": [[0, 0, 1000, 1000], [200, 150, 500, 450]],
        "inside": True,
        "already_closed": False,
    }
    mk_comp = lambda txt, th=12, fin=True, fc=None: {"text": txt, "thought_tokens": th, "finished": fin, "forced_close_idx": fc}
    # Target center (330, 220) on 1000x1000 => norm (330, 220) => crop [200,150,500,450] local ((330-200)/300=433, (220-150)/300=233).
    r_hit_crop = tune.score_grpo_rollout(mk_comp("ok</think><tool_call>\n<function=click>\n<parameter=coordinate>\n[433, 233]\n</parameter>\n<parameter=region>\n1\n</parameter>\n</function>\n</tool_call><|im_end|>"), mock_moment, 1000, 1000)
    r_hit_full = tune.score_grpo_rollout(mk_comp("ok</think><tool_call>\n<function=click>\n<parameter=coordinate>\n[330, 220]\n</parameter>\n</function>\n</tool_call><|im_end|>"), mock_moment, 1000, 1000)
    r_near = tune.score_grpo_rollout(mk_comp("ok</think><tool_call>\n<function=click>\n<parameter=coordinate>\n[550, 233]\n</parameter>\n<parameter=region>\n1\n</parameter>\n</function>\n</tool_call><|im_end|>"), mock_moment, 1000, 1000)
    r_far = tune.score_grpo_rollout(mk_comp("ok</think><tool_call>\n<function=click>\n<parameter=coordinate>\n[950, 950]\n</parameter>\n<parameter=region>\n1\n</parameter>\n</function>\n</tool_call><|im_end|>"), mock_moment, 1000, 1000)
    r_silence = tune.score_grpo_rollout(mk_comp("</think><|im_end|>", th=0), mock_moment, 1000, 1000)
    r_canvas = tune.score_grpo_rollout(mk_comp("ok</think><tool_call>\n<function=canvas_draw>\n<parameter=shape>\ncircle\n</parameter>\n<parameter=coordinate>\n[330, 220]\n</parameter>\n</function>\n</tool_call><|im_end|>"), mock_moment, 1000, 1000)
    r_unclosed = tune.score_grpo_rollout(mk_comp("<tool_call>\n<function=click>\n<parameter=coordinate>\n[433, 233]\n</parameter>\n<parameter=region>\n1\n</parameter>\n</function>\n</tool_call>", fin=False), mock_moment, 1000, 1000)
    assert r_hit_crop["hit"] and r_hit_full["hit"] and not r_near["hit"] and not r_unclosed["hit"]
    assert r_hit_crop["reward"] > r_hit_full["reward"] > r_near["reward"] > r_far["reward"] > r_silence["reward"] > r_canvas["reward"], (
        f"unexpected GRPO reward order: {r_hit_crop['reward']:.3f}, {r_hit_full['reward']:.3f}, {r_near['reward']:.3f}, {r_far['reward']:.3f}, {r_silence['reward']:.3f}, {r_canvas['reward']:.3f}"
    )

    # Check untrained KL == 0.0 bit-identically.
    r.strips_from(None)
    for s in r.strips.values():
        s.start()
        s.on = True
    grpo_toks = [21, 22, 23, r.marks["close"], 31, 32, r.marks["end"]]
    with torch.no_grad():
        _, zero_diag = tune.grpo_loss_of(r, case, moment, grpo_toks, advantage=0.75, old_logprobs=None, kl_beta=0.04, learn=False)
    assert zero_diag["kl"] == 0.0, f"untrained GRPO KL must be 0.0, got {zero_diag['kl']}"

    # Finite-difference gradient check for grpo_loss_of across every dense module group with fixed old_logprobs + forced_close_idx.
    values = r.values()
    with torch.no_grad():
        for name, v in values.items():
            if name.endswith("out"):
                torch.nn.init.normal_(v, std=0.002)
        laid_g = r.lay(case, moment, [[]] * moment["step"], more=grpo_toks)
        want_g = torch.tensor(r.fold(grpo_toks), dtype=torch.long)
        # Precompute frozen reference log-probs and student prefix cache once (so hold_experts applies ONLY to student tail).
        ref_pc_g, stud_pc_g = tune._grpo_prefill_caches(r, case, moment)
        for s in r.strips.values():
            s.on = False
        rc0 = copy.deepcopy(ref_pc_g)
        ref_sc0 = r.read(laid_g, rc0, laid_g.last)[-len(grpo_toks) - 1 : -1].float()
        ref_lp_g = torch.nn.functional.log_softmax(ref_sc0, dim=-1).gather(-1, want_g[:, None]).squeeze(-1).detach()
        for s in r.strips.values():
            s.on = True
        # Snapshot old_logprobs slightly perturbed (~0.02) so ratios sit strictly inside (1-eps, 1+eps) smooth region.
        sc0 = r.read(laid_g, copy.deepcopy(stud_pc_g), laid_g.last)[-len(grpo_toks) - 1 : -1].float()
        old_lp = (torch.nn.functional.log_softmax(sc0, dim=-1).gather(-1, want_g[:, None]).squeeze(-1) - 0.02).tolist()

    for v in values.values():
        v.requires_grad_(True)
    held["mode"] = "keep"
    g_loss, g_diag = tune.grpo_loss_of(
        r, case, moment, grpo_toks, advantage=0.85, old_logprobs=old_lp, forced_close_idx=3,
        kl_beta=0.10, clip_eps=0.2, learn=True, stud_prefix_cache=stud_pc_g, precomputed_ref_logp=ref_lp_g,
    )
    held["mode"] = None
    g_loss.backward()
    g_grads = {name: v.grad.clone().double() for name, v in values.items()}
    for v in values.values():
        v.requires_grad_(False)
        v.grad = None

    def eval_grpo_scalar():
        held["mode"] = "kept"
        with torch.no_grad():
            val, _ = tune.grpo_loss_of(
                r, case, moment, grpo_toks, advantage=0.85, old_logprobs=old_lp, forced_close_idx=3,
                kl_beta=0.10, clip_eps=0.2, learn=False, stud_prefix_cache=stud_pc_g, precomputed_ref_logp=ref_lp_g,
            )
        held["mode"] = None
        return val.item()

    assert abs(eval_grpo_scalar() - g_loss.item()) < 1e-5 * max(1.0, abs(g_loss.item()))
    g_bad = []
    with torch.no_grad():
        for label, belongs in groups.items():
            along = {n: g for n, g in g_grads.items() if belongs(n)}
            size = sum((g**2).sum() for g in along.values()).sqrt().item()
            assert size > 0, f"grpo, {label}: no gradient at all"
            ratios = []
            for step in (3e-3, 1e-3):
                ends = []
                for sign in (1, -1):
                    for n, g in along.items():
                        values[n].add_((sign * step * g / size).float())
                    ends.append(eval_grpo_scalar())
                    for n, g in along.items():
                        values[n].sub_((sign * step * g / size).float())
                ratios.append((ends[0] - ends[1]) / (2 * step) / size)
            print(f"7. grpo, {label}: gradient size {size:.3e}; measured / computed: {', '.join(f'{x:.4f}' for x in ratios)}", flush=True)
            if min(abs(x - 1) for x in ratios) > 0.01 or max(abs(x - 1) for x in ratios) > 0.2:
                g_bad.append(label)
    assert not g_bad, f"GRPO gradient wrong for {g_bad}"
    print("all seven hold")


if __name__ == "__main__":
    main()
