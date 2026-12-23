//! Phase 2 CUDA kernel parity tests.
//! On CPU/Metal builds this verifies the reference paths; under `--features cuda` on an NVIDIA GPU it compares
//! every custom CUDA kernel directly against `CandleOps` / `forward_candle` in both F32 and BF16.

mod common;

#[cfg(feature = "cuda")]
mod gpu {
    use candle_core::{DType, Device, Tensor};
    use engine::nn::rms;

    fn candle_rmsnorm(x: &Tensor, scale: &Tensor, groups: usize, eps: f64) -> Tensor {
        let dtype = x.dtype();
        let wide = x.to_dtype(DType::F32).unwrap();
        let y = if groups == 1 {
            rms(&wide, eps).unwrap()
        } else {
            let full = wide.dims().to_vec();
            let size = full[full.len() - 1] / groups;
            rms(&wide.reshape(((), groups, size)).unwrap(), eps).unwrap().reshape(full).unwrap()
        };
        y.broadcast_mul(scale).unwrap().to_dtype(dtype).unwrap()
    }

    #[test]
    fn rmsnorm_cuda_matches_candle_f32_and_bf16() {
        let dev = Device::new_cuda(0).expect("CUDA device 0 required for --features cuda tests");
        let shapes: &[(&[usize], usize)] = &[
            (&[1, 1], 1),
            (&[3, 15], 1),
            (&[4, 16], 1),
            (&[2, 64], 4),
            (&[7, 128], 1),
            (&[1, 8192], 4),
            (&[17, 16, 256], 1),
            (&[65, 4, 2048], 4),
        ];

        for &(dims, groups) in shapes {
            let wide = *dims.last().unwrap();
            let n: usize = dims.iter().product();
            let x_vals: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37 - 1.2).sin() * 2.5).collect();
            let s_vals: Vec<f32> = (0..wide).map(|i| 1.0 + ((i as f32) * 0.13).cos() * 0.25).collect();
            let scale = Tensor::from_vec(s_vals, (wide,), &dev).unwrap();

            for (dtype, tol) in [(DType::F32, 1e-5_f32), (DType::BF16, 1.5e-2_f32)] {
                let x = Tensor::from_vec(x_vals.clone(), dims, &dev).unwrap().to_dtype(dtype).unwrap();
                let got = engine::cuda::rmsnorm(&x, &scale, groups, 1e-6).unwrap();
                let want = candle_rmsnorm(&x, &scale, groups, 1e-6);
                let (worst, rel) = super::common::gap(&got, &want);
                assert!(
                    rel < tol,
                    "rmsnorm mismatch for dims={dims:?} groups={groups} dtype={dtype:?}: worst={worst:.2e} rel={rel:.2e}"
                );
            }
        }

        // Verify narrowed view with non-zero start_offset works without corruption.
        let base = Tensor::from_vec((0..6 * 64).map(|i| (i as f32 * 0.11).sin()).collect::<Vec<_>>(), (6, 64), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let sliced = base.narrow(0, 2, 3).unwrap();
        let scale = Tensor::from_vec((0..64).map(|i| 1.0 + (i as f32) * 0.01).collect::<Vec<_>>(), (64,), &dev).unwrap();
        let got = engine::cuda::rmsnorm(&sliced, &scale, 4, 1e-6).unwrap();
        let want = candle_rmsnorm(&sliced, &scale, 4, 1e-6);
        let (worst, rel) = super::common::gap(&got, &want);
        assert!(rel < 5e-3, "narrowed rmsnorm mismatch: worst={worst:.2e} rel={rel:.2e}");
    }

    #[test]
    fn vit_cuda_kernels_match_candle_f32_and_bf16() {
        use candle_core::D;
        use engine::nn::{rms, rotate_half, softmax_last};

        let dev = Device::new_cuda(0).expect("CUDA device 0 required for --features cuda tests");

        // 1. LayerNorm parity (tiny D=32, odd D=37, Qwen4 ViT D=1152).
        for &(rows, cols) in &[(1usize, 1usize), (4, 32), (7, 37), (65, 1152)] {
            let x_v: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.23 - 0.8).sin() * 3.0 + 10.0).collect();
            let s_v: Vec<f32> = (0..cols).map(|i| 0.9 + ((i as f32) * 0.17).cos() * 0.2).collect();
            let b_v: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.31).sin() * 0.5).collect();
            let scale = Tensor::from_vec(s_v, (cols,), &dev).unwrap();
            let shift = Tensor::from_vec(b_v, (cols,), &dev).unwrap();

            for (dtype, tol) in [(DType::F32, 1e-5_f32), (DType::BF16, 1e-2_f32)] {
                let x = Tensor::from_vec(x_v.clone(), (rows, cols), &dev).unwrap().to_dtype(dtype).unwrap();
                let got = engine::cuda::layernorm(&x, &scale, &shift, 1e-6).unwrap();
                let wide = x.to_dtype(DType::F32).unwrap();
                let wide = wide.broadcast_sub(&wide.mean_keepdim(D::Minus1).unwrap()).unwrap();
                let want = rms(&wide, 1e-6).unwrap().broadcast_mul(&scale).unwrap().broadcast_add(&shift).unwrap().to_dtype(dtype).unwrap();
                let (worst, rel) = super::common::gap(&got, &want);
                assert!(rel < tol, "layernorm ({rows},{cols}) {dtype:?}: worst={worst:.2e} rel={rel:.2e}");
            }
        }

        // 2. QKV RoPE split + in-place scaled softmax + heads_to_tokens parity
        //    (tiny, Qwen4 head_dim=72, multi-warp odd N=257, and vec8-aligned N=512).
        for &(n, heads, dim) in &[(4usize, 2usize, 16usize), (17, 16, 72), (257, 4, 72), (512, 4, 72)] {
            let qkv_v: Vec<f32> = (0..n * 3 * heads * dim).map(|i| ((i as f32) * 0.19).sin() * 0.5 + 0.25).collect();
            let cos_v: Vec<f32> = (0..n * dim).map(|i| ((i as f32) * 0.07).cos()).collect();
            let sin_v: Vec<f32> = (0..n * dim).map(|i| ((i as f32) * 0.07).sin()).collect();
            let cos = Tensor::from_vec(cos_v, (n, 1, dim), &dev).unwrap();
            let sin = Tensor::from_vec(sin_v, (n, 1, dim), &dev).unwrap();
            let attn_scale = (dim as f64).powf(-0.5);

            // Exact FP32 reference for both F32 and BF16 accuracy checks (avoids Candle's extra BF16 pre-softmax rounding).
            let qkv_f32 = Tensor::from_vec(qkv_v.clone(), (n, 3 * heads * dim), &dev).unwrap();
            let qkv_r = qkv_f32.reshape((n, 3, heads, dim)).unwrap();
            let part = |i: usize| qkv_r.narrow(1, i, 1).unwrap().squeeze(1).unwrap().contiguous().unwrap();
            let turn = |t: Tensor| {
                let t = (t.broadcast_mul(&cos).unwrap() + rotate_half(&t).unwrap().broadcast_mul(&sin).unwrap()).unwrap();
                t.transpose(0, 1).unwrap().contiguous().unwrap()
            };
            let (rq, rk, rv) = (turn(part(0)), turn(part(1)), part(2).transpose(0, 1).unwrap().contiguous().unwrap());
            let ys: Vec<Tensor> = (0..heads)
                .map(|h| {
                    let rw = (rq.get(h).unwrap().matmul(&rk.get(h).unwrap().t().unwrap().contiguous().unwrap()).unwrap() * attn_scale).unwrap();
                    softmax_last(&rw).unwrap().matmul(&rv.get(h).unwrap()).unwrap()
                })
                .collect();
            let want_f32 = Tensor::cat(&ys, 1).unwrap();

            for (dtype, tol) in [(DType::F32, 1e-5_f32), (DType::BF16, 2.5e-2_f32)] {
                let qkv = qkv_f32.to_dtype(dtype).unwrap();
                let (q, k, v) = engine::cuda::vit_qkv_rope_split(&qkv, &cos, &sin, heads, dim).unwrap();
                let w = q.matmul(&k.transpose(1, 2).unwrap()).unwrap();
                engine::cuda::softmax_scale_inplace(&w, attn_scale).unwrap();
                let y = w.matmul(&v).unwrap();
                let got = engine::cuda::vit_heads_to_tokens(&y).unwrap();

                // Also test chunked-head attention path (`narrow` with non-zero start_offset) when heads >= 4.
                if heads >= 4 {
                    let mut parts = Vec::new();
                    for h0 in (0..heads).step_by(2) {
                        let len = (heads - h0).min(2);
                        let (qh, kh, vh) = (q.narrow(0, h0, len).unwrap(), k.narrow(0, h0, len).unwrap(), v.narrow(0, h0, len).unwrap());
                        let wh = qh.matmul(&kh.transpose(1, 2).unwrap()).unwrap();
                        engine::cuda::softmax_scale_inplace(&wh, attn_scale).unwrap();
                        parts.push(wh.matmul(&vh).unwrap());
                    }
                    let y_chunked = Tensor::cat(&parts, 0).unwrap();
                    let got_chunked = engine::cuda::vit_heads_to_tokens(&y_chunked).unwrap();
                    let (cw, cr) = super::common::gap(&got_chunked, &got);
                    assert!(cr < 1e-5, "chunked vit attn mismatch ({n},{heads},{dim}) {dtype:?}: worst={cw:.2e} rel={cr:.2e}");
                }

                let (worst, rel) = super::common::gap(&got, &want_f32);
                assert!(rel < tol, "vit attn ({n},{heads},{dim}) {dtype:?}: worst={worst:.2e} rel={rel:.2e}");
            }
        }

        // 3. Narrowed-view (start_offset > 0) checks for layernorm & softmax_scale_inplace, plus all-negative & all--inf rows.
        let ln_base = Tensor::from_vec((0..6 * 72).map(|i| (i as f32 * 0.17).sin()).collect::<Vec<_>>(), (6, 72), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let ln_view = ln_base.narrow(0, 2, 3).unwrap();
        let ln_s = Tensor::ones((72,), DType::F32, &dev).unwrap();
        let ln_b = Tensor::zeros((72,), DType::F32, &dev).unwrap();
        let ln_got = engine::cuda::layernorm(&ln_view, &ln_s, &ln_b, 1e-6).unwrap();
        let ln_w = ln_view.to_dtype(DType::F32).unwrap();
        let ln_w = ln_w.broadcast_sub(&ln_w.mean_keepdim(D::Minus1).unwrap()).unwrap();
        let ln_want = rms(&ln_w, 1e-6).unwrap().to_dtype(DType::BF16).unwrap();
        let (lw, lr) = super::common::gap(&ln_got, &ln_want);
        assert!(lr < 1e-2, "narrowed layernorm mismatch: worst={lw:.2e} rel={lr:.2e}");

        let neg = Tensor::from_vec(vec![-10.0f32, -12.0, -9.5, -15.0], (1, 4), &dev).unwrap();
        let want = softmax_last(&(&neg * 0.5).unwrap()).unwrap();
        engine::cuda::softmax_scale_inplace(&neg, 0.5).unwrap();
        let (worst, rel) = super::common::gap(&neg, &want);
        assert!(rel < 1e-5, "all-negative softmax mismatch: worst={worst:.2e} rel={rel:.2e}");

        let all_inf = Tensor::from_vec(vec![f32::NEG_INFINITY; 4], (1, 4), &dev).unwrap();
        engine::cuda::softmax_scale_inplace(&all_inf, 1.0).unwrap();
        let vals = all_inf.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(vals.iter().all(|&v| v == 0.0), "all--inf softmax should emit 0.0, got {vals:?}");
    }

    #[test]
    fn moe_cuda_matches_candle_decode_and_prefill() {
        use candle_core::D;
        use engine::nn::{sigmoid, softmax_last};
        use engine::ops::{CandleOps, Experts, Ops};

        let dev = Device::new_cuda(0).expect("CUDA device 0 required for --features cuda tests");

        // Test both tiny-model geometry (E=8, K=3, H=64, I=32) and Qwen4 geometry (E=256, K=8, H=2048, I=512; smaller H/I for fast F32).
        let configs: &[(usize, usize, usize, usize, &[usize])] = &[
            (8, 3, 64, 32, &[1, 2, 4, 17, 65]),
            (32, 8, 128, 64, &[1, 3, 16, 65]),
            (256, 8, 256, 64, &[1, 5, 33]),
        ];

        for &(e, k, h, i, tok_counts) in configs {
            let gu_v: Vec<f32> = (0..e * 2 * i * h).map(|idx| ((idx as f32) * 0.071).sin() * 0.15).collect();
            let dn_v: Vec<f32> = (0..e * h * i).map(|idx| ((idx as f32) * 0.053).cos() * 0.15).collect();
            let sgu_v: Vec<f32> = (0..2 * i * h).map(|idx| ((idx as f32) * 0.097).sin() * 0.15).collect();
            let sdn_v: Vec<f32> = (0..h * i).map(|idx| ((idx as f32) * 0.061).cos() * 0.15).collect();

            for (dtype, tol) in [(DType::F32, 1e-4_f32), (DType::BF16, 6.0e-2_f32)] {
                let gate_up = Tensor::from_vec(gu_v.clone(), (e, 2 * i, h), &dev).unwrap().to_dtype(dtype).unwrap();
                let down = Tensor::from_vec(dn_v.clone(), (e, h, i), &dev).unwrap().to_dtype(dtype).unwrap();
                let sgu = Tensor::from_vec(sgu_v.clone(), (2 * i, h), &dev).unwrap().to_dtype(dtype).unwrap();
                let sdn = Tensor::from_vec(sdn_v.clone(), (h, i), &dev).unwrap().to_dtype(dtype).unwrap();
                let experts = Experts { gate_up: gate_up.clone(), down: down.clone() };

                for &t in tok_counts {
                    let x_v: Vec<f32> = (0..t * h).map(|idx| ((idx as f32) * 0.13).sin() * 0.8 + 0.1).collect();
                    let l_v: Vec<f32> = (0..t * e).map(|idx| ((idx as f32) * 0.29).sin() * 2.0).collect();
                    let x = Tensor::from_vec(x_v, (t, h), &dev).unwrap().to_dtype(dtype).unwrap();
                    let logits = Tensor::from_vec(l_v, (t, e), &dev).unwrap();
                    let probs = softmax_last(&logits).unwrap();

                    let got = engine::cuda::moe_experts(&x, &probs, &gate_up, &down, k).unwrap();
                    let want = CandleOps.experts(&x, &probs, &experts, k).unwrap();
                    let (worst, rel) = super::common::gap(&got, &want);
                    assert!(
                        rel < tol,
                        "moe_experts (E={e},K={k},H={h},I={i},T={t},{dtype:?}): worst={worst:.2e} rel={rel:.2e}"
                    );

                    // Bitwise determinism check across repeated prefill runs (no non-deterministic atomicAdd!).
                    if t > 1 {
                        let got2 = engine::cuda::moe_experts(&x, &probs, &gate_up, &down, k).unwrap();
                        let (dw, _) = super::common::gap(&got, &got2);
                        assert_eq!(dw, 0.0, "moe_prefill must be bitwise deterministic (T={t},{dtype:?})");
                    }

                    // Fused T=1 decode (router softmax + top-k + routed + shared expert).
                    if t == 1 {
                        let mut lsg_v: Vec<f32> = (0..e).map(|idx| ((idx as f32) * 0.29).sin() * 2.0).collect();
                        lsg_v.push(0.42);
                        let lsg = Tensor::from_vec(lsg_v, (1, e + 1), &dev).unwrap().to_dtype(dtype).unwrap();
                        let got_fused = engine::cuda::moe_decode_fused(&x, &lsg, &gate_up, &down, &sgu, &sdn, k).unwrap();

                        let ref_probs = softmax_last(&lsg.narrow(1, 0, e).unwrap().to_dtype(DType::F32).unwrap()).unwrap();
                        let ref_y = CandleOps.experts(&x, &ref_probs, &experts, k).unwrap();
                        let gu = x.matmul(&sgu.t().unwrap()).unwrap();
                        let parts = gu.chunk(2, D::Minus1).unwrap();
                        let ref_shared = (parts[0].silu().unwrap() * &parts[1]).unwrap().matmul(&sdn.t().unwrap()).unwrap();
                        let ref_sg = sigmoid(&lsg.narrow(1, e, 1).unwrap()).unwrap();
                        let want_fused = (ref_y + ref_shared.broadcast_mul(&ref_sg).unwrap()).unwrap();
                        let (fw, fr) = super::common::gap(&got_fused, &want_fused);
                        assert!(
                            fr < tol,
                            "moe_decode_fused (E={e},K={k},H={h},I={i},{dtype:?}): worst={fw:.2e} rel={fr:.2e}"
                        );
                    }
                }
            }
        }

        // Exact -0.0 / +0.0 tie-breaking + all-tokens-same-expert saturation (> BM=16 tokens hitting expert 0).
        let (e, k, h, i, t) = (8usize, 3usize, 64usize, 32usize, 35usize);
        let gu = Tensor::from_vec((0..e * 2 * i * h).map(|v| ((v as f32) * 0.11).sin() * 0.2).collect::<Vec<_>>(), (e, 2 * i, h), &dev).unwrap();
        let dn = Tensor::from_vec((0..e * h * i).map(|v| ((v as f32) * 0.09).cos() * 0.2).collect::<Vec<_>>(), (e, h, i), &dev).unwrap();
        let x = Tensor::from_vec((0..t * h).map(|v| ((v as f32) * 0.17).sin()).collect::<Vec<_>>(), (t, h), &dev).unwrap();
        // Tied probabilities with -0.0f and +0.0f so lowest indices [0, 1, 2] must win deterministically for all 35 tokens.
        let mut tied = Vec::with_capacity(t * e);
        for _ in 0..t {
            tied.extend_from_slice(&[0.5f32, -0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 0.0]);
        }
        let probs = Tensor::from_vec(tied, (t, e), &dev).unwrap();
        let experts = Experts { gate_up: gu.clone(), down: dn.clone() };
        let got = engine::cuda::moe_experts(&x, &probs, &gu, &dn, k).unwrap();
        let want = CandleOps.experts(&x, &probs, &experts, k).unwrap();
        let (tw, tr) = super::common::gap(&got, &want);
        assert!(tr < 1e-4, "moe tie-break + saturation failed: worst={tw:.2e} rel={tr:.2e}");
    }
}

#[test]
fn native_moe_layout_matches_tiny_gold() {
    // Runs on CPU/Metal/CUDA alike: proves `[E, out, in]` native safetensors MoE layout preserves exact parity.
    let t = common::tiny();
    let ids = common::ids(&t.gold["text.ids"]);
    let mut state = t.model.start().unwrap();
    let h = t.model.read(&t.model.embed(&ids).unwrap(), &ids, &engine::model::text_positions(0, ids.len()), &mut state, None).unwrap();
    let (worst, rel) = common::gap(&h, &t.gold["text.final"]);
    assert!(rel < 1e-4, "native MoE layout parity failed: worst={worst:.2e} rel={rel:.2e}");
}
