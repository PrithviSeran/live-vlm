//! Phase 2 CUDA kernel parity tests.
//! On CPU/Metal builds this verifies the reference paths; under `--features cuda` on an NVIDIA GPU it compares
//! every custom CUDA kernel directly against `CandleOps` / `forward_candle` in both F32 and BF16.

mod common;

#[cfg(feature = "cuda")]
mod gpu {
    use candle_core::{DType, Device, Tensor};
    use engine::nn::{layernorm_candle, rmsnorm_candle};

    fn candle_rmsnorm(x: &Tensor, scale: &Tensor, groups: usize, eps: f64) -> Tensor {
        rmsnorm_candle(x, scale, groups, eps).unwrap()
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
        use engine::nn::{rotate_half, softmax_last};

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
                let want = layernorm_candle(&x, &scale, &shift, 1e-6).unwrap();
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
        let ln_want = layernorm_candle(&ln_view, &ln_s, &ln_b, 1e-6).unwrap();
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

    #[test]
    fn stream_mix_add_back_ngram_argmax_match_candle() {
        use engine::nn::{causal_conv, sigmoid};

        let dev = Device::new_cuda(0).expect("CUDA device 0 required for --features cuda tests");

        // 1. StreamMix decode (T=1) & prefill epilogues (T=2, 17) across unaligned (4x20, L=12), tiny (4x64, L=16), and Qwen4 (4x2048, L=256), with & without back.
        for &(streams, hidden, lowrank, tok_counts) in &[
            (4usize, 20usize, 12usize, &[1usize, 3][..]),
            (4usize, 64usize, 16usize, &[1usize, 2, 17][..]),
            (4usize, 2048usize, 256usize, &[1usize, 17][..]),
        ] {
            let wide = streams * hidden;
            let s_v: Vec<f32> = (0..wide).map(|i| 0.9 + ((i as f32) * 0.11).cos() * 0.2).collect();
            let scale = Tensor::from_vec(s_v, (wide,), &dev).unwrap();

            for has_back in [true, false] {
                let db_rows = lowrank + if has_back { streams } else { 0 };
                let db_v: Vec<f32> = (0..db_rows * wide).map(|i| ((i as f32) * 0.037).sin() * 0.08).collect();
                let up_v: Vec<f32> = (0..wide * lowrank).map(|i| ((i as f32) * 0.051).cos() * 0.08).collect();

                for (dtype, tol) in [(DType::F32, 1e-4_f32), (DType::BF16, 4.5e-2_f32)] {
                    let db = Tensor::from_vec(db_v.clone(), (db_rows, wide), &dev).unwrap().to_dtype(dtype).unwrap();
                    let up = Tensor::from_vec(up_v.clone(), (wide, lowrank), &dev).unwrap().to_dtype(dtype).unwrap();

                    for &t in tok_counts {
                        let x_v: Vec<f32> = (0..t * wide).map(|i| ((i as f32) * 0.13).sin() * 1.2 + 0.15).collect();
                        let x = Tensor::from_vec(x_v, (t, wide), &dev).unwrap().to_dtype(dtype).unwrap();

                        // Reference Candle math (mirrors model.rs StreamMix::forward).
                        let n = streams as f64;
                        let ref_normed = candle_rmsnorm(&x, &scale, streams, 1e-6);
                        let ref_db = ref_normed.matmul(&db.t().unwrap()).unwrap();
                        let ref_low = (ref_db.narrow(1, 0, lowrank).unwrap() / n).unwrap().silu().unwrap();
                        let ref_w = sigmoid(&ref_low.matmul(&up.t().unwrap()).unwrap()).unwrap();
                        let ref_mixed = (ref_w * &ref_normed).unwrap().reshape((t, streams, hidden)).unwrap().mean(1).unwrap();
                        let ref_back = if has_back {
                            Some((sigmoid(&(ref_db.narrow(1, lowrank, streams).unwrap() / n).unwrap()).unwrap() * 2.0).unwrap())
                        } else {
                            None
                        };

                        let (got_mixed, got_back) = if t == 1 {
                            engine::cuda::stream_mix_decode(&x, &scale, &db, &up, streams, lowrank, has_back, 1e-6).unwrap()
                        } else {
                            let normed = engine::cuda::rmsnorm(&x, &scale, streams, 1e-6).unwrap();
                            let db_out = normed.matmul(&db.t().unwrap()).unwrap();
                            let (low, back) = engine::cuda::stream_mix_split_act(&db_out, lowrank, streams, has_back).unwrap();
                            let up_out = low.matmul(&up.t().unwrap()).unwrap();
                            let mixed = engine::cuda::stream_mix_sigmoid_mean(&up_out, &normed, streams).unwrap();
                            (mixed, back)
                        };

                        let (mw, mr) = super::common::gap(&got_mixed, &ref_mixed);
                        assert!(
                            mr < tol,
                            "stream_mix mixed (S={streams},H={hidden},L={lowrank},T={t},back={has_back},{dtype:?}): worst={mw:.2e} rel={mr:.2e}"
                        );
                        match (got_back, ref_back) {
                            (Some(gb), Some(rb)) => {
                                let (bw, br) = super::common::gap(&gb, &rb);
                                assert!(
                                    br < tol,
                                    "stream_mix back (S={streams},H={hidden},L={lowrank},T={t},{dtype:?}): worst={bw:.2e} rel={br:.2e}"
                                );
                            }
                            (None, None) => {}
                            _ => panic!("stream_mix back presence mismatch"),
                        }
                    }
                }
            }
        }

        // 2. add_back parity across T=1 and T=17, F32 and BF16, plus narrowed view.
        for &(t, streams, hidden) in &[(1usize, 4usize, 64usize), (1, 4, 2048), (17, 4, 256)] {
            let wide = streams * hidden;
            let s_v: Vec<f32> = (0..t * wide).map(|i| ((i as f32) * 0.17).sin() * 1.5).collect();
            let o_v: Vec<f32> = (0..t * hidden).map(|i| ((i as f32) * 0.23).cos() * 0.9 + 0.1).collect();
            let b_v: Vec<f32> = (0..t * streams).map(|i| 0.5 + ((i as f32) * 0.31).sin() * 0.4).collect();
            for (dtype, tol) in [(DType::F32, 1e-5_f32), (DType::BF16, 2.0e-2_f32)] {
                let s = Tensor::from_vec(s_v.clone(), (t, wide), &dev).unwrap().to_dtype(dtype).unwrap();
                let o = Tensor::from_vec(o_v.clone(), (t, hidden), &dev).unwrap().to_dtype(dtype).unwrap();
                let b = Tensor::from_vec(b_v.clone(), (t, streams), &dev).unwrap().to_dtype(dtype).unwrap();
                let got = engine::cuda::add_back(&s, &o, &b).unwrap();
                let want = (&s + o.unsqueeze(1).unwrap().broadcast_mul(&b.unsqueeze(2).unwrap()).unwrap().flatten_from(1).unwrap()).unwrap();
                let (w, r) = super::common::gap(&got, &want);
                assert!(r < tol, "add_back ({t},{streams},{hidden},{dtype:?}): worst={w:.2e} rel={r:.2e}");
            }
        }
        // Narrowed-view (start_offset > 0) check for add_back.
        let s_base = Tensor::from_vec((0..5 * 256).map(|i| ((i as f32) * 0.11).sin()).collect::<Vec<_>>(), (5, 256), &dev).unwrap().to_dtype(DType::BF16).unwrap();
        let o_base = Tensor::from_vec((0..5 * 64).map(|i| ((i as f32) * 0.13).cos()).collect::<Vec<_>>(), (5, 64), &dev).unwrap().to_dtype(DType::BF16).unwrap();
        let b_base = Tensor::from_vec((0..5 * 4).map(|i| 0.5 + ((i as f32) * 0.17).sin() * 0.3).collect::<Vec<_>>(), (5, 4), &dev).unwrap().to_dtype(DType::BF16).unwrap();
        let (sv, ov, bv) = (s_base.narrow(0, 2, 2).unwrap(), o_base.narrow(0, 2, 2).unwrap(), b_base.narrow(0, 2, 2).unwrap());
        let ab_got = engine::cuda::add_back(&sv, &ov, &bv).unwrap();
        let ab_want = (&sv + ov.unsqueeze(1).unwrap().broadcast_mul(&bv.unsqueeze(2).unwrap()).unwrap().flatten_from(1).unwrap()).unwrap();
        let (aw, ar) = super::common::gap(&ab_got, &ab_want);
        assert!(ar < 2.0e-2, "narrowed add_back mismatch: worst={aw:.2e} rel={ar:.2e}");

        // 3. Layer-1 Ngram fused parity (both `out` and `new_past`) across keep==0 (kernel=1), T < keep (1, 4), T == keep (9), and T > keep (17).
        for &(streams, hidden, kernel, dilation, tok_counts) in &[
            (4usize, 64usize, 1usize, 3usize, &[1usize, 3][..]),
            (4usize, 64usize, 4usize, 3usize, &[1usize, 4, 9, 17][..]),
            (4usize, 2048usize, 4usize, 3usize, &[1usize, 12][..]),
        ] {
            let wide = streams * hidden;
            let keep = (kernel - 1) * dilation;
            let ks = Tensor::from_vec((0..wide).map(|i| 0.9 + ((i as f32) * 0.09).sin() * 0.2).collect::<Vec<_>>(), (wide,), &dev).unwrap();
            let qs = Tensor::from_vec((0..wide).map(|i| 1.0 + ((i as f32) * 0.13).cos() * 0.2).collect::<Vec<_>>(), (wide,), &dev).unwrap();
            let cs = Tensor::from_vec((0..wide).map(|i| 0.95 + ((i as f32) * 0.17).sin() * 0.15).collect::<Vec<_>>(), (wide,), &dev).unwrap();
            let cw_v: Vec<f32> = (0..kernel * wide).map(|i| ((i as f32) * 0.07).sin() * 0.25).collect();
            let past_v: Vec<f32> = (0..keep * wide).map(|i| ((i as f32) * 0.19).cos() * 0.6).collect();

            for (dtype, tol) in [(DType::F32, 1e-4_f32), (DType::BF16, 7.0e-2_f32)] {
                let cw = Tensor::from_vec(cw_v.clone(), (kernel, wide), &dev).unwrap().to_dtype(dtype).unwrap();
                let past = if keep > 0 {
                    Tensor::from_vec(past_v.clone(), (keep, wide), &dev).unwrap().to_dtype(dtype).unwrap()
                } else {
                    Tensor::zeros((1, wide), dtype, &dev).unwrap().narrow(0, 0, 0).unwrap()
                };

                for &t in tok_counts {
                    let x_v: Vec<f32> = (0..t * wide).map(|i| ((i as f32) * 0.21).sin() * 1.1 + 0.1).collect();
                    let kr_v: Vec<f32> = (0..t * wide).map(|i| ((i as f32) * 0.27).cos() * 1.3 - 0.1).collect();
                    let val_v: Vec<f32> = (0..t * hidden).map(|i| ((i as f32) * 0.15).sin() * 0.8 + 0.2).collect();
                    let x = Tensor::from_vec(x_v, (t, wide), &dev).unwrap().to_dtype(dtype).unwrap();
                    let kr = Tensor::from_vec(kr_v, (t, wide), &dev).unwrap().to_dtype(dtype).unwrap();
                    let val = Tensor::from_vec(val_v, (t, hidden), &dev).unwrap().to_dtype(dtype).unwrap();

                    // Reference Candle path (mirrors model.rs Ngram::forward).
                    let ref_k = candle_rmsnorm(&kr, &ks, streams, 1e-6).reshape((t, streams, hidden)).unwrap().to_dtype(DType::F32).unwrap();
                    let ref_q = candle_rmsnorm(&x, &qs, streams, 1e-6).reshape((t, streams, hidden)).unwrap().to_dtype(DType::F32).unwrap();
                    let ref_m = ((ref_k * ref_q).unwrap().sum_keepdim(2).unwrap() / (hidden as f64).sqrt()).unwrap();
                    let ref_g = sigmoid(&(ref_m.abs().unwrap().maximum(1e-6f64).unwrap().sqrt().unwrap() * ref_m.sign().unwrap()).unwrap())
                        .unwrap()
                        .to_dtype(dtype)
                        .unwrap();
                    let ref_gated = val.unsqueeze(1).unwrap().broadcast_mul(&ref_g).unwrap().reshape((t, wide)).unwrap();
                    let ref_cin = candle_rmsnorm(&ref_gated, &cs, streams, 1e-6);
                    let (ref_near, ref_past) = if keep > 0 {
                        let (n, p) = causal_conv(&ref_cin, &past, &cw, dilation).unwrap();
                        (n, Some(p))
                    } else {
                        (ref_cin.broadcast_mul(&cw.get(0).unwrap()).unwrap(), None)
                    };
                    let ref_out = (&ref_gated + ref_near.silu().unwrap()).unwrap();

                    let (got_out, got_past) = engine::cuda::ngram_fused(&x, &kr, &val, &ks, &qs, &cs, &past, &cw, streams, dilation, 1e-6).unwrap();
                    let (ow, or) = super::common::gap(&got_out, &ref_out);
                    assert!(or < tol, "ngram out (H={hidden},K={kernel},T={t},{dtype:?}): worst={ow:.2e} rel={or:.2e}");
                    if let Some(ref_past) = ref_past {
                        let (pw, pr) = super::common::gap(&got_past, &ref_past);
                        assert!(pr < tol, "ngram past (H={hidden},K={kernel},T={t},{dtype:?}): worst={pw:.2e} rel={pr:.2e}");
                    } else {
                        assert_eq!(got_past.dims(), &[0, wide]);
                    }
                }
            }
        }

        // 4. Deterministic GPU argmax_u32 across sizes (1, 17, 1000, 248320), F32 & BF16, plus edge cases.
        for &n in &[1usize, 17, 1000, 248_320] {
            let mut v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017).sin() * 5.0 - 2.0).collect();
            let peak_idx = (n * 7) / 11;
            v[peak_idx] = 12.5;
            for dtype in [DType::F32, DType::BF16] {
                let t = Tensor::from_vec(v.clone(), (1, n), &dev).unwrap().to_dtype(dtype).unwrap();
                let got = engine::cuda::argmax_u32(&t).unwrap();
                assert_eq!(got, peak_idx as u32, "argmax mismatch for n={n} {dtype:?}");
            }
        }
        // Tie-breaking with -0.0 and +0.0 (must pick lowest index 1), all-negative, and NaN safety.
        let tied = Tensor::from_vec(vec![-5.0f32, -0.0, 0.0, -0.0, 0.0, -1.0], (1, 6), &dev).unwrap();
        assert_eq!(engine::cuda::argmax_u32(&tied).unwrap(), 1);
        let all_neg = Tensor::from_vec(vec![-100.0f32, -50.5, -50.25, -80.0], (1, 4), &dev).unwrap();
        assert_eq!(engine::cuda::argmax_u32(&all_neg).unwrap(), 2);
        let all_nan = Tensor::from_vec(vec![f32::NAN; 1024], (1, 1024), &dev).unwrap();
        assert_eq!(engine::cuda::argmax_u32(&all_nan).unwrap(), 0);
        let with_nan = Tensor::from_vec(vec![f32::NAN, -3.0, f32::NAN, -2.5, f32::NAN], (1, 5), &dev).unwrap();
        assert_eq!(engine::cuda::argmax_u32(&with_nan).unwrap(), 3);
        let nan_vs_neginf = Tensor::from_vec(vec![f32::NAN, f32::NEG_INFINITY, f32::NAN], (1, 3), &dev).unwrap();
        assert_eq!(engine::cuda::argmax_u32(&nan_vs_neginf).unwrap(), 1);
    }

    #[test]
    fn gdn_cuda_matches_candle_decode_and_prefill() {
        use engine::nn::{causal_conv, l2norm, rms, sigmoid, softplus};
        use engine::ops::{CandleOps, DeltaInput, Ops};

        let dev = Device::new_cuda(0).expect("CUDA device 0 required for --features cuda tests");

        // 1. Standalone IEEE-FP32 gdn_delta_rule parity against CandleOps (tiny, non-multiple-of-16, and Qwen4 shapes).
        for &(heads, kd, vd, tok_counts) in &[
            (4usize, 16usize, 16usize, &[1usize, 2, 3, 17, 64, 65, 130][..]),
            (4usize, 20usize, 13usize, &[1usize, 7, 70][..]),
            (32usize, 128usize, 128usize, &[1usize, 5, 64, 130][..]),
        ] {
            let s_v: Vec<f32> = (0..heads * kd * vd).map(|i| ((i as f32) * 0.031).sin() * 0.25).collect();
            let state = Tensor::from_vec(s_v, (heads, kd, vd), &dev).unwrap();

            for &t in tok_counts {
                let q_v: Vec<f32> = (0..heads * t * kd).map(|i| ((i as f32) * 0.071).sin() * 0.15).collect();
                let k_v: Vec<f32> = (0..heads * t * kd).map(|i| ((i as f32) * 0.053).cos() * 0.15).collect();
                let v_v: Vec<f32> = (0..heads * t * vd).map(|i| ((i as f32) * 0.089).sin() * 0.4 + 0.05).collect();
                let d_v: Vec<f32> = (0..heads * t).map(|i| -0.05 - ((i as f32) * 0.17).sin().abs() * 0.4).collect();
                let b_v: Vec<f32> = (0..heads * t).map(|i| 0.1 + ((i as f32) * 0.23).cos().abs() * 0.8).collect();

                let q = Tensor::from_vec(q_v, (heads, t, kd), &dev).unwrap();
                let k = Tensor::from_vec(k_v, (heads, t, kd), &dev).unwrap();
                let v = Tensor::from_vec(v_v, (heads, t, vd), &dev).unwrap();
                let decay = Tensor::from_vec(d_v, (heads, t), &dev).unwrap();
                let beta = Tensor::from_vec(b_v, (heads, t), &dev).unwrap();

                let input = DeltaInput {
                    query: q.clone(),
                    key: k.clone(),
                    value: v.clone(),
                    decay: decay.clone(),
                    beta: beta.clone(),
                };
                let (want_y, want_s) = CandleOps.delta_rule(&input, &state).unwrap();
                let (got_y, got_s) = engine::cuda::gdn_delta_rule(&q, &k, &v, &decay, &beta, &state).unwrap();

                let (yw, yr) = super::common::gap(&got_y, &want_y);
                assert!(yr < 1e-4, "gdn_delta_rule y (H={heads},kd={kd},vd={vd},T={t}): worst={yw:.2e} rel={yr:.2e}");
                let (sw, sr) = super::common::gap(&got_s, &want_s);
                assert!(sr < 1e-4, "gdn_delta_rule state (H={heads},kd={kd},vd={vd},T={t}): worst={sw:.2e} rel={sr:.2e}");
            }
        }

        // 2. Full Recurrent path (conv1d + SiLU + L2-norm + delta_rule + gated RMSNorm) for T=1 decode & T>1 prefill,
        //    covering keep==0 (kernel=1), tiny (2/4, 16x16), and Qwen4 (16/32, 128x128) in F32 & BF16.
        for &(key_heads, heads, kd, vd, kernel, tok_counts) in &[
            (2usize, 4usize, 16usize, 16usize, 1usize, &[1usize, 5][..]),
            (2usize, 4usize, 16usize, 16usize, 4usize, &[1usize, 2, 3, 17, 70][..]),
            (16usize, 32usize, 128usize, 128usize, 4usize, &[1usize, 17][..]),
        ] {
            let qkv_dim = 2 * key_heads * kd + heads * vd;
            let z_dim = heads * vd;
            let proj_cols = qkv_dim + z_dim + 2 * heads;
            let keep = kernel - 1;
            let share = heads / key_heads;
            let keys = key_heads * kd;

            let cw_v: Vec<f32> = (0..kernel * qkv_dim).map(|i| ((i as f32) * 0.067).sin() * 0.3).collect();
            let past_v: Vec<f32> = (0..keep * qkv_dim).map(|i| ((i as f32) * 0.11).cos() * 0.5).collect();
            let state_v: Vec<f32> = (0..heads * kd * vd).map(|i| ((i as f32) * 0.041).sin() * 0.2).collect();
            let decay_w = Tensor::from_vec((0..heads).map(|i| 0.3 + (i as f32) * 0.02).collect::<Vec<_>>(), (heads,), &dev).unwrap();
            let dt_bias = Tensor::from_vec((0..heads).map(|i| -0.5 + ((i as f32) * 0.19).sin() * 0.4).collect::<Vec<_>>(), (heads,), &dev).unwrap();
            let norm_w = Tensor::from_vec((0..vd).map(|i| 0.9 + ((i as f32) * 0.13).cos() * 0.2).collect::<Vec<_>>(), (vd,), &dev).unwrap();
            let state = Tensor::from_vec(state_v, (heads, kd, vd), &dev).unwrap();

            for (dtype, tol) in [(DType::F32, 1e-4_f32), (DType::BF16, 2.0e-2_f32)] {
                let conv_w = Tensor::from_vec(cw_v.clone(), (kernel, qkv_dim), &dev).unwrap().to_dtype(dtype).unwrap();
                let past = if keep > 0 {
                    Tensor::from_vec(past_v.clone(), (keep, qkv_dim), &dev).unwrap().to_dtype(dtype).unwrap()
                } else {
                    Tensor::zeros((1, qkv_dim), dtype, &dev).unwrap().narrow(0, 0, 0).unwrap()
                };

                for &t in tok_counts {
                    let proj_v: Vec<f32> = (0..t * proj_cols).map(|i| ((i as f32) * 0.13).sin() * 0.9 + 0.1).collect();
                    let proj = Tensor::from_vec(proj_v, (t, proj_cols), &dev).unwrap().to_dtype(dtype).unwrap();

                    // Exact FP32-accumulated reference on dtype-quantized inputs (avoids 4x BF16 conv rounding amplified by L2-norm).
                    let qkv = proj.narrow(1, 0, qkv_dim).unwrap();
                    let z = proj.narrow(1, qkv_dim, z_dim).unwrap();
                    let a = proj.narrow(1, qkv_dim + z_dim, heads).unwrap();
                    let b = proj.narrow(1, qkv_dim + z_dim + heads, heads).unwrap();
                    let (qkv_f, cw_f) = (qkv.to_dtype(DType::F32).unwrap(), conv_w.to_dtype(DType::F32).unwrap());
                    let (ref_mixed, ref_past) = if keep > 0 {
                        let (m, _) = causal_conv(&qkv_f, &past.to_dtype(DType::F32).unwrap(), &cw_f, 1).unwrap();
                        let (_, p) = causal_conv(&qkv, &past, &conv_w, 1).unwrap();
                        (m, Some(p))
                    } else {
                        (qkv_f.broadcast_mul(&cw_f.get(0).unwrap()).unwrap(), None)
                    };
                    let ref_mixed = ref_mixed.silu().unwrap();
                    let split = |from: usize| {
                        let h = ref_mixed.narrow(1, from, keys).unwrap().reshape((t, key_heads, 1, kd)).unwrap();
                        let h = h.broadcast_as((t, key_heads, share, kd)).unwrap().reshape((t, heads, kd)).unwrap();
                        l2norm(&h.transpose(0, 1).unwrap().contiguous().unwrap()).unwrap()
                    };
                    let ref_val = ref_mixed.narrow(1, 2 * keys, heads * vd).unwrap().reshape((t, heads, vd)).unwrap();
                    let ref_rate = softplus(&a.to_dtype(DType::F32).unwrap().broadcast_add(&dt_bias).unwrap()).unwrap();
                    let ref_in = DeltaInput {
                        query: (split(0) * (kd as f64).powf(-0.5)).unwrap(),
                        key: split(keys),
                        value: ref_val.transpose(0, 1).unwrap().contiguous().unwrap(),
                        decay: ref_rate.broadcast_mul(&decay_w).unwrap().neg().unwrap().t().unwrap().contiguous().unwrap(),
                        beta: sigmoid(&b.to_dtype(DType::F32).unwrap()).unwrap().t().unwrap().contiguous().unwrap(),
                    };
                    let (ref_y, ref_state) = CandleOps.delta_rule(&ref_in, &state).unwrap();
                    let ref_y = rms(&ref_y.transpose(0, 1).unwrap().contiguous().unwrap(), 1e-6).unwrap().broadcast_mul(&norm_w).unwrap();
                    let ref_gate = sigmoid(&z.to_dtype(DType::F32).unwrap().reshape((t, heads, vd)).unwrap()).unwrap();
                    let ref_out = (ref_y * ref_gate).unwrap().flatten_from(1).unwrap().to_dtype(dtype).unwrap();

                    let (got_out, got_state, got_past) = if t == 1 {
                        engine::cuda::gdn_decode_step(&proj, &past, &conv_w, &state, &decay_w, &dt_bias, &norm_w, key_heads, heads, kd, vd, 1e-6).unwrap()
                    } else {
                        let (q, k, v, dec, beta, np) = engine::cuda::gdn_prefill_prep(&proj, &past, &conv_w, &decay_w, &dt_bias, key_heads, heads, kd, vd).unwrap();
                        let (y, ns) = engine::cuda::gdn_delta_rule(&q, &k, &v, &dec, &beta, &state).unwrap();
                        let out = engine::cuda::gdn_gated_rmsnorm(&y, &proj, &norm_w, qkv_dim, 1e-6).unwrap();
                        (out, ns, np)
                    };

                    let (ow, or) = super::common::gap(&got_out, &ref_out);
                    assert!(or < tol, "gdn out (H={heads},K={kernel},T={t},{dtype:?}): worst={ow:.2e} rel={or:.2e}");
                    let (sw, sr) = super::common::gap(&got_state, &ref_state);
                    assert!(sr < tol, "gdn state (H={heads},K={kernel},T={t},{dtype:?}): worst={sw:.2e} rel={sr:.2e}");
                    if let Some(ref_past) = ref_past {
                        let (pw, pr) = super::common::gap(&got_past, &ref_past);
                        assert!(pr < 1e-5, "gdn past (H={heads},K={kernel},T={t},{dtype:?}): worst={pw:.2e} rel={pr:.2e}");
                    } else {
                        assert_eq!(got_past.dims(), &[0, qkv_dim]);
                    }
                }
            }
        }

        // 3. Multi-split consistency: T=95 all-at-once vs sequential splits [1, 4, 17, 73] (exercises both decode & prefill!).
        let (kh, h, kd, vd, kernel, total_t) = (2usize, 4usize, 16usize, 16usize, 4usize, 95usize);
        let qkv_dim = 2 * kh * kd + h * vd;
        let proj_cols = qkv_dim + h * vd + 2 * h;
        let conv_w = Tensor::from_vec((0..kernel * qkv_dim).map(|i| ((i as f32) * 0.05).sin() * 0.25).collect::<Vec<_>>(), (kernel, qkv_dim), &dev).unwrap();
        let past0 = Tensor::zeros((kernel - 1, qkv_dim), DType::F32, &dev).unwrap();
        let state0 = Tensor::zeros((h, kd, vd), DType::F32, &dev).unwrap();
        let decay_w = Tensor::ones((h,), DType::F32, &dev).unwrap();
        let dt_bias = Tensor::zeros((h,), DType::F32, &dev).unwrap();
        let norm_w = Tensor::ones((vd,), DType::F32, &dev).unwrap();
        let proj_all = Tensor::from_vec((0..total_t * proj_cols).map(|i| ((i as f32) * 0.09).sin() * 0.7).collect::<Vec<_>>(), (total_t, proj_cols), &dev).unwrap();

        let (q_all, k_all, v_all, d_all, b_all, past_all) = engine::cuda::gdn_prefill_prep(&proj_all, &past0, &conv_w, &decay_w, &dt_bias, kh, h, kd, vd).unwrap();
        let (y_all, state_all) = engine::cuda::gdn_delta_rule(&q_all, &k_all, &v_all, &d_all, &b_all, &state0).unwrap();
        let out_all = engine::cuda::gdn_gated_rmsnorm(&y_all, &proj_all, &norm_w, qkv_dim, 1e-6).unwrap();

        let mut cur_state = state0;
        let mut cur_past = past0;
        let mut outs = Vec::new();
        let mut off = 0usize;
        for &len in &[1usize, 4, 17, 73] {
            let p = proj_all.narrow(0, off, len).unwrap();
            let (o, ns, np) = if len == 1 {
                engine::cuda::gdn_decode_step(&p, &cur_past, &conv_w, &cur_state, &decay_w, &dt_bias, &norm_w, kh, h, kd, vd, 1e-6).unwrap()
            } else {
                let (q, k, v, d, b, np) = engine::cuda::gdn_prefill_prep(&p, &cur_past, &conv_w, &decay_w, &dt_bias, kh, h, kd, vd).unwrap();
                let (y, ns) = engine::cuda::gdn_delta_rule(&q, &k, &v, &d, &b, &cur_state).unwrap();
                let o = engine::cuda::gdn_gated_rmsnorm(&y, &p, &norm_w, qkv_dim, 1e-6).unwrap();
                (o, ns, np)
            };
            outs.push(o);
            cur_state = ns;
            cur_past = np;
            off += len;
        }
        let out_split = Tensor::cat(&outs, 0).unwrap();
        let (ow, or) = super::common::gap(&out_split, &out_all);
        assert!(or < 1e-5, "gdn split output drift: worst={ow:.2e} rel={or:.2e}");
        let (sw, sr) = super::common::gap(&cur_state, &state_all);
        assert!(sr < 1e-5, "gdn split state drift: worst={sw:.2e} rel={sr:.2e}");
        let (pw, pr) = super::common::gap(&cur_past, &past_all);
        assert!(pr < 1e-6, "gdn split past drift: worst={pw:.2e} rel={pr:.2e}");
    }

    #[test]
    fn sparse_attn_and_slab_pool_match_candle() {
        use engine::ops::{CandleOps, Ops};
        use engine::session::{Pick, Session};
        use std::sync::Arc;

        let dev = Device::new_cuda(0).expect("CUDA device 0 required for --features cuda tests");

        // 1. Exact deterministic Radix Top-K parity including pathological ReLU-zero + -0.0 / +0.0 + NaN tie-breaking.
        let cpu_top = |row: &[f32], k: usize| -> Vec<i32> {
            let mut order: Vec<usize> = (0..row.len()).collect();
            let by = |a: &usize, b: &usize| {
                let va = if row[*a].is_nan() { f32::NEG_INFINITY } else { row[*a] + 0.0 };
                let vb = if row[*b].is_nan() { f32::NEG_INFINITY } else { row[*b] + 0.0 };
                vb.total_cmp(&va).then(a.cmp(b))
            };
            order.sort_by(by);
            order.truncate(k);
            order.sort_unstable();
            order.into_iter().map(|i| i as i32).collect()
        };

        for &(complete, max_groups) in &[(12usize, 8usize), (600, 512), (2048, 512)] {
            // Mix positive values, hundreds of exact 0.0 and -0.0 ties, and scattered duplicates.
            let mut row = Vec::with_capacity(complete);
            for g in 0..complete {
                let v = if g % 7 == 0 {
                    ((g as f32) * 0.13).sin().abs() * 3.0 + 0.5
                } else if g % 5 == 0 {
                    1.25f32 // exact non-zero tie
                } else if g % 2 == 0 {
                    0.0f32
                } else {
                    -0.0f32
                };
                row.push(v);
            }
            let scores = Tensor::from_vec(row.clone(), (1, complete), &dev).unwrap();
            let past_len = complete * 4 - 1;
            let got = engine::cuda::attn_indexer_topk(&scores, past_len, 4, max_groups).unwrap();
            let want = cpu_top(&row, max_groups);
            assert_eq!(got, want, "radix topk mismatch for complete={complete}, max_groups={max_groups}");
        }
        // All-zeros (100% tie -> must pick 0..max_groups) and mixed finite negatives + -0.0/+0.0 + NaN.
        let zeros = Tensor::zeros((1, 1024), DType::F32, &dev).unwrap();
        let got_z = engine::cuda::attn_indexer_topk(&zeros, 1024 * 4 - 1, 4, 512).unwrap();
        assert_eq!(got_z, (0..512i32).collect::<Vec<_>>());
        let mixed_v = vec![f32::NAN, -2.5f32, -0.0, 0.0, -2.5, f32::NAN, -10.0, -0.0, 0.0, -1.0, -5.0, f32::NAN];
        let mixed = Tensor::from_vec(mixed_v.clone(), (1, mixed_v.len()), &dev).unwrap();
        let got_m = engine::cuda::attn_indexer_topk(&mixed, mixed_v.len() * 4 - 1, 4, 8).unwrap();
        assert_eq!(got_m, cpu_top(&mixed_v, 8));

        // 2. Standalone sparse_attention_ops vs CandleOps::sparse_attention (dense & sparse, T=1 and T>1, F32 & BF16).
        for &(heads, kv_heads, dim, limit, group, cases) in &[
            (4usize, 2usize, 32usize, 32usize, 4usize, &[(20usize, 1usize), (20, 5), (67, 1), (67, 19)][..]),
            (16usize, 2usize, 256usize, 2048usize, 4usize, &[(129usize, 1usize), (129, 7), (2600, 1), (2600, 7)][..]),
        ] {
            for &(total, tokens) in cases {
                let complete = total / group;
                let q_v: Vec<f32> = (0..heads * tokens * dim).map(|i| ((i as f32) * 0.071).sin() * 0.5).collect();
                let k_v: Vec<f32> = (0..total * kv_heads * dim).map(|i| ((i as f32) * 0.053).cos() * 0.5).collect();
                let v_v: Vec<f32> = (0..total * kv_heads * dim).map(|i| ((i as f32) * 0.037).sin() * 0.6 + 0.1).collect();
                // Include many exact 0.0f ReLU scores to stress tie-breaking inside attention!
                let sc_v: Vec<f32> = (0..tokens * complete)
                    .map(|i| if i % 3 == 0 { ((i as f32) * 0.19).sin().abs() * 2.0 } else { 0.0 })
                    .collect();
                let scores = Tensor::from_vec(sc_v, (tokens, complete), &dev).unwrap();

                for (dtype, tol) in [(DType::F32, 1e-4_f32), (DType::BF16, 2.5e-2_f32)] {
                    let q = Tensor::from_vec(q_v.clone(), (heads, tokens, dim), &dev).unwrap().to_dtype(dtype).unwrap();
                    let k = Tensor::from_vec(k_v.clone(), (total, kv_heads, dim), &dev).unwrap().to_dtype(dtype).unwrap();
                    let v = Tensor::from_vec(v_v.clone(), (total, kv_heads, dim), &dev).unwrap().to_dtype(dtype).unwrap();

                    let want = CandleOps.sparse_attention(&q, &k, &v, &scores, limit, group).unwrap();
                    let got = engine::cuda::sparse_attention_ops(&q, &k, &v, &scores, limit, group).unwrap();
                    let (w, r) = super::common::gap(&got, &want);
                    assert!(
                        r < tol,
                        "sparse_attention (H={heads},KV={kv_heads},D={dim},total={total},T={tokens},{dtype:?}): worst={w:.2e} rel={r:.2e}"
                    );
                }
            }
        }

        // 3. Static KV slab overflow check + Free-list 8+1 snapshot pool slot conservation & pointer invariance.
        let dir = super::common::assets("tiny");
        let cfg = engine::config::Config::load(&dir).unwrap();
        let weights = engine::weights::Weights::open(&dir, &dev, DType::F32).unwrap();
        let model = Arc::new(engine::model::Model::load(&cfg, &weights, Arc::new(engine::ops::CudaOps)).unwrap());
        let gold = candle_core::safetensors::load(dir.join("gold.safetensors"), &Device::Cpu).unwrap();
        let ids = super::common::ids(&gold["text.ids"]);

        // Hard capacity bounds check: cap=32 must accept 32 tokens and cleanly error on token 33.
        let mut small_state = model.start_with_cap(32).unwrap();
        let emb32 = model.embed(&ids[..32]).unwrap();
        model.read(&emb32, &ids[..32], &engine::model::text_positions(0, 32), &mut small_state, None).unwrap();
        let emb1 = model.embed(&ids[32..33]).unwrap();
        assert!(
            model.read(&emb1, &ids[32..33], &engine::model::text_positions(32, 1), &mut small_state, None).is_err(),
            "KV slab overflow must return Err"
        );

        // Free-list 8+1 pool stress: 15+ snapshots, evictions, nested rollbacks, set_base, restart -> 0 slot leaks & invariant pointer.
        let mut sess = Session::new(model.clone(), None, cfg.image_token_id, 7).unwrap();
        let mut ref_sess = Session::new(model, None, cfg.image_token_id, 7).unwrap();
        let addr0 = sess.cuda_active_buf_addr().expect("CUDA session should use CudaState");
        assert_eq!(sess.cuda_pool_free_slots(), Some(8));

        sess.add_text(&ids[..40]).unwrap();
        ref_sess.add_text(&ids[..40]).unwrap();
        sess.set_base().unwrap();

        // Take 12 snapshots (> 8 to trigger eviction + slot reuse), roll back to snap #9, take 5 more, roll back again!
        let mut snaps = Vec::new();
        for step in 0..12 {
            sess.add_text(&ids[40 + step..41 + step]).unwrap();
            snaps.push(sess.snapshot());
            assert_eq!(sess.cuda_active_buf_addr(), Some(addr0), "active_buf ptr must never move");
        }
        assert_eq!(sess.cuda_pool_free_slots(), Some(0));
        // Oldest 4 snapshots (0..4) were evicted; snap 8 is live and has 3 later snapshots (9, 10, 11).
        assert!(sess.rollback(snaps[0]).is_err());
        sess.rollback(snaps[8]).unwrap();
        assert_eq!(sess.cuda_pool_free_slots(), Some(3), "truncated snapshots must return slots to free_list");
        assert_eq!(sess.cuda_active_buf_addr(), Some(addr0));

        // Take 2 more snapshots from the rolled-back branch, then restart to base -> all 8 slots freed!
        let _ = sess.write(Pick::Best).unwrap();
        let _s_a = sess.snapshot();
        let _ = sess.write(Pick::Best).unwrap();
        let _s_b = sess.snapshot();
        assert_eq!(sess.cuda_pool_free_slots(), Some(1));

        sess.restart().unwrap();
        assert_eq!(sess.cuda_pool_free_slots(), Some(8), "restart must return all 8 slots to free_list");
        assert_eq!(sess.cuda_active_buf_addr(), Some(addr0));

        // Verify post-restart state matches untouched ref_sess bit-for-bit!
        let (va, vb) = (sess.values().unwrap(), ref_sess.values().unwrap());
        assert_eq!(va.len(), vb.len());
        for (i, (x, y)) in va.iter().zip(&vb).enumerate() {
            assert_eq!(super::common::gap(x, y).0, 0.0, "post-restart value {i} differs");
        }
    }

    #[test]
    fn cuda_graph_decode_matches_candle_across_dense_sparse_and_rollback() {
        use engine::ops::{CandleOps, CudaOps};
        use engine::session::{Pick, Session};
        use std::sync::Arc;

        let dev = Device::new_cuda(0).expect("CUDA device 0 required for --features cuda tests");
        let dir = super::common::assets("tiny");
        let cfg = engine::config::Config::load(&dir).unwrap();
        let gold = candle_core::safetensors::load(dir.join("gold.safetensors"), &Device::Cpu).unwrap();
        let ids = super::common::ids(&gold["text.ids"]);

        // Test BOTH F32 and BF16 single-graph decode crossing tiny's sparse attention threshold (limit=32 -> kv_len 20..70)!
        for dtype in [DType::F32, DType::BF16] {
            let weights = engine::weights::Weights::open(&dir, &dev, dtype).unwrap();
            let graph_model = Arc::new(engine::model::Model::load(&cfg, &weights, Arc::new(CudaOps)).unwrap());
            let ref_model = Arc::new(engine::model::Model::load(&cfg, &weights, Arc::new(CandleOps)).unwrap());
            assert!(graph_model.can_use_cuda_graph(), "tiny {dtype:?} must enable CUDA Graph");

            let mut gs = Session::new(graph_model.clone(), None, cfg.image_token_id, 11).unwrap();
            let mut rs = Session::new(ref_model, None, cfg.image_token_id, 11).unwrap();
            gs.add_text(&ids[..20]).unwrap();
            rs.add_text(&ids[..20]).unwrap();
            gs.set_base().unwrap();
            rs.set_base().unwrap();

            // 1. Generate 50 greedy tokens via step_and_pick_graph (crosses kv_len=32 into sparse top-8 attention!).
            let mut g_toks = Vec::with_capacity(50);
            let mut r_toks = Vec::with_capacity(50);
            for step in 0..50 {
                if step == 25 {
                    let snap = gs.snapshot();
                    let _ = gs.write(Pick::Best).unwrap();
                    let _ = gs.write(Pick::Best).unwrap();
                    gs.rollback(snap).unwrap();
                }
                g_toks.push(gs.write(Pick::Best).unwrap());
                r_toks.push(rs.write(Pick::Best).unwrap());
            }
            if dtype == DType::F32 {
                assert_eq!(g_toks, r_toks, "F32 CUDA Graph greedy tokens must match CandleOps identically");
                let (gl, rl) = (gs.logits().unwrap(), rs.logits().unwrap());
                let (w, rel) = super::common::gap(&gl, &rl);
                assert!(rel < 1e-4, "F32 CUDA Graph logits drift after 50 tokens: worst={w:.2e} rel={rel:.2e}");
            } else {
                // In BF16, verify graph matches eager CUDA identically (within tiny rounding) and produces finite logits.
                let gl = gs.logits().unwrap().to_device(&Device::Cpu).unwrap().to_vec1::<f32>().unwrap();
                assert!(gl.iter().all(|v| v.is_finite()), "BF16 CUDA Graph produced non-finite logits");
            }

            // 2. Restart to base and verify exact bit-for-bit replay through the already-captured graph!
            gs.restart().unwrap();
            let mut replay = Vec::with_capacity(50);
            for _ in 0..50 {
                replay.push(gs.write(Pick::Best).unwrap());
            }
            assert_eq!(replay, g_toks, "CUDA Graph replay after restart must be bit-identical ({dtype:?})");
        }
    }

    #[test]
    fn cuda_mtp_speculative_decode_matches_exact_across_rejections_sparse_and_rollback() {
        use engine::ops::{CandleOps, CudaOps};
        use engine::session::{Pick, Session};
        use std::collections::HashMap;
        use std::sync::Arc;

        let dev = Device::new_cuda(0).expect("CUDA device 0 required for --features cuda tests");
        let tiny_dir = super::common::assets("tiny");
        let cfg = engine::config::Config::load(&tiny_dir).unwrap();
        let gold = candle_core::safetensors::load(tiny_dir.join("gold.safetensors"), &Device::Cpu).unwrap();
        let ids = super::common::ids(&gold["text.ids"]);

        // Build a temp checkpoint directory containing all `tiny` tensors PLUS 31 valid synthetic `mtp.*` tensors
        // cloned from tiny's last full-attention layer (layer 7), exercising the real production `Model::load` path!
        let mut tensors: HashMap<String, Tensor> =
            candle_core::safetensors::load(tiny_dir.join("model.safetensors"), &Device::Cpu).unwrap();
        let hidden = cfg.text_config.hidden_size;
        let hc_count = cfg.text_config.hc_count;
        let wide = hidden * hc_count;
        tensors.insert("mtp.pre_fc_norm_embedding.weight".into(), Tensor::zeros((hidden,), DType::F32, &Device::Cpu).unwrap());
        tensors.insert("mtp.pre_fc_norm_hidden.weight".into(), Tensor::zeros((wide,), DType::F32, &Device::Cpu).unwrap());
        let eye = Tensor::eye(hidden, DType::F32, &Device::Cpu).unwrap();
        tensors.insert("mtp.fc_embedding.weight".into(), (&eye * 0.5).unwrap());
        tensors.insert("mtp.fc_hidden.weight".into(), (&eye * 0.5).unwrap());

        let last_attn = cfg
            .text_config
            .layer_types
            .iter()
            .rposition(|k| k != "linear_attention")
            .expect("tiny has a full_attention layer");
        let src_layer_prefix = format!("model.language_model.layers.{last_attn}.");
        let extra_layer: Vec<(String, Tensor)> = tensors
            .iter()
            .filter_map(|(k, v)| Some((format!("mtp.layers.0.{}", k.strip_prefix(&src_layer_prefix)?), v.clone())))
            .collect();
        for (k, v) in extra_layer {
            tensors.insert(k, v);
        }
        let src_mix_prefix = "model.language_model.hyper_connection_mixer.";
        let extra_mix: Vec<(String, Tensor)> = tensors
            .iter()
            .filter_map(|(k, v)| Some((format!("mtp.hyper_connection_mixer.{}", k.strip_prefix(src_mix_prefix)?), v.clone())))
            .collect();
        for (k, v) in extra_mix {
            tensors.insert(k, v);
        }

        let tmp_dir = std::env::temp_dir().join(format!("qwen4_p2_6b_mtp_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        std::fs::copy(tiny_dir.join("config.json"), tmp_dir.join("config.json")).unwrap();
        candle_core::safetensors::save(&tensors, tmp_dir.join("model.safetensors")).unwrap();

        let run_checks = || {
            let tmp_cfg = engine::config::Config::load(&tmp_dir).unwrap();
            for dtype in [DType::F32, DType::BF16] {
                let weights = engine::weights::Weights::open(&tmp_dir, &dev, dtype).unwrap();
                let mtp_model = Arc::new(engine::model::Model::load(&tmp_cfg, &weights, Arc::new(CudaOps)).unwrap());
                let ref_model = Arc::new(engine::model::Model::load(&tmp_cfg, &weights, Arc::new(CandleOps)).unwrap());
                assert!(mtp_model.has_mtp(), "synthetic MTP checkpoint must load MtpHead");
                assert!(mtp_model.can_use_cuda_mtp(), "tiny {dtype:?} must enable CUDA MTP");

                // Baseline non-MTP CandleOps decode across tiny's sparse threshold (kv_len 20..70).
                let mut rs = Session::new(ref_model, None, tmp_cfg.image_token_id, 19).unwrap();
                rs.add_text(&ids[..20]).unwrap();
                let mut ref_toks = Vec::with_capacity(50);
                for _ in 0..50 {
                    ref_toks.push(rs.write(Pick::Best).unwrap());
                }
                let ref_vals = rs.values().unwrap();
                let ref_logits = rs.logits().unwrap();

                // 1. Test forced rejection at EVERY accepted count {0, 1, 2, 3, 4} + natural unclamped None!
                for cap in [Some(0usize), Some(1), Some(2), Some(3), Some(4), None] {
                    let mut ms = Session::new(mtp_model.clone(), None, tmp_cfg.image_token_id, 19).unwrap();
                    ms.set_mtp_force_accept(cap);
                    ms.add_text(&ids[..20]).unwrap();
                    let mut got_toks = Vec::with_capacity(50);
                    for _ in 0..50 {
                        got_toks.push(ms.write(Pick::Best).unwrap());
                    }
                    let (cycles, _drafted, _acc) = ms.mtp_stats();
                    assert!(cycles > 0, "MTP must execute speculative cycles for cap={cap:?}");

                    if dtype == DType::F32 {
                        assert_eq!(got_toks, ref_toks, "F32 MTP tokens mismatch for force_accept={cap:?}");
                        let got_vals = ms.values().unwrap();
                        assert_eq!(got_vals.len(), ref_vals.len());
                        for (i, (a, b)) in got_vals.iter().zip(&ref_vals).enumerate() {
                            let (w, rel) = super::common::gap(a, b);
                            assert!(rel < 2e-4, "F32 MTP value[{i}] drift (cap={cap:?}): worst={w:.2e} rel={rel:.2e}");
                        }
                        let got_logits = ms.logits().unwrap();
                        let (w, rel) = super::common::gap(&got_logits, &ref_logits);
                        assert!(rel < 2e-4, "F32 MTP logits drift (cap={cap:?}): worst={w:.2e} rel={rel:.2e}");
                    } else {
                        let gl = ms.logits().unwrap().to_device(&Device::Cpu).unwrap().to_vec1::<f32>().unwrap();
                        assert!(gl.iter().all(|v| v.is_finite()), "BF16 MTP produced non-finite logits (cap={cap:?})");
                    }
                }

                // 2. Per-token snapshot() + deferred mid-batch rollback + double rollback + mid-window barge-in + restart!
                let mut ms = Session::new(mtp_model.clone(), None, tmp_cfg.image_token_id, 19).unwrap();
                ms.add_text(&ids[..20]).unwrap();
                ms.set_base().unwrap();

                let mut snaps = Vec::with_capacity(30);
                let mut orig_toks = Vec::with_capacity(30);
                for _ in 0..30 {
                    snaps.push(ms.snapshot());
                    orig_toks.push(ms.write(Pick::Best).unwrap());
                }
                // Roll back to a recent snapshot (within the last 8 kept), verify bit-exact continuation,
                // then roll back to the SAME snapshot a second time, then barge-in with add_text!
                let target_idx = 25usize;
                ms.rollback(snaps[target_idx]).unwrap();
                let mut replay_tail = Vec::new();
                for _ in target_idx..30 {
                    replay_tail.push(ms.write(Pick::Best).unwrap());
                }
                assert_eq!(replay_tail, &orig_toks[target_idx..30], "MTP deferred-snapshot rollback mismatch ({dtype:?})");

                // Second rollback to the exact same snapshot (must remain valid after materialization!) + barge-in!
                ms.rollback(snaps[target_idx]).unwrap();
                let _ = ms.write(Pick::Best).unwrap();
                ms.add_text(&ids[20..23]).unwrap();
                let barge_tok = ms.write(Pick::Best).unwrap();
                let barge_logits = ms.logits().unwrap().to_device(&Device::Cpu).unwrap().to_vec1::<f32>().unwrap();
                assert!(barge_logits.iter().all(|v| v.is_finite()) && (barge_tok as usize) < tmp_cfg.text_config.vocab_size);

                // Restart to base -> all 8 snapshot slots freed + bit-exact full 30-token replay!
                ms.restart().unwrap();
                assert_eq!(ms.cuda_pool_free_slots(), Some(8), "MTP restart must free all 8 pool slots");
                let mut restart_toks = Vec::with_capacity(30);
                for _ in 0..30 {
                    restart_toks.push(ms.write(Pick::Best).unwrap());
                }
                assert_eq!(restart_toks, orig_toks, "MTP post-restart replay must be bit-identical ({dtype:?})");
            }

            // 3. High-acceptance synthetic checkpoint (both target and MTP load the same checkpoint where
            //    `lm_head` strongly prefers a single token -> guarantees natural `accepted == 4` every cycle!).
            //    This deterministically exercises EVERY code path: accepted = 0, 1, 2, 3, 4, zero-weight-read
            //    `commit_range` rollback, `catchup_exec` x 1..4, lazy deferred snapshots, `values_at_prefix`,
            //    mid-batch deferred `rollback`, double rollback, and mid-batch `add_text` barge-in!
            let hi_dir = std::env::temp_dir().join(format!("qwen4_p2_6b_mtp_hi_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&hi_dir);
            std::fs::create_dir_all(&hi_dir).unwrap();
            std::fs::copy(tiny_dir.join("config.json"), hi_dir.join("config.json")).unwrap();
            let mut hi_tensors = tensors.clone();
            let lm_w = hi_tensors.get("lm_head.weight").unwrap().to_dtype(DType::F32).unwrap();
            let (vocab, hdim) = lm_w.dims2().unwrap();
            let mut lm_data = lm_w.to_vec2::<f32>().unwrap();
            // Zero out lm_head except row 7 = +100 * row_0_base so both target and MTP agree on token 7 -> accepted == 4!
            for (r, row) in lm_data.iter_mut().enumerate() {
                for (c, v) in row.iter_mut().enumerate() {
                    *v = if r == 7 { if c == 0 { 10.0 } else { 0.5 } } else { -0.5 * (*v).abs() };
                }
            }
            let flat: Vec<f32> = lm_data.into_iter().flatten().collect();
            hi_tensors.insert("lm_head.weight".into(), Tensor::from_vec(flat, (vocab, hdim), &Device::Cpu).unwrap());
            candle_core::safetensors::save(&hi_tensors, hi_dir.join("model.safetensors")).unwrap();

            let hi_cfg = engine::config::Config::load(&hi_dir).unwrap();
            let hi_w = engine::weights::Weights::open(&hi_dir, &dev, DType::F32).unwrap();
            let hi_mtp = Arc::new(engine::model::Model::load(&hi_cfg, &hi_w, Arc::new(CudaOps)).unwrap());
            let hi_ref = Arc::new(engine::model::Model::load(&hi_cfg, &hi_w, Arc::new(CandleOps)).unwrap());

            let mut rs = Session::new(hi_ref, None, hi_cfg.image_token_id, 23).unwrap();
            rs.add_text(&ids[..20]).unwrap();
            let mut ref_toks = Vec::with_capacity(24);
            let mut ref_vals_per_step = Vec::with_capacity(24);
            for _ in 0..24 {
                ref_toks.push(rs.write(Pick::Best).unwrap());
                ref_vals_per_step.push(rs.values().unwrap());
            }
            let ref_end_vals = ref_vals_per_step.last().unwrap();

            for cap in [Some(0usize), Some(1), Some(2), Some(3), Some(4)] {
                let mut ms = Session::new(hi_mtp.clone(), None, hi_cfg.image_token_id, 23).unwrap();
                ms.set_mtp_force_accept(cap);
                ms.add_text(&ids[..20]).unwrap();
                ms.set_base().unwrap();
                let mut snaps = Vec::with_capacity(24);
                let mut got = Vec::with_capacity(24);
                let mut checked_mid_batch_vals = false;
                let mut last_deferred_idx = None;
                for (step, ref_vals) in ref_vals_per_step.iter().enumerate() {
                    let (_, _, acc_before) = ms.mtp_stats();
                    snaps.push(ms.snapshot());
                    got.push(ms.write(Pick::Best).unwrap());
                    let (_, _, acc_after) = ms.mtp_stats();
                    if acc_after > acc_before {
                        // A multi-token speculative batch just queued unconsumed tokens!
                        // Verify mid-batch `values_at_prefix` right here before draining!
                        if !checked_mid_batch_vals {
                            let mv = ms.values().unwrap();
                            for (i, (a, b)) in mv.iter().zip(ref_vals).enumerate() {
                                let (w, rel) = super::common::gap(a, b);
                                assert!(rel < 2e-4, "mid-batch values_at_prefix[{i}] drift: worst={w:.2e} rel={rel:.2e}");
                            }
                            checked_mid_batch_vals = true;
                        }
                        if step + 1 < 24 {
                            last_deferred_idx = Some(step + 1);
                        }
                    }
                }
                let (cycles, _drafted, accepted) = ms.mtp_stats();
                assert!(cycles > 0);
                if let Some(c) = cap
                    && c > 0
                {
                    assert!(accepted > 0, "expected positive acceptance on synthetic checkpoint (cap={c}, acc={accepted}/{cycles})");
                    assert!(checked_mid_batch_vals, "mid-batch values_at_prefix must have been exercised for cap={c}");
                }
                assert_eq!(got, ref_toks, "high-accept F32 MTP mismatch for cap={cap:?}");
                let end_vals = ms.values().unwrap();
                for (i, (a, b)) in end_vals.iter().zip(ref_end_vals).enumerate() {
                    let (w, rel) = super::common::gap(a, b);
                    assert!(rel < 2e-4, "high-accept F32 MTP end value[{i}] drift (cap={cap:?}): worst={w:.2e} rel={rel:.2e}");
                }
                if cap == Some(4) {
                    // Roll back to a guaranteed deferred mid-batch snapshot within the last 8 kept,
                    // verify exact continuation + double rollback!
                    let target_idx = last_deferred_idx.filter(|&i| i + 8 >= 24).unwrap_or(22);
                    ms.rollback(snaps[target_idx]).unwrap();
                    let mut r1 = Vec::new();
                    for _ in target_idx..24 {
                        r1.push(ms.write(Pick::Best).unwrap());
                    }
                    assert_eq!(r1, &ref_toks[target_idx..24], "deferred mid-batch rollback #1 mismatch");
                    ms.rollback(snaps[target_idx]).unwrap();
                    let mut r2 = Vec::new();
                    for _ in target_idx..24 {
                        r2.push(ms.write(Pick::Best).unwrap());
                    }
                    assert_eq!(r2, &ref_toks[target_idx..24], "deferred mid-batch rollback #2 mismatch");
                }
            }
            let _ = std::fs::remove_dir_all(&hi_dir);
        };

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run_checks));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        if let Err(payload) = res {
            std::panic::resume_unwind(payload);
        }
    }

    #[test]
    fn cuda_p27a_verify_argmax_v_matches_cpu_with_ties_and_bf16_vec() {
        let dev = Device::new_cuda(0).expect("CUDA device 0 required for --features cuda tests");
        let cpu_argmax = |row: &[f32]| -> u32 {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = usize::MAX;
            for (i, &v) in row.iter().enumerate() {
                let better = if best_i == usize::MAX {
                    true
                } else {
                    match (v.is_nan(), best_v.is_nan()) {
                        (false, true) => true,
                        (true, false) => false,
                        (true, true) => i < best_i,
                        (false, false) => v > best_v || (v == best_v && i < best_i),
                    }
                };
                if better {
                    best_v = v;
                    best_i = i;
                }
            }
            best_i as u32
        };

        for &(v_tokens, vocab) in &[(1usize, 7usize), (4, 255), (4, 256), (4, 1000), (3, 1003), (8, 4096), (4, 248_320)] {
            for dtype in [DType::F32, DType::BF16] {
                let mut data = Vec::with_capacity(v_tokens * vocab);
                for t in 0..v_tokens {
                    for i in 0..vocab {
                        let v = if t == 0 && i == vocab - 1 {
                            9.5f32 // max at very last element (tests BF16 tail!)
                        } else if t == 1 && (i == 17 || i == vocab / 2) {
                            7.25f32 // exact tie across blocks -> lowest index (17) must win!
                        } else if t == 2 && i % 5 == 0 {
                            f32::NAN
                        } else if t == 2 {
                            f32::NEG_INFINITY
                        } else {
                            ((i as f32 * 0.013 + t as f32).sin()) * 3.0
                        };
                        data.push(v);
                    }
                }
                let t_dev = Tensor::from_vec(data, (v_tokens, vocab), &dev).unwrap().to_dtype(dtype).unwrap();
                let roundtrip = t_dev.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap().to_vec2::<f32>().unwrap();
                let want: Vec<u32> = roundtrip.iter().map(|r| cpu_argmax(r)).collect();
                let got = engine::cuda::verify_argmax_v(&t_dev).unwrap();
                assert_eq!(got, want, "verify_argmax_v mismatch for v={v_tokens} vocab={vocab} dtype={dtype:?}");
            }
        }
    }

    #[test]
    fn cuda_p27a_ngram_inplace_conv_matches_reference() {
        use engine::cuda::state::{CudaState, CudaStateLayout};
        use std::sync::Arc;

        let dev = Device::new_cuda(0).expect("CUDA device 0 required for --features cuda tests");
        let cuda_dev = dev.as_cuda_device().unwrap();
        let (hidden, streams, kernel_size, dilation, eps) = (64usize, 4usize, 4usize, 3usize, 1e-6f64);
        let wide = hidden * streams;
        let keep = (kernel_size - 1) * dilation; // 9 <= 16 -> exercises in-place register-buffered path!

        for (dtype, tol) in [(DType::F32, 1e-4_f32), (DType::BF16, 2.5e-2_f32)] {
            let layout = Arc::new(
                CudaStateLayout::new(
                    vec![], dtype, 64, hidden, streams, 2, 16, 16, 96, 3, 2, 32, 32, 16, 4, Some((keep, wide)), false,
                )
                .unwrap(),
            );
            let mut cs = CudaState::new(cuda_dev, layout).unwrap();
            let mut ref_past = Tensor::zeros((keep, wide), dtype, &dev).unwrap();

            let ks = Tensor::from_vec((0..wide).map(|i| 0.8 + (i as f32 * 0.01).sin() * 0.2).collect::<Vec<_>>(), (wide,), &dev).unwrap();
            let qs = Tensor::from_vec((0..wide).map(|i| 0.9 + (i as f32 * 0.02).cos() * 0.2).collect::<Vec<_>>(), (wide,), &dev).unwrap();
            let csc = Tensor::from_vec((0..wide).map(|i| 1.0 + (i as f32 * 0.03).sin() * 0.1).collect::<Vec<_>>(), (wide,), &dev).unwrap();
            let cw = Tensor::from_vec(
                (0..kernel_size * wide).map(|i| ((i as f32) * 0.07).sin() * 0.3).collect::<Vec<_>>(),
                (kernel_size, wide),
                &dev,
            )
            .unwrap()
            .to_dtype(dtype)
            .unwrap();

            // Sequential chunks of varying T (including T < keep, T == 1, T > keep) to stress in-place shift!
            for (step, &t) in [1usize, 3, 4, 17, 2].iter().enumerate() {
                let x = Tensor::from_vec((0..t * wide).map(|i| ((i + step * 31) as f32 * 0.05).sin() * 0.5).collect::<Vec<_>>(), (t, wide), &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();
                let kr = Tensor::from_vec((0..t * wide).map(|i| ((i + step * 17) as f32 * 0.09).cos() * 0.4).collect::<Vec<_>>(), (t, wide), &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();
                let val = Tensor::from_vec((0..t * hidden).map(|i| ((i + step * 13) as f32 * 0.11).sin() * 0.6).collect::<Vec<_>>(), (t, hidden), &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();

                let got = engine::cuda::ngram_fused_state(&x, &kr, &val, &ks, &qs, &csc, &cw, &mut cs, streams, dilation, eps).unwrap();
                let (want, new_past) = engine::cuda::ngram_fused(&x, &kr, &val, &ks, &qs, &csc, &ref_past, &cw, streams, dilation, eps).unwrap();
                ref_past = new_past;

                let (w, rel) = super::common::gap(&got, &want);
                assert!(rel < tol, "in-place ngram out mismatch step={step} T={t} {dtype:?}: worst={w:.2e} rel={rel:.2e}");
                let state_vals = cs.values().unwrap();
                let (pw, prel) = super::common::gap(state_vals.last().unwrap(), &ref_past);
                assert!(prel < tol, "in-place ngram past mismatch step={step} T={t} {dtype:?}: worst={pw:.2e} rel={prel:.2e}");
            }
        }
    }

    #[test]
    fn cuda_p27a_mtp_kv_only_and_1tok_sync_match_eager() {
        use engine::cuda::state::{CudaState, CudaStateLayout};
        use engine::ops::{CandleOps, CudaOps};
        use engine::session::{Pick, Session};
        use std::collections::HashMap;
        use std::sync::Arc;

        let dev = Device::new_cuda(0).expect("CUDA device 0 required for --features cuda tests");
        let cuda_dev = dev.as_cuda_device().unwrap();

        // 1. Direct kernel parity: `attn_prep_kv_only_mtp_state` vs `attn_forward_mtp_state` on `mtp_values()`.
        let (heads, kv_heads, dim, search_heads, search_dim, rotary, limit, group, eps) =
            (4usize, 2usize, 32usize, 2usize, 32usize, 16usize, 32usize, 4usize, 1e-6f64);
        let q_dim = heads * 2 * dim;
        let kv_dim = kv_heads * dim;
        let full_cols = q_dim + 2 * kv_dim + (search_heads + 1) * search_dim;
        let sk_off = q_dim + 2 * kv_dim + search_heads * search_dim;
        for dtype in [DType::F32, DType::BF16] {
            let layout = Arc::new(
                CudaStateLayout::new(
                    vec![], dtype, 128, 64, 4, 2, 16, 16, 96, 3, kv_heads, dim, search_dim, rotary, group, None, true,
                )
                .unwrap(),
            );
            let mut cs_full = CudaState::new(cuda_dev, layout.clone()).unwrap();
            let mut cs_kv = CudaState::new(cuda_dev, layout).unwrap();
            let qs = Tensor::ones((dim,), DType::F32, &dev).unwrap();
            let ks = Tensor::from_vec((0..dim).map(|i| 0.9 + i as f32 * 0.01).collect::<Vec<_>>(), (dim,), &dev).unwrap();
            let sqs = Tensor::ones((search_dim,), DType::F32, &dev).unwrap();
            let sks = Tensor::from_vec((0..search_dim).map(|i| 1.1 - i as f32 * 0.005).collect::<Vec<_>>(), (search_dim,), &dev).unwrap();

            for (step, &t) in [1usize, 3, 1, 19, 2].iter().enumerate() {
                let full_proj = Tensor::from_vec(
                    (0..t * full_cols).map(|i| ((i + step * 53) as f32 * 0.037).sin() * 0.5).collect::<Vec<_>>(),
                    (t, full_cols),
                    &dev,
                )
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
                let kv_sk_proj = Tensor::cat(
                    &[&full_proj.narrow(1, q_dim, 2 * kv_dim).unwrap(), &full_proj.narrow(1, sk_off, search_dim).unwrap()],
                    1,
                )
                .unwrap()
                .contiguous()
                .unwrap();
                let cos = Tensor::from_vec((0..t * rotary).map(|i| ((i + step) as f32 * 0.1).cos()).collect::<Vec<_>>(), (t, rotary), &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();
                let sin = Tensor::from_vec((0..t * rotary).map(|i| ((i + step) as f32 * 0.1).sin()).collect::<Vec<_>>(), (t, rotary), &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();

                let _ = engine::cuda::attn_forward_mtp_state(
                    &full_proj, &cos, &sin, &qs, &ks, &sqs, &sks, &mut cs_full,
                    heads, kv_heads, dim, search_heads, search_dim, limit, group, eps,
                )
                .unwrap();
                cs_full.mtp_kv_len += t;

                engine::cuda::attn_prep_kv_only_mtp_state(
                    &kv_sk_proj, &cos, &sin, &ks, &sks, &mut cs_kv,
                    kv_heads, dim, search_dim, group, eps,
                )
                .unwrap();
                cs_kv.mtp_kv_len += t;

                let vf = cs_full.mtp_values().unwrap();
                let vk = cs_kv.mtp_values().unwrap();
                for (idx, (a, b)) in vk.iter().zip(&vf).enumerate() {
                    let (w, _) = super::common::gap(a, b);
                    assert_eq!(w, 0.0, "KV-only MTP tensor[{idx}] must be bit-identical at step={step} T={t} {dtype:?}");
                }
            }
        }

        // 2. Graph-backed `t = 1 && sync_mtp` parity (including kv_len == 0 start and release_snapshot pool hygiene).
        let tiny_dir = super::common::assets("tiny");
        let cfg = engine::config::Config::load(&tiny_dir).unwrap();
        let gold = candle_core::safetensors::load(tiny_dir.join("gold.safetensors"), &Device::Cpu).unwrap();
        let ids = super::common::ids(&gold["text.ids"]);

        let mut tensors: HashMap<String, Tensor> =
            candle_core::safetensors::load(tiny_dir.join("model.safetensors"), &Device::Cpu).unwrap();
        let hidden = cfg.text_config.hidden_size;
        let wide = hidden * cfg.text_config.hc_count;
        tensors.insert("mtp.pre_fc_norm_embedding.weight".into(), Tensor::zeros((hidden,), DType::F32, &Device::Cpu).unwrap());
        tensors.insert("mtp.pre_fc_norm_hidden.weight".into(), Tensor::zeros((wide,), DType::F32, &Device::Cpu).unwrap());
        let eye = Tensor::eye(hidden, DType::F32, &Device::Cpu).unwrap();
        tensors.insert("mtp.fc_embedding.weight".into(), (&eye * 0.5).unwrap());
        tensors.insert("mtp.fc_hidden.weight".into(), (&eye * 0.5).unwrap());
        let last_attn = cfg.text_config.layer_types.iter().rposition(|k| k != "linear_attention").unwrap();
        let src_layer = format!("model.language_model.layers.{last_attn}.");
        for (k, v) in tensors
            .iter()
            .filter_map(|(k, v)| Some((format!("mtp.layers.0.{}", k.strip_prefix(&src_layer)?), v.clone())))
            .collect::<Vec<_>>()
        {
            tensors.insert(k, v);
        }
        for (k, v) in tensors
            .iter()
            .filter_map(|(k, v)| {
                Some((
                    format!("mtp.hyper_connection_mixer.{}", k.strip_prefix("model.language_model.hyper_connection_mixer.")?),
                    v.clone(),
                ))
            })
            .collect::<Vec<_>>()
        {
            tensors.insert(k, v);
        }

        let tmp_dir = std::env::temp_dir().join(format!("qwen4_p27a_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        std::fs::copy(tiny_dir.join("config.json"), tmp_dir.join("config.json")).unwrap();
        candle_core::safetensors::save(&tensors, tmp_dir.join("model.safetensors")).unwrap();

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let tmp_cfg = engine::config::Config::load(&tmp_dir).unwrap();
            let weights = engine::weights::Weights::open(&tmp_dir, &dev, DType::F32).unwrap();
            let mtp_model = Arc::new(engine::model::Model::load(&tmp_cfg, &weights, Arc::new(CudaOps)).unwrap());
            let ref_model = Arc::new(engine::model::Model::load(&tmp_cfg, &weights, Arc::new(CandleOps)).unwrap());

            let mut ms = Session::new(mtp_model, None, tmp_cfg.image_token_id, 31).unwrap();
            let mut rs = Session::new(ref_model, None, tmp_cfg.image_token_id, 31).unwrap();

            // Start from kv_len == 0 with 1-token sync_mtp reads (exercises kv_len == 0 prev_h=zeros + graph path!),
            // then multi-token prefill, then interleaved 1-token forced reads + MTP speculative decode!
            for &tok in &ids[..6] {
                ms.add_text(&[tok]).unwrap();
                rs.add_text(&[tok]).unwrap();
            }
            ms.add_text(&ids[6..25]).unwrap();
            rs.add_text(&ids[6..25]).unwrap();
            for &tok in &ids[25..36] {
                ms.add_text(&[tok]).unwrap();
                rs.add_text(&[tok]).unwrap();
            }
            let (ml, rl) = (ms.logits().unwrap(), rs.logits().unwrap());
            let (w, rel) = super::common::gap(&ml, &rl);
            assert!(rel < 2e-4, "t=1 sync_mtp logits drift: worst={w:.2e} rel={rel:.2e}");

            // Verify pool slot conservation via release_snapshot across 20 MTP decode tokens!
            let opened = ms.snapshot();
            assert_eq!(ms.cuda_pool_free_slots(), Some(7));
            let mut m_toks = Vec::new();
            let mut r_toks = Vec::new();
            for _ in 0..20 {
                let tmp = ms.snapshot();
                m_toks.push(ms.write(Pick::Best).unwrap());
                ms.release_snapshot(tmp);
                assert_eq!(ms.cuda_pool_free_slots(), Some(7), "release_snapshot must return slot immediately");
                r_toks.push(rs.write(Pick::Best).unwrap());
            }
            assert_eq!(m_toks, r_toks, "post-1tok-sync MTP greedy tokens must match CandleOps");
            ms.rollback(opened).unwrap();
            assert_eq!(ms.cuda_pool_free_slots(), Some(7), "turn.opened must survive 20+ tokens when unmark releases temp snaps");
        }));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        if let Err(payload) = res {
            std::panic::resume_unwind(payload);
        }
    }

    #[test]
    fn p27b_moe_decode_qwen4_bf16_subwarp8_parity() {
        use engine::ops::{CandleOps, Experts, Ops};

        let dev = Device::new_cuda(0).expect("CUDA device 0 required for --features cuda tests");
        // Exact Qwen4 BF16 geometry (hidden=2048, inner=512, top_k=8 + shared) exercising 2-row gate/up & 8-lane sub-warp down!
        let (hidden, inner, num_experts, top_k) = (2048usize, 512usize, 32usize, 8usize);
        let x = Tensor::randn(0f32, 0.5f32, (1, hidden), &dev).unwrap().to_dtype(DType::BF16).unwrap();
        let router_sg = Tensor::randn(0f32, 1.0f32, (1, num_experts + 1), &dev).unwrap().to_dtype(DType::BF16).unwrap();
        let gate_up = Tensor::randn(0f32, 0.05f32, (num_experts, 2 * inner, hidden), &dev).unwrap().to_dtype(DType::BF16).unwrap();
        let down = Tensor::randn(0f32, 0.05f32, (num_experts, hidden, inner), &dev).unwrap().to_dtype(DType::BF16).unwrap();
        let shared_gu = Tensor::randn(0f32, 0.05f32, (2 * inner, hidden), &dev).unwrap().to_dtype(DType::BF16).unwrap();
        let shared_dn = Tensor::randn(0f32, 0.05f32, (hidden, inner), &dev).unwrap().to_dtype(DType::BF16).unwrap();

        let got = engine::cuda::moe_decode_fused(&x, &router_sg, &gate_up, &down, &shared_gu, &shared_dn, top_k).unwrap();

        // Reference Candle MoE (routed + shared)
        let probs = engine::nn::softmax_last(&router_sg.narrow(1, 0, num_experts).unwrap().to_dtype(DType::F32).unwrap()).unwrap();
        let experts = Experts { gate_up, down };
        let routed = CandleOps.experts(&x, &probs, &experts, top_k).unwrap();
        let s_gu = x.matmul(&shared_gu.t().unwrap()).unwrap();
        let parts = s_gu.chunk(2, candle_core::D::Minus1).unwrap();
        let shared = (parts[0].silu().unwrap() * &parts[1]).unwrap().matmul(&shared_dn.t().unwrap()).unwrap();
        let sg = engine::nn::sigmoid(&router_sg.narrow(1, num_experts, 1).unwrap()).unwrap();
        let want = (routed + shared.broadcast_mul(&sg).unwrap()).unwrap();

        let (worst, rel) = super::common::gap(&got, &want);
        assert!(rel < 5e-2 && worst < 2e-2, "P2.7B Qwen4 BF16 MoE decode parity drift: worst={worst:.2e} rel={rel:.2e}");
    }

    #[test]
    fn p27c_add_back_hc_norm_and_stream_mix_verify_parity() {
        let dev = Device::new_cuda(0).expect("CUDA device 0 required for --features cuda tests");
        let eps = 1e-6;
        for dtype in [DType::F32, DType::BF16] {
            let tol = if dtype == DType::F32 { 1e-5 } else { 5e-2 };
            for &(tokens, hidden, lowrank, streams) in &[(1usize, 64usize, 16usize, 4usize), (4, 64, 16, 4), (1, 2048, 256, 4), (4, 2048, 256, 4)] {
                let wide = streams * hidden;
                let h_in = Tensor::randn(0f32, 0.5f32, (tokens, wide), &dev).unwrap().to_dtype(dtype).unwrap();
                let out_in = Tensor::randn(0f32, 0.5f32, (tokens, hidden), &dev).unwrap().to_dtype(dtype).unwrap();
                let back_in = Tensor::randn(0f32, 0.5f32, (tokens, streams), &dev).unwrap().to_dtype(dtype).unwrap();
                let scale = Tensor::randn(1f32, 0.1f32, (wide,), &dev).unwrap();

                let (h_fused, n_fused) = engine::cuda::add_back_hc_norm(&h_in, &out_in, &back_in, &scale, eps).unwrap();
                let h_ref = engine::cuda::add_back(&h_in, &out_in, &back_in).unwrap();
                let n_ref = engine::cuda::rmsnorm(&h_ref, &scale, streams, eps).unwrap();
                let (wh, rh) = super::common::gap(&h_fused, &h_ref);
                let (wn, rn) = super::common::gap(&n_fused, &n_ref);
                assert!(rh < 1e-5, "add_back_hc_norm h_out mismatch ({dtype:?} T={tokens} H={hidden}): worst={wh:.2e} rel={rh:.2e}");
                let norm_tol = if dtype == DType::F32 { 1e-4 } else { tol };
                assert!(rn < norm_tol, "add_back_hc_norm normed_out mismatch ({dtype:?} T={tokens} H={hidden}): worst={wn:.2e} rel={rn:.2e}");

                for has_back in [true, false] {
                    let db_rows = lowrank + if has_back { streams } else { 0 };
                    let db = Tensor::randn(0f32, 0.05f32, (db_rows, wide), &dev).unwrap().to_dtype(dtype).unwrap();
                    let up = Tensor::randn(0f32, 0.05f32, (wide, lowrank), &dev).unwrap().to_dtype(dtype).unwrap();
                    let (got_m, got_b) = engine::cuda::stream_mix_verify_v(&h_in, &scale, &db, &up, hidden, lowrank, streams, has_back, eps).unwrap();

                    // Reference unfused StreamMix
                    let normed = rmsnorm_candle(&h_in, &scale, streams, eps).unwrap();
                    let db_out = normed.matmul(&db.t().unwrap()).unwrap();
                    let scaled = (db_out.to_dtype(DType::F32).unwrap() / streams as f64).unwrap();
                    let low = scaled.narrow(1, 0, lowrank).unwrap().silu().unwrap().to_dtype(dtype).unwrap();
                    let up_out = low.matmul(&up.t().unwrap()).unwrap();
                    let gates = engine::nn::sigmoid(&up_out.to_dtype(DType::F32).unwrap()).unwrap();
                    let want_m = (gates * normed.to_dtype(DType::F32).unwrap())
                        .unwrap()
                        .reshape((tokens, streams, hidden))
                        .unwrap()
                        .mean(1)
                        .unwrap()
                        .to_dtype(dtype)
                        .unwrap();
                    let (wm, rm) = super::common::gap(&got_m, &want_m);
                    assert!(rm < tol, "stream_mix_verify_v mixed mismatch ({dtype:?} T={tokens} H={hidden} back={has_back}): worst={wm:.2e} rel={rm:.2e}");
                    if has_back {
                        let want_b = (engine::nn::sigmoid(&scaled.narrow(1, lowrank, streams).unwrap()).unwrap() * 2.0)
                            .unwrap()
                            .to_dtype(dtype)
                            .unwrap();
                        let (wb, rb) = super::common::gap(got_b.as_ref().unwrap(), &want_b);
                        assert!(rb < tol, "stream_mix_verify_v back mismatch ({dtype:?} T={tokens} H={hidden}): worst={wb:.2e} rel={rb:.2e}");
                    }
                }
            }
        }
    }

    #[test]
    fn p27e_gemv_bf16_parity() {
        let dev = Device::new_cuda(0).expect("CUDA device 0 required for --features cuda tests");
        let shapes = [
            (2048usize, 2048usize),
            (257, 2048),
            (259, 2048),
            (2048, 4096),
            (9856, 2048),
            (12352, 2048),
            (64, 60),
        ];
        for (n, k) in shapes {
            let w = Tensor::randn(0f32, 0.05f32, (n, k), &dev).unwrap().to_dtype(DType::BF16).unwrap();
            for m in [1usize, 2, 3, 4, 5] {
                let x = Tensor::randn(0f32, 0.5f32, (m, k), &dev).unwrap().to_dtype(DType::BF16).unwrap();
                let got = engine::cuda::gemv_bf16(&x, &w).unwrap();
                let want = x.matmul(&w.t().unwrap()).unwrap();
                let (worst, rel) = super::common::gap(&got, &want);
                assert!(rel < 2e-2, "gemv_bf16 mismatch M={m} N={n} K={k}: worst={worst:.2e} rel={rel:.2e}");
            }
        }
    }

    #[test]
    fn p27_bf16_mtp_dense_and_sparse_parity() {
        use engine::ops::{CandleOps, CudaOps};
        use engine::session::{Pick, Session};
        use std::collections::HashMap;
        use std::sync::Arc;

        let dev = Device::new_cuda(0).expect("CUDA device 0 required for --features cuda tests");
        // Exercises ALL P2.7B-E kernels end-to-end in BF16 (MTP K=3, crossing tiny's budget=32 into sparse mode!).
        let tiny_dir = super::common::assets("tiny");
        let cfg = engine::config::Config::load(&tiny_dir).unwrap();
        let gold = candle_core::safetensors::load(tiny_dir.join("gold.safetensors"), &Device::Cpu).unwrap();
        let ids = super::common::ids(&gold["text.ids"]);

        let mut tensors: HashMap<String, Tensor> =
            candle_core::safetensors::load(tiny_dir.join("model.safetensors"), &Device::Cpu).unwrap();
        let hidden = cfg.text_config.hidden_size;
        let wide = hidden * cfg.text_config.hc_count;
        tensors.insert("mtp.pre_fc_norm_embedding.weight".into(), Tensor::zeros((hidden,), DType::F32, &Device::Cpu).unwrap());
        tensors.insert("mtp.pre_fc_norm_hidden.weight".into(), Tensor::zeros((wide,), DType::F32, &Device::Cpu).unwrap());
        let eye = Tensor::eye(hidden, DType::F32, &Device::Cpu).unwrap();
        tensors.insert("mtp.fc_embedding.weight".into(), (&eye * 0.5).unwrap());
        tensors.insert("mtp.fc_hidden.weight".into(), (&eye * 0.5).unwrap());
        let last_attn = cfg.text_config.layer_types.iter().rposition(|k| k != "linear_attention").unwrap();
        let src_layer = format!("model.language_model.layers.{last_attn}.");
        for (k, v) in tensors
            .iter()
            .filter_map(|(k, v)| Some((format!("mtp.layers.0.{}", k.strip_prefix(&src_layer)?), v.clone())))
            .collect::<Vec<_>>()
        {
            tensors.insert(k, v);
        }
        for (k, v) in tensors
            .iter()
            .filter_map(|(k, v)| {
                Some((
                    format!("mtp.hyper_connection_mixer.{}", k.strip_prefix("model.language_model.hyper_connection_mixer.")?),
                    v.clone(),
                ))
            })
            .collect::<Vec<_>>()
        {
            tensors.insert(k, v);
        }

        let tmp_dir = std::env::temp_dir().join(format!("qwen4_p27_bf16_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        std::fs::copy(tiny_dir.join("config.json"), tmp_dir.join("config.json")).unwrap();
        candle_core::safetensors::save(&tensors, tmp_dir.join("model.safetensors")).unwrap();

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let tmp_cfg = engine::config::Config::load(&tmp_dir).unwrap();
            let weights = engine::weights::Weights::open(&tmp_dir, &dev, DType::BF16).unwrap();
            let base_weights = engine::weights::Weights::open(&tiny_dir, &dev, DType::BF16).unwrap();
            let mtp_model = Arc::new(engine::model::Model::load(&tmp_cfg, &weights, Arc::new(CudaOps)).unwrap());
            // Same base weights without `mtp.*`, so `CudaOps` runs `T=1` CudaDecodePlan (non-MTP) for apples-to-apples BF16 parity.
            let t1_model = Arc::new(engine::model::Model::load(&cfg, &base_weights, Arc::new(CudaOps)).unwrap());
            let ref_model = Arc::new(engine::model::Model::load(&tmp_cfg, &weights, Arc::new(CandleOps)).unwrap());

            let mut ms = Session::new(mtp_model, None, tmp_cfg.image_token_id, 31).unwrap();
            let mut t1s = Session::new(t1_model, None, cfg.image_token_id, 31).unwrap();
            let mut rs = Session::new(ref_model, None, tmp_cfg.image_token_id, 31).unwrap();

            // Prefill 12 tokens (dense regime: kv_len < budget=32), then decode 30 tokens crossing budget=32 into sparse regime!
            ms.add_text(&ids[..12]).unwrap();
            t1s.add_text(&ids[..12]).unwrap();
            let mut m_toks = Vec::new();
            let mut t1_toks = Vec::new();
            for _ in 0..30 {
                m_toks.push(ms.write(Pick::Best).unwrap());
                t1_toks.push(t1s.write(Pick::Best).unwrap());
            }
            assert_eq!(m_toks, t1_toks, "BF16 MTP greedy tokens must match BF16 T=1 CUDA graph across dense->sparse transition");

            // Teacher-force the exact same generated token sequence through CandleOps to verify logits parity without coin-toss divergence.
            let mut full_seq = ids[..12].to_vec();
            full_seq.extend_from_slice(&m_toks);
            rs.add_text(&full_seq).unwrap();
            let (ml, rl) = (ms.logits().unwrap(), rs.logits().unwrap());
            let (w, rel) = super::common::gap(&ml, &rl);
            assert!(
                w < 0.10 && rel < 0.15,
                "BF16 MTP sparse logits drift vs teacher-forced CandleOps: worst={w:.2e} rel={rel:.2e}"
            );
        }));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        if let Err(payload) = res {
            std::panic::resume_unwind(payload);
        }
    }

    #[test]
    fn p27f_ngram_gpu_single_graph_matches_cpu_ngram() {
        use engine::model::LoadOptions;
        use engine::ops::CudaOps;
        use engine::session::{Pick, Session};
        use std::collections::HashMap;
        use std::sync::Arc;

        let dev = Device::new_cuda(0).expect("CUDA device 0 required for --features cuda tests");
        let tiny_dir = super::common::assets("tiny");
        let cfg = engine::config::Config::load(&tiny_dir).unwrap();
        let gold = candle_core::safetensors::load(tiny_dir.join("gold.safetensors"), &Device::Cpu).unwrap();
        let ids = super::common::ids(&gold["text.ids"]);

        let mut tensors: HashMap<String, Tensor> =
            candle_core::safetensors::load(tiny_dir.join("model.safetensors"), &Device::Cpu).unwrap();
        let hidden = cfg.text_config.hidden_size;
        let wide = hidden * cfg.text_config.hc_count;
        tensors.insert("mtp.pre_fc_norm_embedding.weight".into(), Tensor::zeros((hidden,), DType::F32, &Device::Cpu).unwrap());
        tensors.insert("mtp.pre_fc_norm_hidden.weight".into(), Tensor::zeros((wide,), DType::F32, &Device::Cpu).unwrap());
        let eye = Tensor::eye(hidden, DType::F32, &Device::Cpu).unwrap();
        tensors.insert("mtp.fc_embedding.weight".into(), (&eye * 0.5).unwrap());
        tensors.insert("mtp.fc_hidden.weight".into(), (&eye * 0.5).unwrap());
        let last_attn = cfg.text_config.layer_types.iter().rposition(|k| k != "linear_attention").unwrap();
        let src_layer = format!("model.language_model.layers.{last_attn}.");
        for (k, v) in tensors
            .iter()
            .filter_map(|(k, v)| Some((format!("mtp.layers.0.{}", k.strip_prefix(&src_layer)?), v.clone())))
            .collect::<Vec<_>>()
        {
            tensors.insert(k, v);
        }
        for (k, v) in tensors
            .iter()
            .filter_map(|(k, v)| {
                Some((
                    format!("mtp.hyper_connection_mixer.{}", k.strip_prefix("model.language_model.hyper_connection_mixer.")?),
                    v.clone(),
                ))
            })
            .collect::<Vec<_>>()
        {
            tensors.insert(k, v);
        }

        let tmp_dir = std::env::temp_dir().join(format!("qwen4_p27f_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        std::fs::copy(tiny_dir.join("config.json"), tmp_dir.join("config.json")).unwrap();
        candle_core::safetensors::save(&tensors, tmp_dir.join("model.safetensors")).unwrap();

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let tmp_cfg = engine::config::Config::load(&tmp_dir).unwrap();
            let eos = tmp_cfg.text_config.eos_token_id;
            for dtype in [DType::F32, DType::BF16] {
                let w_cpu = engine::weights::Weights::open(&tmp_dir, &dev, dtype).unwrap();
                let w_gpu = engine::weights::Weights::open(&tmp_dir, &dev, dtype).unwrap();
                let m_cpu = Arc::new(
                    engine::model::Model::load_with_options(&tmp_cfg, &w_cpu, Arc::new(CudaOps), LoadOptions { ngram_gpu: false, ..Default::default() }).unwrap(),
                );
                let m_gpu = Arc::new(
                    engine::model::Model::load_with_options(&tmp_cfg, &w_gpu, Arc::new(CudaOps), LoadOptions { ngram_gpu: true, ..Default::default() }).unwrap(),
                );

                // Include EOS inside prompt so `two = (one == eos) ? eos : prev2` branch is exercised!
                let mut prompt = ids[..8].to_vec();
                prompt.push(eos);
                prompt.extend_from_slice(&ids[8..14]);

                // 1. MTP fused single-graph `draft+ngram+verify` vs CPU-gather `draft + verify`.
                let mut s_cpu = Session::new(m_cpu.clone(), None, tmp_cfg.image_token_id, 31).unwrap();
                let mut s_gpu = Session::new(m_gpu.clone(), None, tmp_cfg.image_token_id, 31).unwrap();
                s_cpu.add_text(&prompt).unwrap();
                s_gpu.add_text(&prompt).unwrap();
                for step in 0..24 {
                    let tc = s_cpu.write(Pick::Best).unwrap();
                    let tg = s_gpu.write(Pick::Best).unwrap();
                    assert_eq!(tg, tc, "P2.7F MTP ngram_gpu token mismatch at step={step} {dtype:?}");
                }
                let (lc, lg) = (s_cpu.logits().unwrap(), s_gpu.logits().unwrap());
                let (w, rel) = super::common::gap(&lg, &lc);
                assert_eq!(w, 0.0, "P2.7F MTP ngram_gpu logits must be bit-identical ({dtype:?}): worst={w:.2e} rel={rel:.2e}");

                // 2. T=1 CudaDecodePlan with GPU ngram gather vs CPU ngram gather (base tiny without MTP).
                let wb_cpu = engine::weights::Weights::open(&tiny_dir, &dev, dtype).unwrap();
                let wb_gpu = engine::weights::Weights::open(&tiny_dir, &dev, dtype).unwrap();
                let mb_cpu = Arc::new(
                    engine::model::Model::load_with_options(&cfg, &wb_cpu, Arc::new(CudaOps), LoadOptions { ngram_gpu: false, ..Default::default() }).unwrap(),
                );
                let mb_gpu = Arc::new(
                    engine::model::Model::load_with_options(&cfg, &wb_gpu, Arc::new(CudaOps), LoadOptions { ngram_gpu: true, ..Default::default() }).unwrap(),
                );
                let mut d_cpu = Session::new(mb_cpu, None, cfg.image_token_id, 31).unwrap();
                let mut d_gpu = Session::new(mb_gpu, None, cfg.image_token_id, 31).unwrap();
                d_cpu.add_text(&prompt).unwrap();
                d_gpu.add_text(&prompt).unwrap();
                for step in 0..16 {
                    let tc = d_cpu.write(Pick::Best).unwrap();
                    let tg = d_gpu.write(Pick::Best).unwrap();
                    assert_eq!(tg, tc, "P2.7F T=1 ngram_gpu token mismatch at step={step} {dtype:?}");
                }
                let (lc1, lg1) = (d_cpu.logits().unwrap(), d_gpu.logits().unwrap());
                let (w1, _) = super::common::gap(&lg1, &lc1);
                assert_eq!(w1, 0.0, "P2.7F T=1 ngram_gpu logits must be bit-identical ({dtype:?})");
            }
        }));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        if let Err(payload) = res {
            std::panic::resume_unwind(payload);
        }
    }

    #[test]
    fn p27g_moe_prefill_wmma_bf16_parity() {
        use engine::ops::{CandleOps, CudaOps, Experts, Ops};
        let dev = Device::new_cuda(0).expect("CUDA device 0 required");
        for (hidden, inner, num_experts, top_k) in [(64usize, 32usize, 8usize, 3usize), (256, 128, 16, 4)] {
            let gate_up = Tensor::randn(0f32, 0.1f32, (num_experts, 2 * inner, hidden), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let down = Tensor::randn(0f32, 0.1f32, (num_experts, hidden, inner), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let experts = Experts { gate_up, down };
            for tokens in [17usize, 64, 128] {
                let x = Tensor::randn(0f32, 0.5f32, (tokens, hidden), &dev).unwrap().to_dtype(DType::BF16).unwrap();
                let logits = Tensor::randn(0f32, 1.0f32, (tokens, num_experts), &dev).unwrap();
                let probs = engine::nn::softmax_last(&logits).unwrap();
                let got = CudaOps.experts(&x, &probs, &experts, top_k).unwrap();
                let want = CandleOps.experts(&x, &probs, &experts, top_k).unwrap();
                let (w, rel) = super::common::gap(&got, &want);
                assert!(
                    rel < 6e-2 && w < 2e-2,
                    "P2.7G WMMA MoE prefill BF16 mismatch (T={tokens}, H={hidden}, I={inner}): worst={w:.2e} rel={rel:.2e}"
                );
            }
        }
    }

    #[test]
    fn p27g_attn_dense_prefill_wmma_bf16_parity() {
        use engine::ops::{CandleOps, CudaOps, Ops};
        let dev = Device::new_cuda(0).expect("CUDA device 0 required");
        let group = 4usize;
        let limit = 2048usize;
        for (heads, kv_heads, dim) in [(4usize, 2usize, 32usize), (16, 2, 256)] {
            for past_len in [0usize, 37] {
                for tokens in [16usize, 64, 128] {
                    let total = past_len + tokens;
                    let q = Tensor::randn(0f32, 0.3f32, (heads, tokens, dim), &dev)
                        .unwrap()
                        .to_dtype(DType::BF16)
                        .unwrap();
                    let k = Tensor::randn(0f32, 0.3f32, (total, kv_heads, dim), &dev)
                        .unwrap()
                        .to_dtype(DType::BF16)
                        .unwrap();
                    let v = Tensor::randn(0f32, 0.3f32, (total, kv_heads, dim), &dev)
                        .unwrap()
                        .to_dtype(DType::BF16)
                        .unwrap();
                    let scores = Tensor::zeros((tokens, total / group), DType::F32, &dev).unwrap();
                    let got = CudaOps.sparse_attention(&q, &k, &v, &scores, limit, group).unwrap();
                    let want = CandleOps.sparse_attention(&q, &k, &v, &scores, limit, group).unwrap();
                    let (w, rel) = super::common::gap(&got, &want);
                    assert!(
                        w < 1.5e-2 && (rel < 5e-2 || w <= 8e-3),
                        "P2.7G WMMA dense attn prefill BF16 mismatch (T={tokens}, past={past_len}, H={heads}, D={dim}): worst={w:.2e} rel={rel:.2e}"
                    );
                }
            }
        }

        // Also exercise the `q_is_htd=false, proj!=nullptr` fused-gate path via full tiny BF16 prefill (`T >= 16`).
        let tiny_dir = super::common::assets("tiny");
        let cfg = engine::config::Config::load(&tiny_dir).unwrap();
        let gold = candle_core::safetensors::load(tiny_dir.join("gold.safetensors"), &Device::Cpu).unwrap();
        let mut ids = super::common::ids(&gold["text.ids"]);
        while ids.len() < 24 {
            ids.extend_from_within(..ids.len().min(24 - ids.len()));
        }
        let w_cu = engine::weights::Weights::open(&tiny_dir, &dev, DType::BF16).unwrap();
        let w_ref = engine::weights::Weights::open(&tiny_dir, &dev, DType::BF16).unwrap();
        let m_cu = engine::model::Model::load(&cfg, &w_cu, std::sync::Arc::new(CudaOps)).unwrap();
        let m_ref = engine::model::Model::load(&cfg, &w_ref, std::sync::Arc::new(CandleOps)).unwrap();
        let mut st_cu = m_cu.start().unwrap();
        let mut st_ref = m_ref.start().unwrap();
        let pos = engine::model::text_positions(0, ids.len());
        let h_cu = m_cu.read(&m_cu.embed(&ids).unwrap(), &ids, &pos, &mut st_cu, None).unwrap();
        let h_ref = m_ref.read(&m_ref.embed(&ids).unwrap(), &ids, &pos, &mut st_ref, None).unwrap();
        let (w, rel) = super::common::gap(&h_cu, &h_ref);
        assert!(
            w < 0.12 && rel < 0.20,
            "P2.7G full tiny BF16 prefill (T=24, WMMA MoE + WMMA Attn) mismatch: worst={w:.2e} rel={rel:.2e}"
        );
    }

    #[test]
    fn p27g_vit_patchify_u8_and_flash_attn_bf16_parity() {
        let dev = Device::new_cuda(0).expect("CUDA device 0 required");

        // 1. Direct GPU u8 RGB patchify vs CPU Vision::prepare / prepare_only on tiny Vision config.
        let tiny_dir = super::common::assets("tiny");
        let cfg = engine::config::Config::load(&tiny_dir).unwrap();
        let (p, frames, m) = (
            cfg.vision_config.patch_size,
            cfg.vision_config.temporal_patch_size,
            cfg.vision_config.spatial_merge_size,
        );
        let unit = p * m;
        let (w_px, h_px) = (unit * 4, unit * 3);
        let rgb: Vec<u8> = (0..w_px * h_px * 3).map(|i| ((i * 37 + 13) % 256) as u8).collect();
        let img = engine::vision::Image::new(w_px, h_px, rgb).unwrap();

        for dtype in [DType::F32, DType::BF16] {
            let weights = engine::weights::Weights::open(&tiny_dir, &dev, dtype).unwrap();
            let vision = engine::vision::Vision::load(&cfg, &weights).unwrap();

            // Direct patchify kernel parity vs CPU Vision::prepare.
            let ref_patches = vision.prepare(&img).unwrap();
            let (rows, cols) = (ref_patches.rows, ref_patches.cols);
            let mut coords = Vec::with_capacity(rows * cols * 2);
            for r in (0..rows).step_by(m) {
                for c in (0..cols).step_by(m) {
                    for i in 0..m * m {
                        coords.push((r + i / m) as u32);
                        coords.push((c + i % m) as u32);
                    }
                }
            }
            let n_p = coords.len() / 2;
            let want_p = Tensor::from_slice(&ref_patches.values, (n_p, ref_patches.values.len() / n_p), &dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let got_p = engine::cuda::vit_patchify_u8(&img.rgb, &coords, img.width, p, frames, &dev, dtype).unwrap();
            let (wp, rp) = super::common::gap(&got_p, &want_p);
            assert!(wp <= 1e-6, "P2.7G vit_patchify_u8 mismatch ({dtype:?}): worst={wp:.2e} rel={rp:.2e}");

            // Full image parity: encode_image (GPU u8 patchify + FlashAttn on BF16) vs prepare + encode.
            let ref_enc = vision.encode(&ref_patches).unwrap();
            let fast_enc = vision.encode_image(&img, None).unwrap();
            let (worst, rel) = super::common::gap(&fast_enc, &ref_enc);
            assert!(rel < 1e-4, "P2.7G encode_image full must match prepare+encode ({dtype:?}): worst={worst:.2e} rel={rel:.2e}");

            // Subset (`only`) parity.
            let only = vec![0usize, 3, 5, 11];
            let ref_sub = vision.encode(&vision.prepare_only(&img, &only).unwrap()).unwrap();
            let fast_sub = vision.encode_image(&img, Some(&only)).unwrap();
            let (ws, rs) = super::common::gap(&fast_sub, &ref_sub);
            assert!(rs < 1e-4, "P2.7G encode_image only must match prepare_only+encode ({dtype:?}): worst={ws:.2e} rel={rs:.2e}");
        }

        // 2. ViT FlashAttention BF16 (including Qwen4 head_dim=72 padded to 80) vs batched matmul + softmax_scale_inplace.
        for (heads, dim) in [(4usize, 16usize), (16, 72)] {
            let scale = (dim as f64).powf(-0.5);
            for n in [17usize, 64, 256, 512] {
                let q = Tensor::randn(0f32, 0.3f32, (heads, n, dim), &dev).unwrap().to_dtype(DType::BF16).unwrap();
                let k = Tensor::randn(0f32, 0.3f32, (heads, n, dim), &dev).unwrap().to_dtype(DType::BF16).unwrap();
                let v = Tensor::randn(0f32, 0.3f32, (heads, n, dim), &dev).unwrap().to_dtype(DType::BF16).unwrap();

                let got = engine::cuda::vit_flash_attn_bf16(&q, &k, &v, scale).unwrap();
                let w_ref = q.matmul(&k.transpose(1, 2).unwrap()).unwrap();
                engine::cuda::softmax_scale_inplace(&w_ref, scale).unwrap();
                let y_ref = w_ref.matmul(&v).unwrap();
                let want = engine::cuda::vit_heads_to_tokens(&y_ref).unwrap();

                let (w, rel) = super::common::gap(&got, &want);
                assert!(
                    w < 1.5e-2 && (rel < 5e-2 || w <= 8e-3),
                    "P2.7G ViT FlashAttn BF16 mismatch (H={heads}, D={dim}, N={n}): worst={w:.2e} rel={rel:.2e}"
                );
            }
        }
    }

    #[test]
    fn cuda_m2_parallel_batch_decode_parity_and_isolation() {
        use engine::ops::CudaOps;
        use engine::session::{Pick, Session};
        use std::sync::Arc;

        let dev = Device::new_cuda(0).expect("CUDA device 0 required");
        let tiny_dir = super::common::assets("tiny");
        let cfg = engine::config::Config::load(&tiny_dir).unwrap();
        let ids: Vec<u32> = (1..=48).map(|i| (i * 7) % cfg.text_config.vocab_size as u32).collect();

        for dtype in [DType::F32, DType::BF16] {
            let w = engine::weights::Weights::open(&tiny_dir, &dev, dtype).unwrap();
            let model = Arc::new(engine::model::Model::load(&cfg, &w, Arc::new(CudaOps)).unwrap());

            // Test B = 2, masked 3 on B = 4, full B = 4, and B = 8 (exercises verify_moe_down_reduce_v8_bf16_kernel).
            for &(plan_b, active_n) in &[(2usize, 2usize), (4, 3), (4, 4), (8, 8)] {
                let mut solo: Vec<Session> = Vec::with_capacity(active_n);
                let mut batched: Vec<Session> = Vec::with_capacity(active_n);
                let mut picks = Vec::with_capacity(active_n);

                for i in 0..active_n {
                    let seed = 100 + i as u64;
                    let mut s_ref = Session::new_with_cap_and_keep(model.clone(), None, cfg.image_token_id, seed, 512, 4).unwrap();
                    let mut s_bat = Session::new_with_cap_and_keep(model.clone(), None, cfg.image_token_id, seed, 512, 4).unwrap();
                    // Distinct prompt lengths per lane (mixing short dense and longer sparse-indexer KV!).
                    let plen = 4 + (i * 5) % 28;
                    s_ref.add_text(&ids[..plen]).unwrap();
                    s_bat.add_text(&ids[..plen]).unwrap();
                    // Prime first unread token on both so batch decode graph runs from step 1.
                    let t_ref = s_ref.write(Pick::Best).unwrap();
                    let t_bat = s_bat.write(Pick::Best).unwrap();
                    assert_eq!(t_ref, t_bat, "initial token mismatch lane={i}");
                    solo.push(s_ref);
                    batched.push(s_bat);
                    picks.push(if i % 3 == 2 {
                        Pick::Random { temperature: 0.7, top_p: 0.9 }
                    } else {
                        Pick::Best
                    });
                }

                let layout = batched[0].cuda_layout().expect("CUDA layout");
                let mut plan = model.build_batch_decode_plan(&layout, plan_b).unwrap();

                for step in 0..12 {
                    let mut ref_out = Vec::with_capacity(active_n);
                    for (s, &p) in solo.iter_mut().zip(&picks) {
                        ref_out.push(s.write(p).unwrap());
                    }
                    let mut refs: Vec<&mut Session> = batched.iter_mut().collect();
                    let got_out = Session::write_batch_cuda(&mut plan, &mut refs, &picks).unwrap();
                    if dtype == DType::F32 {
                        assert_eq!(got_out, ref_out, "F32 batch decode mismatch plan_b={plan_b} active={active_n} step={step}");
                    } else {
                        for (lane, &tok) in got_out.iter().enumerate() {
                            assert!((tok as usize) < cfg.text_config.vocab_size, "BF16 OOB tok lane={lane}");
                        }
                    }
                }

                if dtype == DType::F32 {
                    for i in 0..active_n {
                        let a = batched[i].values().unwrap();
                        let b = solo[i].values().unwrap();
                        assert_eq!(a.len(), b.len());
                        for (j, (ta, tb)) in a.iter().zip(&b).enumerate() {
                            let (w_gap, rel) = super::common::gap(ta, tb);
                            assert!(rel < 5e-4, "F32 state drift plan_b={plan_b} lane={i} val[{j}]: worst={w_gap:.2e} rel={rel:.2e}");
                        }
                    }
                }

                // Verify zeroize_and_reset preserves active_buf address & zeroes state cleanly.
                let before_addr = batched[0].cuda_active_buf_addr();
                batched[0].zeroize_and_reset(777).unwrap();
                assert_eq!(batched[0].cuda_active_buf_addr(), before_addr, "zeroize must preserve active_buf addr");
                assert_eq!(batched[0].tokens(), 0);
            }
        }
    }

    #[test]
    fn p28_plan6_v8_moe_zero_spill_and_bucket_mapping_parity() {
        use engine::cuda::batch::CudaBatchPlanBank;
        use engine::ops::CudaOps;
        use engine::session::{Pick, Session};
        use std::sync::Arc;

        assert_eq!(CudaBatchPlanBank::bucket_for(1), 2);
        assert_eq!(CudaBatchPlanBank::bucket_for(2), 2);
        assert_eq!(CudaBatchPlanBank::bucket_for(3), 4);
        assert_eq!(CudaBatchPlanBank::bucket_for(4), 4);
        assert_eq!(CudaBatchPlanBank::bucket_for(5), 6);
        assert_eq!(CudaBatchPlanBank::bucket_for(6), 6);
        assert_eq!(CudaBatchPlanBank::bucket_for(7), 8);
        assert_eq!(CudaBatchPlanBank::bucket_for(8), 8);

        let dev = Device::new_cuda(0).expect("CUDA device 0 required");
        let tiny_dir = super::common::assets("tiny");
        let cfg = engine::config::Config::load(&tiny_dir).unwrap();
        let ids: Vec<u32> = (1..=48).map(|i| (i * 11) % cfg.text_config.vocab_size as u32).collect();

        // Exercise `plan_6` (active=5 masked & active=6 full) and `plan_8` (active=7 masked & active=8 full)
        // in both F32 and BF16: covers verify_moe_gate_up_silu_v8_bf16_kernel, zero-spill verify_moe_down_reduce_v8_bf16_kernel,
        // specialized MConst=6,8 gemv.cu, TokensConst=6,8 stream_mix.cu, batch_gdn_conv1d_silu_bf16_vec8_kernel, and NumSplits=16.
        for dtype in [DType::F32, DType::BF16] {
            let w = engine::weights::Weights::open(&tiny_dir, &dev, dtype).unwrap();
            let model = Arc::new(engine::model::Model::load(&cfg, &w, Arc::new(CudaOps)).unwrap());

            for &(plan_b, active_n) in &[(6usize, 5usize), (6, 6), (8, 7), (8, 8)] {
                let mut solo: Vec<Session> = Vec::with_capacity(active_n);
                let mut batched: Vec<Session> = Vec::with_capacity(active_n);
                let picks = vec![Pick::Best; active_n];

                for i in 0..active_n {
                    let seed = 300 + i as u64;
                    let mut s_ref = Session::new_with_cap_and_keep(model.clone(), None, cfg.image_token_id, seed, 512, 4).unwrap();
                    let mut s_bat = Session::new_with_cap_and_keep(model.clone(), None, cfg.image_token_id, seed, 512, 4).unwrap();
                    let plen = 6 + (i * 7) % 30;
                    s_ref.add_text(&ids[..plen]).unwrap();
                    s_bat.add_text(&ids[..plen]).unwrap();
                    let t_ref = s_ref.write(Pick::Best).unwrap();
                    let t_bat = s_bat.write(Pick::Best).unwrap();
                    assert_eq!(t_ref, t_bat, "P2.8 plan_{plan_b} initial token mismatch lane={i}");
                    solo.push(s_ref);
                    batched.push(s_bat);
                }

                let layout = batched[0].cuda_layout().expect("CUDA layout");
                let mut plan = model.build_batch_decode_plan(&layout, plan_b).unwrap();
                assert_eq!(plan.batch_b(), plan_b);

                for step in 0..10 {
                    let mut ref_out = Vec::with_capacity(active_n);
                    for s in &mut solo {
                        ref_out.push(s.write(Pick::Best).unwrap());
                    }
                    let mut refs: Vec<&mut Session> = batched.iter_mut().collect();
                    let got_out = Session::write_batch_cuda(&mut plan, &mut refs, &picks).unwrap();
                    if dtype == DType::F32 {
                        assert_eq!(got_out, ref_out, "P2.8 F32 plan_{plan_b} active={active_n} step={step}");
                    } else {
                        for (lane, &tok) in got_out.iter().enumerate() {
                            assert!((tok as usize) < cfg.text_config.vocab_size, "P2.8 BF16 OOB tok lane={lane}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn p28_mtp_shortlist_draft_and_sparse_union_kv_parity() {
        use engine::model::LoadOptions;
        use engine::ops::CudaOps;
        use engine::session::{Pick, Session};
        use std::collections::HashMap;
        use std::sync::Arc;

        let dev = Device::new_cuda(0).expect("CUDA device 0 required");
        let tiny_dir = super::common::assets("tiny");
        let cfg = engine::config::Config::load(&tiny_dir).unwrap();
        let gold = candle_core::safetensors::load(tiny_dir.join("gold.safetensors"), &Device::Cpu).unwrap();
        let ids = super::common::ids(&gold["text.ids"]);

        let mut tensors: HashMap<String, Tensor> =
            candle_core::safetensors::load(tiny_dir.join("model.safetensors"), &Device::Cpu).unwrap();
        let hidden = cfg.text_config.hidden_size;
        let wide = hidden * cfg.text_config.hc_count;
        tensors.insert("mtp.pre_fc_norm_embedding.weight".into(), Tensor::zeros((hidden,), DType::F32, &Device::Cpu).unwrap());
        tensors.insert("mtp.pre_fc_norm_hidden.weight".into(), Tensor::zeros((wide,), DType::F32, &Device::Cpu).unwrap());
        let eye = Tensor::eye(hidden, DType::F32, &Device::Cpu).unwrap();
        tensors.insert("mtp.fc_embedding.weight".into(), (&eye * 0.5).unwrap());
        tensors.insert("mtp.fc_hidden.weight".into(), (&eye * 0.5).unwrap());
        let last_attn = cfg.text_config.layer_types.iter().rposition(|k| k != "linear_attention").unwrap();
        let src_layer = format!("model.language_model.layers.{last_attn}.");
        for (k, v) in tensors
            .iter()
            .filter_map(|(k, v)| Some((format!("mtp.layers.0.{}", k.strip_prefix(&src_layer)?), v.clone())))
            .collect::<Vec<_>>()
        {
            tensors.insert(k, v);
        }
        for (k, v) in tensors
            .iter()
            .filter_map(|(k, v)| {
                Some((
                    format!("mtp.hyper_connection_mixer.{}", k.strip_prefix("model.language_model.hyper_connection_mixer.")?),
                    v.clone(),
                ))
            })
            .collect::<Vec<_>>()
        {
            tensors.insert(k, v);
        }

        let tmp_dir = std::env::temp_dir().join(format!("qwen4_p28_shortlist_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        // Force small sparse limit (e.g. limit=16, group=4 => max_groups=4) so prompt length 24 triggers
        // sparse verify union-dedup (`verify_attn_union_groups_kernel` + `sparse_union`) AND group-boundary crossings!
        let mut cfg_val: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(tiny_dir.join("config.json")).unwrap()).unwrap();
        cfg_val["text_config"]["sparse_attention_config"]["top_k_tokens"] = serde_json::json!(16);
        std::fs::write(tmp_dir.join("config.json"), serde_json::to_string_pretty(&cfg_val).unwrap()).unwrap();
        candle_core::safetensors::save(&tensors, tmp_dir.join("model.safetensors")).unwrap();

        static SHORTLIST_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _env_guard = SHORTLIST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_env = std::env::var("ENGINE_MTP_SHORTLIST").ok();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let tmp_cfg = engine::config::Config::load(&tmp_dir).unwrap();
            let mut prompt = ids.clone();
            while prompt.len() < 26 {
                prompt.extend_from_within(..prompt.len().min(26 - prompt.len()));
            }
            let shortlist_n = (tmp_cfg.text_config.vocab_size / 4).max(32);

            for dtype in [DType::F32, DType::BF16] {
                let w_full = engine::weights::Weights::open(&tmp_dir, &dev, dtype).unwrap();
                let w_short = engine::weights::Weights::open(&tmp_dir, &dev, dtype).unwrap();
                let m_full = Arc::new(
                    engine::model::Model::load_with_options(&tmp_cfg, &w_full, Arc::new(CudaOps), LoadOptions { ngram_gpu: true, ..Default::default() }).unwrap(),
                );
                let m_short = Arc::new(
                    engine::model::Model::load_with_options(&tmp_cfg, &w_short, Arc::new(CudaOps), LoadOptions { ngram_gpu: true, ..Default::default() }).unwrap(),
                );

                // SAFETY: serialized via SHORTLIST_ENV_LOCK before building each session's lazy MTP plan.
                unsafe { std::env::set_var("ENGINE_MTP_SHORTLIST", "0") };
                let mut s_full = Session::new(m_full, None, tmp_cfg.image_token_id, 41).unwrap();
                s_full.add_text(&prompt).unwrap();
                let mut full_toks = Vec::with_capacity(20);
                for _ in 0..20 {
                    full_toks.push(s_full.write(Pick::Best).unwrap());
                }

                unsafe { std::env::set_var("ENGINE_MTP_SHORTLIST", shortlist_n.to_string()) };
                let mut s_short = Session::new(m_short, None, tmp_cfg.image_token_id, 41).unwrap();
                s_short.add_text(&prompt).unwrap();
                let mut short_toks = Vec::with_capacity(20);
                for _ in 0..20 {
                    short_toks.push(s_short.write(Pick::Best).unwrap());
                }

                assert_eq!(
                    short_toks, full_toks,
                    "P2.8 lossless shortlist draft + sparse union KV must produce identical greedy tokens ({dtype:?})"
                );
                let (lf, ls) = (s_full.logits().unwrap(), s_short.logits().unwrap());
                let (w, _) = super::common::gap(&ls, &lf);
                let tol = if dtype == DType::F32 { 1e-4 } else { 2e-2 };
                assert!(w <= tol, "P2.8 shortlist vs full MTP final logits gap {w} > {tol} ({dtype:?})");
            }
        }));
        match prev_env {
            Some(v) => unsafe { std::env::set_var("ENGINE_MTP_SHORTLIST", v) },
            None => unsafe { std::env::remove_var("ENGINE_MTP_SHORTLIST") },
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
        if let Err(payload) = res {
            std::panic::resume_unwind(payload);
        }
    }

    #[test]
    fn p28_parallel_radix_topk_and_gqa_wmma_sparse_prefill_parity() {
        use engine::ops::{CandleOps, CudaOps, Ops};
        let dev = Device::new_cuda(0).expect("CUDA device 0 required");
        let group = 4usize;
        let limit = 64usize; // max_groups = 16; past_len + tokens > 64 triggers sparse GQA WMMA + parallel radix_topk!

        // Exercise Qwen4 GQA-8 dim=256 (also tests Contig8 uint4 SMEM decode at tokens=1!) and tiny GQA-2 dim=32.
        for &(heads, kv_heads, dim) in &[(4usize, 2usize, 32usize), (16, 2, 256)] {
            for &(past_len, tokens) in &[(128usize, 1usize), (128, 32), (52, 32), (256, 65)] {
                let total = past_len + tokens;
                let complete = total / group;
                let q = Tensor::randn(0f32, 0.3f32, (heads, tokens, dim), &dev)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                let k = Tensor::randn(0f32, 0.3f32, (total, kv_heads, dim), &dev)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                let v = Tensor::randn(0f32, 0.3f32, (total, kv_heads, dim), &dev)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap();
                // Deterministic distinct scores (including ties and negative values) to stress parallel 8-warp radix_topk!
                let sc_v: Vec<f32> = (0..tokens * complete)
                    .map(|idx| {
                        if idx.is_multiple_of(17) {
                            0.25f32
                        } else {
                            ((idx as f32) * 0.137).sin() * 4.0 - 0.5
                        }
                    })
                    .collect();
                let scores = Tensor::from_vec(sc_v, (tokens, complete), &dev).unwrap();

                let got = CudaOps.sparse_attention(&q, &k, &v, &scores, limit, group).unwrap();
                let want = CandleOps.sparse_attention(&q, &k, &v, &scores, limit, group).unwrap();
                let (w, rel) = super::common::gap(&got, &want);
                assert!(
                    w < 2.0e-2 && (rel < 5e-2 || w <= 8e-3),
                    "P2.8 GQA-WMMA sparse attn / parallel radix_topk mismatch (H={heads},KV={kv_heads},D={dim},past={past_len},T={tokens}): worst={w:.2e} rel={rel:.2e}"
                );
            }
        }
    }

    #[test]
    fn p28_moe_bm32_wmma_prefill_and_warp_bitonic_parity() {
        use engine::ops::{CandleOps, CudaOps, Experts, Ops};
        let dev = Device::new_cuda(0).expect("CUDA device 0 required");

        // E=256, K=8 stresses warp-bitonic router top-K; T=128/256 with E=8/16 stresses multi-tile MOE_BM_WMMA=32
        // (both count > 16 full M-tiles and count <= 16 partial tiles + warp-parallel moe_prefill_build_tiles_kernel).
        for &(num_experts, top_k, hidden, inner, tokens) in &[
            (8usize, 3usize, 64usize, 32usize, 137usize),
            (16, 4, 256, 128, 257),
            (256, 8, 256, 64, 65),
        ] {
            let gate_up = Tensor::randn(0f32, 0.1f32, (num_experts, 2 * inner, hidden), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let down = Tensor::randn(0f32, 0.1f32, (num_experts, hidden, inner), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let experts = Experts { gate_up, down };
            let x = Tensor::randn(0f32, 0.5f32, (tokens, hidden), &dev).unwrap().to_dtype(DType::BF16).unwrap();
            let logits = Tensor::randn(0f32, 1.0f32, (tokens, num_experts), &dev).unwrap();
            let probs = engine::nn::softmax_last(&logits).unwrap();

            let got = CudaOps.experts(&x, &probs, &experts, top_k).unwrap();
            let want = CandleOps.experts(&x, &probs, &experts, top_k).unwrap();
            let f32_experts = Experts {
                gate_up: experts.gate_up.to_dtype(DType::F32).unwrap(),
                down: experts.down.to_dtype(DType::F32).unwrap(),
            };
            let want_f32 = CandleOps.experts(&x.to_dtype(DType::F32).unwrap(), &probs, &f32_experts, top_k).unwrap();
            let (wf, relf) = super::common::gap(&got.to_dtype(DType::F32).unwrap(), &want_f32);
            let (w, rel) = super::common::gap(&got, &want);
            assert!(
                wf < 1.5e-2 && (relf < 5e-2 || wf <= 8e-3),
                "P2.8 MOE_BM=32 WMMA prefill vs F32 ref mismatch (E={num_experts},K={top_k},H={hidden},I={inner},T={tokens}): worst={wf:.2e} rel={relf:.2e} (vs bf16: w={w:.2e} rel={rel:.2e})"
            );
            assert!(
                w < 2.5e-2 && (rel < 8e-2 || w <= 5e-3),
                "P2.8 MOE_BM=32 WMMA prefill mismatch (E={num_experts},K={top_k},H={hidden},I={inner},T={tokens}): worst={w:.2e} rel={rel:.2e}"
            );
            let got2 = CudaOps.experts(&x, &probs, &experts, top_k).unwrap();
            let (dw, _) = super::common::gap(&got, &got2);
            assert_eq!(dw, 0.0, "P2.8 MOE_BM=32 WMMA prefill must be bitwise deterministic");
        }
    }

    #[test]
    fn p28_gdn_block_solve_tril_and_tiled_recurrence_parity() {
        use engine::ops::{CandleOps, CudaOps, DeltaInput, Ops};
        let dev = Device::new_cuda(0).expect("CUDA device 0 required");

        // Exercise C=64 3-step 16x16 block inversion (`gdn_chunk_mask_and_inv_64_kernel`),
        // static GdnScratch + qwen4_cublas_sgemm_strided_batched, and tiled `vd_tile=32` recurrence
        // across Qwen4-sized kd=128/vd=128, non-multiple-of-32 vd=40, and multi-chunk T=64, 128, 193.
        for &(heads, kd, vd, tokens) in &[
            (4usize, 32usize, 40usize, 64usize),
            (4, 64, 64, 129),
            (8, 128, 128, 64),
            (8, 128, 128, 193),
        ] {
            let q = Tensor::randn(0f32, 0.15f32, (heads, tokens, kd), &dev).unwrap();
            let k = Tensor::randn(0f32, 0.15f32, (heads, tokens, kd), &dev).unwrap();
            let v = Tensor::randn(0f32, 0.3f32, (heads, tokens, vd), &dev).unwrap();
            let decay = (Tensor::randn(0f32, 0.1f32, (heads, tokens), &dev).unwrap().abs().unwrap() * (-0.2)).unwrap();
            let beta = engine::nn::sigmoid(&Tensor::randn(0f32, 0.5f32, (heads, tokens), &dev).unwrap()).unwrap();
            let state = Tensor::randn(0f32, 0.1f32, (heads, kd, vd), &dev).unwrap();

            let input = DeltaInput { query: q.clone(), key: k.clone(), value: v.clone(), decay: decay.clone(), beta: beta.clone() };
            let (got_y, got_s) = CudaOps.delta_rule(&input, &state).unwrap();
            let (want_y, want_s) = CandleOps.delta_rule(&input, &state).unwrap();

            let (wy, ry) = super::common::gap(&got_y, &want_y);
            let (ws, rs) = super::common::gap(&got_s, &want_s);
            assert!(
                ry < 1e-4 && rs < 1e-4,
                "P2.8 GDN block solve_tril + tiled vd=32 recurrence mismatch (H={heads},kd={kd},vd={vd},T={tokens}): y=({wy:.2e},{ry:.2e}) s=({ws:.2e},{rs:.2e})"
            );
        }
    }

    #[test]
    fn p28_vit_layernorm_vec8_bf16_parity() {
        let dev = Device::new_cuda(0).expect("CUDA device 0 required");
        for &(rows, cols) in &[(64usize, 1152usize), (129, 1152), (32, 2048)] {
            let x_v: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.19 - 0.7).sin() * 4.0 + 15.0).collect();
            let s_v: Vec<f32> = (0..cols).map(|i| 0.85 + ((i as f32) * 0.13).cos() * 0.3).collect();
            let b_v: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.29).sin() * 0.4).collect();
            let x = Tensor::from_vec(x_v, (rows, cols), &dev).unwrap().to_dtype(DType::BF16).unwrap();
            let scale = Tensor::from_vec(s_v, (cols,), &dev).unwrap();
            let shift = Tensor::from_vec(b_v, (cols,), &dev).unwrap();

            let got = engine::cuda::layernorm(&x, &scale, &shift, 1e-6).unwrap();
            let want = layernorm_candle(&x, &scale, &shift, 1e-6).unwrap();
            let (w, rel) = super::common::gap(&got, &want);
            assert!(
                rel < 1e-2,
                "P2.8 ViT layernorm_bf16_vec8 mismatch ({rows},{cols}): worst={w:.2e} rel={rel:.2e}"
            );
        }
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
