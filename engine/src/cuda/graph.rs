//! Zero-allocation single-graph decode (`cudaGraphExec_t`) for Qwen4 `T = 1` (Stage P2.6).
//!
//! Captures the entire 40-layer pass (+ `last_mix` -> `active_buf.last_hidden`) into `step_graph`,
//! and the full `embed -> 40 layers -> last_mix -> lm_head -> argmax_u32` loop into `step_and_pick_graph`.
//! Zero Candle allocations, zero `cuMemAlloc`, and zero host branching on `kv_len` inside either graph.

use super::state::CudaState;
use super::{check_cuda, set_device, storage_const_ptr, stream_ptr};
use anyhow::{Result, bail, ensure};
use candle_core::backend::BackendDevice;
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use candle_core::{CudaDevice, DType, Storage, Tensor};
use std::ffi::{c_int, c_void};

const CUBLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
const HOST_NGRAM_OFFSET: usize = 64;
const HOST_RING_SLOTS: usize = 16;

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
struct DecodeStepParams {
    token_id: u32,
    pos: [u32; 3],
    past_len: i32,
}

pub struct StreamMixSpec {
    pub norm_scale: Tensor,
    pub down_and_back: Tensor,
    pub up: Tensor,
    pub lowrank: usize,
    pub has_back: bool,
    pub streams: usize,
    pub eps: f64,
}

pub struct NgramSpec {
    pub key_w: Tensor,
    pub val_w: Tensor,
    pub key_scale: Tensor,
    pub query_scale: Tensor,
    pub conv_scale: Tensor,
    pub conv_w: Tensor,
    pub ngram_in: usize,
    pub streams: usize,
    pub dilation: usize,
    pub eps: f64,
}

pub struct RecurrentSpec {
    pub in_proj_all: Tensor,
    pub out_w: Tensor,
    pub conv_w: Tensor,
    pub decay: Tensor,
    pub dt_bias: Tensor,
    pub norm: Tensor,
    pub key_heads: usize,
    pub heads: usize,
    pub kd: usize,
    pub vd: usize,
    pub eps: f64,
}

pub struct AttentionSpec {
    pub qkv_search_proj: Tensor,
    pub out_w: Tensor,
    pub q_scale: Tensor,
    pub k_scale: Tensor,
    pub sq_scale: Tensor,
    pub sk_scale: Tensor,
    pub heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
    pub search_heads: usize,
    pub search_dim: usize,
    pub limit: usize,
    pub group: usize,
    pub eps: f64,
}

pub struct MoeSpec {
    pub router_and_sg_w: Tensor,
    pub gate_up: Tensor,
    pub down: Tensor,
    pub shared_gate_up: Tensor,
    pub shared_down: Tensor,
    pub num_experts: usize,
    pub top_k: usize,
    pub inner: usize,
}

pub enum MixerSpec {
    Recurrent(RecurrentSpec),
    Attention(AttentionSpec),
}

pub struct LayerSpec {
    pub ngram: Option<NgramSpec>,
    pub mix_in: StreamMixSpec,
    pub mixer: MixerSpec,
    pub moe_in: StreamMixSpec,
    pub moe: MoeSpec,
}

pub struct DecodePlanSpec {
    pub dtype: DType,
    pub hidden: usize,
    pub hc_count: usize,
    pub vocab_size: usize,
    pub rotary: usize,
    pub inv_freq: Vec<(usize, f32)>,
    pub embed: Tensor,
    pub layers: Vec<LayerSpec>,
    pub last_mix: StreamMixSpec,
    pub lm_head_w: Tensor,
}

fn tensor_dev_ptr(t: &Tensor, expected_dtype: DType, dev: &CudaDevice) -> Result<(Tensor, u64)> {
    let t = if t.is_contiguous() { t.clone() } else { t.contiguous()? };
    ensure!(t.dtype() == expected_dtype, "graph weight dtype mismatch: {:?} vs {expected_dtype:?}", t.dtype());
    let stream = dev.cuda_stream();
    let p = {
        let (s, l) = t.storage_and_layout();
        let Storage::Cuda(c) = &*s else {
            bail!("graph weight must reside on CUDA");
        };
        ensure!(dev.same_device(&c.device), "graph weight on wrong CUDA device");
        let (p, _g) = storage_const_ptr(c, l, &stream, expected_dtype)?;
        p as u64
    };
    Ok((t, p))
}

fn check_cublas(code: c_int, ctx: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        bail!("cuBLAS error in {ctx} (status {code})")
    }
}

/// Owns static scratch buffers, a dedicated cuBLAS handle with static workspace, pinned host staging,
/// and two instantiated CUDA Graphs (`step_graph` and `step_and_pick_graph`) bound to one `CudaState`.
pub struct CudaDecodePlan {
    dev: CudaDevice,
    dtype: DType,
    hidden: usize,
    vocab_size: usize,
    ngram_e_bytes: usize,
    active_buf_addr: u64,

    // Keep shallow Arc<Storage> refs to every model weight baked into the graphs.
    _keep_alive: Vec<Tensor>,

    // Dedicated cuBLAS handle + static workspace (32 MB)
    cublas_handle: *mut c_void,
    _cublas_ws: CudaSlice<u8>,

    // Instantiated CUDA graphs
    step_exec: *mut c_void,
    step_pick_exec: *mut c_void,

    // Pinned host staging ring (16 slots x [0..64: DecodeStepParams, 64..: ngram_e bytes]) + per-slot completion events.
    host_pinned: *mut u8,
    host_slot_stride: usize,
    host_ring_idx: usize,
    slot_events: [*mut c_void; HOST_RING_SLOTS],

    // Static GPU buffers referenced by both graphs
    d_params: CudaSlice<u8>,
    _d_inv_axis: CudaSlice<i32>,
    _d_inv_freq: CudaSlice<f32>,
    d_x_in: CudaSlice<u8>,
    _d_h_a: CudaSlice<u8>,
    _d_h_b: CudaSlice<u8>,
    _d_cos: CudaSlice<u8>,
    _d_sin: CudaSlice<u8>,
    _d_sm_normed: CudaSlice<u8>,
    _d_sm_low: CudaSlice<u8>,
    _d_mixed: CudaSlice<u8>,
    _d_back: CudaSlice<u8>,
    _d_layer_out: CudaSlice<u8>,
    d_ngram_e: CudaSlice<u8>,
    _d_ngram_k: CudaSlice<u8>,
    _d_ngram_v: CudaSlice<u8>,
    _d_ngram_gated: CudaSlice<u8>,
    _d_ngram_cin: CudaSlice<u8>,
    _d_ngram_out: CudaSlice<u8>,
    _d_ngram_past_tmp: CudaSlice<u8>,
    _d_gdn_proj: CudaSlice<u8>,
    _d_gdn_mixed: CudaSlice<f32>,
    _d_gdn_y: CudaSlice<f32>,
    _d_gdn_gated: CudaSlice<u8>,
    _d_attn_proj: CudaSlice<u8>,
    _d_attn_q: CudaSlice<u8>,
    _d_attn_sq: CudaSlice<f32>,
    _d_attn_scores: CudaSlice<f32>,
    _d_attn_sel: CudaSlice<c_int>,
    _d_attn_lse: CudaSlice<f32>,
    _d_attn_part_out: CudaSlice<f32>,
    _d_attn_y: CudaSlice<u8>,
    _d_moe_router: CudaSlice<u8>,
    _d_moe_top_idx: CudaSlice<u32>,
    _d_moe_top_w: CudaSlice<f32>,
    _d_moe_shared_w: CudaSlice<f32>,
    _d_moe_inter: CudaSlice<u8>,
    _d_logits: CudaSlice<u8>,
    _d_am_vals: CudaSlice<f32>,
    _d_am_idxs: CudaSlice<u32>,
    d_next_token: CudaSlice<u32>,
}

// Exclusive ownership of CUDA graph/cuBLAS handles and pinned memory; `set_device` is called before every use.
unsafe impl Send for CudaDecodePlan {}

impl Drop for CudaDecodePlan {
    fn drop(&mut self) {
        let _ = set_device(&self.dev);
        let _ = self.dev.cuda_stream().synchronize();
        unsafe {
            super::qwen4_graph_destroy(self.step_exec);
            super::qwen4_graph_destroy(self.step_pick_exec);
            super::qwen4_cublas_destroy(self.cublas_handle);
            for ev in self.slot_events {
                if !ev.is_null() {
                    super::qwen4_cuda_event_destroy(ev);
                }
            }
            super::qwen4_cuda_free_host(self.host_pinned as *mut c_void);
        }
    }
}

impl CudaDecodePlan {
    pub fn build(spec: &DecodePlanSpec, state: &mut CudaState) -> Result<Self> {
        let dev = state.dev.clone();
        let dtype = spec.dtype;
        let is_bf16: c_int = match dtype {
            DType::F32 => 0,
            DType::BF16 => 1,
            other => bail!("CudaDecodePlan supports F32/BF16, got {other:?}"),
        };
        ensure!(dtype == state.layout.dtype, "CudaDecodePlan dtype mismatch with CudaState");
        set_device(&dev)?;

        let dt_b = dtype.size_in_bytes();
        let hidden = spec.hidden;
        let hc = spec.hc_count;
        let wide = hc * hidden;
        let rotary = spec.rotary;
        let vocab = spec.vocab_size;

        // Compute max buffer sizes across all layers.
        let mut max_lowrank = spec.last_mix.lowrank;
        let mut max_ngram_in = 0usize;
        let mut max_gdn_proj = 0usize;
        let mut max_gdn_qkv = 0usize;
        let mut max_gdn_z = 0usize;
        let mut max_attn_proj = 0usize;
        let mut max_attn_q = 0usize;
        let mut max_attn_sq = 0usize;
        let mut max_attn_heads = 0usize;
        let mut max_attn_dim = 0usize;
        let mut max_attn_groups = 0usize;
        let mut max_moe_e = 0usize;
        let mut max_moe_k = 0usize;
        let mut max_moe_inter = 0usize;

        for l in &spec.layers {
            max_lowrank = max_lowrank.max(l.mix_in.lowrank).max(l.moe_in.lowrank);
            if let Some(n) = &l.ngram {
                max_ngram_in = max_ngram_in.max(n.ngram_in);
            }
            match &l.mixer {
                MixerSpec::Recurrent(r) => {
                    let qkv = 2 * r.key_heads * r.kd + r.heads * r.vd;
                    let z = r.heads * r.vd;
                    max_gdn_proj = max_gdn_proj.max(qkv + z + 2 * r.heads);
                    max_gdn_qkv = max_gdn_qkv.max(qkv);
                    max_gdn_z = max_gdn_z.max(z);
                }
                MixerSpec::Attention(a) => {
                    let p = a.heads * 2 * a.dim + 2 * a.kv_heads * a.dim + (a.search_heads + 1) * a.search_dim;
                    max_attn_proj = max_attn_proj.max(p);
                    max_attn_q = max_attn_q.max(a.heads * a.dim);
                    max_attn_sq = max_attn_sq.max(a.search_heads * a.search_dim);
                    max_attn_heads = max_attn_heads.max(a.heads);
                    max_attn_dim = max_attn_dim.max(a.dim);
                    max_attn_groups = max_attn_groups.max(a.limit / a.group);
                }
            }
            max_moe_e = max_moe_e.max(l.moe.num_experts);
            max_moe_k = max_moe_k.max(l.moe.top_k);
            max_moe_inter = max_moe_inter.max((l.moe.top_k + 1) * l.moe.inner);
        }

        let ngram_e_bytes = max_ngram_in * dt_b;
        let host_slot_stride = (HOST_NGRAM_OFFSET + ngram_e_bytes.max(64) + 63) & !63;
        let host_pinned_bytes = host_slot_stride * HOST_RING_SLOTS;

        let mut cublas_ws = dev.alloc_zeros::<u8>(CUBLAS_WORKSPACE_BYTES)?;
        let stream = dev.cuda_stream();

        let mut inv_axis_h = Vec::with_capacity(spec.inv_freq.len().max(1));
        let mut inv_freq_h = Vec::with_capacity(spec.inv_freq.len().max(1));
        for &(ax, f) in &spec.inv_freq {
            inv_axis_h.push(ax as i32);
            inv_freq_h.push(f);
        }
        if inv_axis_h.is_empty() {
            inv_axis_h.push(0);
            inv_freq_h.push(0.0);
        }
        let d_inv_axis = dev.clone_htod(&inv_axis_h)?;
        let d_inv_freq = dev.clone_htod(&inv_freq_h)?;

        let mut d_params = dev.alloc_zeros::<u8>(64)?;
        let mut d_x_in = dev.alloc_zeros::<u8>((hidden * dt_b).max(16))?;
        let mut d_h_a = dev.alloc_zeros::<u8>((wide * dt_b).max(16))?;
        let mut d_h_b = dev.alloc_zeros::<u8>((wide * dt_b).max(16))?;
        let mut d_cos = dev.alloc_zeros::<u8>((rotary * dt_b).max(16))?;
        let mut d_sin = dev.alloc_zeros::<u8>((rotary * dt_b).max(16))?;
        let mut d_sm_normed = dev.alloc_zeros::<u8>((wide * dt_b).max(16))?;
        let mut d_sm_low = dev.alloc_zeros::<u8>((max_lowrank * dt_b).max(16))?;
        let mut d_mixed = dev.alloc_zeros::<u8>((hidden * dt_b).max(16))?;
        let mut d_back = dev.alloc_zeros::<u8>((hc * dt_b).max(16))?;
        let mut d_layer_out = dev.alloc_zeros::<u8>((hidden * dt_b).max(16))?;
        let mut d_ngram_e = dev.alloc_zeros::<u8>(ngram_e_bytes.max(16))?;
        let mut d_ngram_k = dev.alloc_zeros::<u8>((wide * dt_b).max(16))?;
        let mut d_ngram_v = dev.alloc_zeros::<u8>((hidden * dt_b).max(16))?;
        let mut d_ngram_gated = dev.alloc_zeros::<u8>((wide * dt_b).max(16))?;
        let mut d_ngram_cin = dev.alloc_zeros::<u8>((wide * dt_b).max(16))?;
        let mut d_ngram_out = dev.alloc_zeros::<u8>((wide * dt_b).max(16))?;
        let mut d_ngram_past_tmp = dev.alloc_zeros::<u8>(state.layout.ngram_conv_bytes.max(16))?;
        let mut d_gdn_proj = dev.alloc_zeros::<u8>((max_gdn_proj * dt_b).max(16))?;
        let mut d_gdn_mixed = dev.alloc_zeros::<f32>(max_gdn_qkv.max(16))?;
        let mut d_gdn_y = dev.alloc_zeros::<f32>(max_gdn_z.max(16))?;
        let mut d_gdn_gated = dev.alloc_zeros::<u8>((max_gdn_z * dt_b).max(16))?;
        let mut d_attn_proj = dev.alloc_zeros::<u8>((max_attn_proj * dt_b).max(16))?;
        let mut d_attn_q = dev.alloc_zeros::<u8>((max_attn_q * dt_b).max(16))?;
        let mut d_attn_sq = dev.alloc_zeros::<f32>(max_attn_sq.max(16))?;
        let max_complete_groups = (state.layout.cap / state.layout.attn_group).max(16);
        let mut d_attn_scores = dev.alloc_zeros::<f32>(max_complete_groups)?;
        let mut d_attn_sel = dev.alloc_zeros::<c_int>(max_attn_groups.max(16))?;
        let mut d_attn_lse = dev.alloc_zeros::<f32>((64 * max_attn_heads).max(16))?;
        let mut d_attn_part_out = dev.alloc_zeros::<f32>((64 * max_attn_heads * max_attn_dim).max(16))?;
        let mut d_attn_y = dev.alloc_zeros::<u8>((max_attn_q * dt_b).max(16))?;
        let mut d_moe_router = dev.alloc_zeros::<u8>(((max_moe_e + 1) * dt_b).max(16))?;
        let mut d_moe_top_idx = dev.alloc_zeros::<u32>(max_moe_k.max(16))?;
        let mut d_moe_top_w = dev.alloc_zeros::<f32>(max_moe_k.max(16))?;
        let mut d_moe_shared_w = dev.alloc_zeros::<f32>(1)?;
        let mut d_moe_inter = dev.alloc_zeros::<u8>((max_moe_inter * dt_b).max(16))?;
        let mut d_logits = dev.alloc_zeros::<u8>((vocab * dt_b).max(16))?;
        let mut d_am_vals = dev.alloc_zeros::<f32>(256)?;
        let mut d_am_idxs = dev.alloc_zeros::<u32>(256)?;
        let mut d_next_token = dev.alloc_zeros::<u32>(1)?;

        // Extract and pin every model weight address.
        let mut keep_alive = Vec::new();
        let mut pin = |t: &Tensor, dt: DType| -> Result<u64> {
            let (kept, addr) = tensor_dev_ptr(t, dt, &dev)?;
            keep_alive.push(kept);
            Ok(addr)
        };

        let embed_p = pin(&spec.embed, dtype)?;
        let lm_head_p = pin(&spec.lm_head_w, dtype)?;
        let last_mix_p = (
            pin(&spec.last_mix.norm_scale, DType::F32)?,
            pin(&spec.last_mix.down_and_back, dtype)?,
            pin(&spec.last_mix.up, dtype)?,
        );

        struct SmPtrs {
            scale: u64,
            db: u64,
            up: u64,
            lowrank: usize,
            has_back: bool,
            streams: usize,
            eps: f32,
        }
        struct NgramPtrs {
            key_w: u64,
            val_w: u64,
            key_scale: u64,
            query_scale: u64,
            conv_scale: u64,
            conv_w: u64,
            ngram_in: usize,
            kernel_size: usize,
            streams: usize,
            dilation: usize,
            eps: f32,
        }
        enum MixerPtrs {
            Recurrent {
                in_proj: u64,
                out_w: u64,
                conv_w: u64,
                decay: u64,
                dt_bias: u64,
                norm: u64,
                key_heads: usize,
                heads: usize,
                kd: usize,
                vd: usize,
                kernel_size: usize,
                eps: f32,
            },
            Attention {
                qkv_search: u64,
                out_w: u64,
                q_scale: u64,
                k_scale: u64,
                sq_scale: u64,
                sk_scale: u64,
                heads: usize,
                kv_heads: usize,
                dim: usize,
                search_heads: usize,
                search_dim: usize,
                limit: usize,
                group: usize,
                eps: f32,
            },
        }
        struct MoePtrs {
            router_w: u64,
            gate_up: u64,
            down: u64,
            shared_gu: u64,
            shared_dn: u64,
            num_experts: usize,
            top_k: usize,
            inner: usize,
        }
        struct LayerPtrs {
            ngram: Option<NgramPtrs>,
            mix_in: SmPtrs,
            mixer: MixerPtrs,
            moe_in: SmPtrs,
            moe: MoePtrs,
        }

        let mut layer_ptrs = Vec::with_capacity(spec.layers.len());
        for l in &spec.layers {
            let ngram = match &l.ngram {
                Some(n) => Some(NgramPtrs {
                    key_w: pin(&n.key_w, dtype)?,
                    val_w: pin(&n.val_w, dtype)?,
                    key_scale: pin(&n.key_scale, DType::F32)?,
                    query_scale: pin(&n.query_scale, DType::F32)?,
                    conv_scale: pin(&n.conv_scale, DType::F32)?,
                    conv_w: pin(&n.conv_w, dtype)?,
                    ngram_in: n.ngram_in,
                    kernel_size: n.conv_w.dim(0)?,
                    streams: n.streams,
                    dilation: n.dilation,
                    eps: n.eps as f32,
                }),
                None => None,
            };
            let mix_in = SmPtrs {
                scale: pin(&l.mix_in.norm_scale, DType::F32)?,
                db: pin(&l.mix_in.down_and_back, dtype)?,
                up: pin(&l.mix_in.up, dtype)?,
                lowrank: l.mix_in.lowrank,
                has_back: l.mix_in.has_back,
                streams: l.mix_in.streams,
                eps: l.mix_in.eps as f32,
            };
            let mixer = match &l.mixer {
                MixerSpec::Recurrent(r) => MixerPtrs::Recurrent {
                    in_proj: pin(&r.in_proj_all, dtype)?,
                    out_w: pin(&r.out_w, dtype)?,
                    conv_w: pin(&r.conv_w, dtype)?,
                    decay: pin(&r.decay, DType::F32)?,
                    dt_bias: pin(&r.dt_bias, DType::F32)?,
                    norm: pin(&r.norm, DType::F32)?,
                    key_heads: r.key_heads,
                    heads: r.heads,
                    kd: r.kd,
                    vd: r.vd,
                    kernel_size: r.conv_w.dim(0)?,
                    eps: r.eps as f32,
                },
                MixerSpec::Attention(a) => MixerPtrs::Attention {
                    qkv_search: pin(&a.qkv_search_proj, dtype)?,
                    out_w: pin(&a.out_w, dtype)?,
                    q_scale: pin(&a.q_scale, DType::F32)?,
                    k_scale: pin(&a.k_scale, DType::F32)?,
                    sq_scale: pin(&a.sq_scale, DType::F32)?,
                    sk_scale: pin(&a.sk_scale, DType::F32)?,
                    heads: a.heads,
                    kv_heads: a.kv_heads,
                    dim: a.dim,
                    search_heads: a.search_heads,
                    search_dim: a.search_dim,
                    limit: a.limit,
                    group: a.group,
                    eps: a.eps as f32,
                },
            };
            let moe_in = SmPtrs {
                scale: pin(&l.moe_in.norm_scale, DType::F32)?,
                db: pin(&l.moe_in.down_and_back, dtype)?,
                up: pin(&l.moe_in.up, dtype)?,
                lowrank: l.moe_in.lowrank,
                has_back: l.moe_in.has_back,
                streams: l.moe_in.streams,
                eps: l.moe_in.eps as f32,
            };
            let moe = MoePtrs {
                router_w: pin(&l.moe.router_and_sg_w, dtype)?,
                gate_up: pin(&l.moe.gate_up, dtype)?,
                down: pin(&l.moe.down, dtype)?,
                shared_gu: pin(&l.moe.shared_gate_up, dtype)?,
                shared_dn: pin(&l.moe.shared_down, dtype)?,
                num_experts: l.moe.num_experts,
                top_k: l.moe.top_k,
                inner: l.moe.inner,
            };
            layer_ptrs.push(LayerPtrs { ngram, mix_in, mixer, moe_in, moe });
        }

        // Allocate raw CUDA resources (pinned host ring, per-slot events, non-blocking capture stream, cuBLAS handle)
        // AFTER all fallible Tensor/CudaSlice allocations, and capture both graphs inside a closure with full error cleanup.
        ensure!(
            spec.layers.iter().all(|l| l.mix_in.has_back && l.moe_in.has_back) && !spec.last_mix.has_back,
            "CudaDecodePlan expects layer StreamMix has_back=true and last_mix has_back=false"
        );
        let active_buf_addr = state.active_buf_device_addr();
        let mut host_pinned_raw: *mut c_void = std::ptr::null_mut();
        let mut slot_events = [std::ptr::null_mut(); HOST_RING_SLOTS];
        let mut cublas_handle: *mut c_void = std::ptr::null_mut();
        let mut cap_stream: *mut c_void = std::ptr::null_mut();
        let mut step_exec: *mut c_void = std::ptr::null_mut();
        let mut step_pick_exec: *mut c_void = std::ptr::null_mut();

        let capture_res: Result<()> = (|| -> Result<()> {
            check_cuda(unsafe { super::qwen4_cuda_malloc_host(&mut host_pinned_raw, host_pinned_bytes) }, "cudaMallocHost")?;
            for ev in &mut slot_events {
                check_cuda(unsafe { super::qwen4_cuda_event_create_notiming(ev) }, "cudaEventCreateWithFlags")?;
            }
            check_cuda(unsafe { super::qwen4_cuda_stream_create_nonblocking(&mut cap_stream) }, "cudaStreamCreateWithFlags")?;
            // Sync Candle's stream once before warming up/capturing on the dedicated non-blocking capture stream.
            stream.synchronize()?;
            {
                let (ws_p, _g) = cublas_ws.device_ptr_mut(&stream);
                check_cublas(
                    unsafe { super::qwen4_cublas_create(&mut cublas_handle, ws_p as *mut c_void, CUBLAS_WORKSPACE_BYTES, cap_stream) },
                    "qwen4_cublas_create",
                )?;
            }

            let (p_params, _g0) = d_params.device_ptr_mut(&stream);
            let (p_inv_axis, _g1) = d_inv_axis.device_ptr(&stream);
            let (p_inv_freq, _g2) = d_inv_freq.device_ptr(&stream);
            let (p_x_in, _g3) = d_x_in.device_ptr_mut(&stream);
            let (p_h_a, _g4) = d_h_a.device_ptr_mut(&stream);
            let (p_h_b, _g5) = d_h_b.device_ptr_mut(&stream);
            let (p_cos, _g6) = d_cos.device_ptr_mut(&stream);
            let (p_sin, _g7) = d_sin.device_ptr_mut(&stream);
            let (p_sm_normed, _g8) = d_sm_normed.device_ptr_mut(&stream);
            let (p_sm_low, _g9) = d_sm_low.device_ptr_mut(&stream);
            let (p_mixed, _g10) = d_mixed.device_ptr_mut(&stream);
            let (p_back, _g11) = d_back.device_ptr_mut(&stream);
            let (p_layer_out, _g12) = d_layer_out.device_ptr_mut(&stream);
            let (p_ngram_e, _g13) = d_ngram_e.device_ptr_mut(&stream);
            let (p_ngram_k, _g14) = d_ngram_k.device_ptr_mut(&stream);
            let (p_ngram_v, _g15) = d_ngram_v.device_ptr_mut(&stream);
            let (p_ngram_gated, _g16) = d_ngram_gated.device_ptr_mut(&stream);
            let (p_ngram_cin, _g17) = d_ngram_cin.device_ptr_mut(&stream);
            let (p_ngram_out, _g18) = d_ngram_out.device_ptr_mut(&stream);
            let (p_ngram_past_tmp, _g19) = d_ngram_past_tmp.device_ptr_mut(&stream);
            let (p_gdn_proj, _g20) = d_gdn_proj.device_ptr_mut(&stream);
            let (p_gdn_mixed, _g21) = d_gdn_mixed.device_ptr_mut(&stream);
            let (p_gdn_y, _g22) = d_gdn_y.device_ptr_mut(&stream);
            let (p_gdn_gated, _g23) = d_gdn_gated.device_ptr_mut(&stream);
            let (p_attn_proj, _g24) = d_attn_proj.device_ptr_mut(&stream);
            let (p_attn_q, _g25) = d_attn_q.device_ptr_mut(&stream);
            let (p_attn_sq, _g26) = d_attn_sq.device_ptr_mut(&stream);
            let (p_attn_scores, _g27) = d_attn_scores.device_ptr_mut(&stream);
            let (p_attn_sel, _g28) = d_attn_sel.device_ptr_mut(&stream);
            let (p_attn_lse, _g29) = d_attn_lse.device_ptr_mut(&stream);
            let (p_attn_part_out, _g30) = d_attn_part_out.device_ptr_mut(&stream);
            let (p_attn_y, _g31) = d_attn_y.device_ptr_mut(&stream);
            let (p_moe_router, _g32) = d_moe_router.device_ptr_mut(&stream);
            let (p_moe_top_idx, _g33) = d_moe_top_idx.device_ptr_mut(&stream);
            let (p_moe_top_w, _g34) = d_moe_top_w.device_ptr_mut(&stream);
            let (p_moe_shared_w, _g35) = d_moe_shared_w.device_ptr_mut(&stream);
            let (p_moe_inter, _g36) = d_moe_inter.device_ptr_mut(&stream);
            let (p_logits, _g37) = d_logits.device_ptr_mut(&stream);
            let (p_am_vals, _g38) = d_am_vals.device_ptr_mut(&stream);
            let (p_am_idxs, _g39) = d_am_idxs.device_ptr_mut(&stream);
            let (p_next_token, _g40) = d_next_token.device_ptr_mut(&stream);

            let (act_base, _ga) = state.active_buf.device_ptr_mut(&stream);
            let last_hidden_ptr = (act_base + state.layout.last_hidden_offset as u64) as *mut c_void;
            let mut slabs_guard = state.slabs.lock().unwrap_or_else(|e| e.into_inner());
            let slabs = &mut *slabs_guard;
            let (k_base, _gk) = slabs.k_slab.device_ptr_mut(&stream);
            let (v_base, _gv) = slabs.v_slab.device_ptr_mut(&stream);
            let (idx_base, _gi) = slabs.index_slab.device_ptr_mut(&stream);

            let raw_stream = cap_stream;

            // 1. Warm up every distinct cuBLAS GEMM shape BEFORE entering stream capture (caches cuBLASLt heuristics).
            let gemm = |trans_w: c_int, x: u64, w: u64, y: u64, n: usize, k: usize| -> Result<()> {
                let st = unsafe {
                    super::qwen4_cublas_gemm_1tok(
                        cublas_handle, trans_w, x as *const c_void, w as *const c_void, y as *mut c_void,
                        n as c_int, k as c_int, is_bf16,
                    )
                };
                check_cublas(st, "qwen4_cublas_gemm_1tok")
            };

            let mut warmed_rec = false;
            let mut warmed_attn = false;
            let mut warmed_moe = false;
            let mut warmed_ngram = false;
            for l in &layer_ptrs {
                if let Some(n) = &l.ngram
                    && !warmed_ngram
                {
                    gemm(0, p_ngram_e, n.key_w, p_ngram_k, wide, n.ngram_in)?;
                    gemm(0, p_ngram_e, n.val_w, p_ngram_v, hidden, n.ngram_in)?;
                    warmed_ngram = true;
                }
                match &l.mixer {
                    MixerPtrs::Recurrent { in_proj, out_w, key_heads, heads, kd, vd, .. } if !warmed_rec => {
                        let qkv = 2 * key_heads * kd + heads * vd;
                        let z = heads * vd;
                        gemm(1, p_mixed, *in_proj, p_gdn_proj, qkv + z + 2 * heads, hidden)?;
                        gemm(0, p_gdn_gated, *out_w, p_layer_out, hidden, z)?;
                        warmed_rec = true;
                    }
                    MixerPtrs::Attention { qkv_search, out_w, heads, kv_heads, dim, search_heads, search_dim, .. } if !warmed_attn => {
                        let pc = heads * 2 * dim + 2 * kv_heads * dim + (search_heads + 1) * search_dim;
                        gemm(1, p_mixed, *qkv_search, p_attn_proj, pc, hidden)?;
                        gemm(0, p_attn_y, *out_w, p_layer_out, hidden, heads * dim)?;
                        warmed_attn = true;
                    }
                    _ => {}
                }
                if !warmed_moe {
                    gemm(0, p_mixed, l.moe.router_w, p_moe_router, l.moe.num_experts + 1, hidden)?;
                    warmed_moe = true;
                }
            }
            gemm(0, p_mixed, lm_head_p, p_logits, vocab, hidden)?;
            check_cuda(unsafe { super::qwen4_cuda_stream_sync(cap_stream) }, "stream_sync(warmup)")?;

            // Helper emitting the entire 40-layer forward body into the active capture stream.
            let emit_body = |from_table: c_int, include_head: bool| -> Result<()> {
                let mut cur_h = p_h_a;
                let mut alt_h = p_h_b;

                // 0. Embed/replicate + 3D mRoPE cos/sin on GPU.
                let rc = unsafe {
                    if is_bf16 != 0 {
                        super::qwen4_graph_embed_rope_1tok_bf16(
                            p_params as *const c_void, embed_p as *const c_void, p_x_in as *const c_void,
                            p_inv_axis as *const i32, p_inv_freq as *const f32,
                            cur_h as *mut c_void, p_cos as *mut c_void, p_sin as *mut c_void,
                            hidden as c_int, hc as c_int, rotary as c_int, from_table, raw_stream,
                        )
                    } else {
                        super::qwen4_graph_embed_rope_1tok_f32(
                            p_params as *const c_void, embed_p as *const c_void, p_x_in as *const c_void,
                            p_inv_axis as *const i32, p_inv_freq as *const f32,
                            cur_h as *mut c_void, p_cos as *mut c_void, p_sin as *mut c_void,
                            hidden as c_int, hc as c_int, rotary as c_int, from_table, raw_stream,
                        )
                    }
                };
                check_cuda(rc, "graph_embed_rope_1tok")?;

                let run_sm = |sm: &SmPtrs, h_in: u64, mixed_out: *mut c_void, back_out: *mut c_void| -> Result<()> {
                    let rc = unsafe {
                        if is_bf16 != 0 {
                            super::qwen4_stream_mix_decode_bf16(
                                h_in as *const c_void, sm.scale as *const c_void, sm.db as *const c_void, sm.up as *const c_void,
                                p_sm_normed as *mut c_void, p_sm_low as *mut c_void, mixed_out, back_out,
                                hidden as c_int, sm.lowrank as c_int, sm.streams as c_int, sm.eps, raw_stream,
                            )
                        } else {
                            super::qwen4_stream_mix_decode_f32(
                                h_in as *const c_void, sm.scale as *const c_void, sm.db as *const c_void, sm.up as *const c_void,
                                p_sm_normed as *mut c_void, p_sm_low as *mut c_void, mixed_out, back_out,
                                hidden as c_int, sm.lowrank as c_int, sm.streams as c_int, sm.eps, raw_stream,
                            )
                        }
                    };
                    check_cuda(rc, "graph_stream_mix")
                };

                let run_add_back = |h_in: u64, h_out: u64| -> Result<()> {
                    let rc = unsafe {
                        if is_bf16 != 0 {
                            super::qwen4_add_back_bf16(
                                h_in as *const c_void, p_layer_out as *const c_void, p_back as *const c_void, h_out as *mut c_void,
                                1, hidden as c_int, hc as c_int, raw_stream,
                            )
                        } else {
                            super::qwen4_add_back_f32(
                                h_in as *const c_void, p_layer_out as *const c_void, p_back as *const c_void, h_out as *mut c_void,
                                1, hidden as c_int, hc as c_int, raw_stream,
                            )
                        }
                    };
                    check_cuda(rc, "graph_add_back")
                };

                let (mut rec_idx, mut attn_idx) = (0usize, 0usize);
                for l in &layer_ptrs {
                    // Optional Layer-1 Ngram
                    if let Some(n) = &l.ngram {
                        gemm(0, p_ngram_e, n.key_w, p_ngram_k, wide, n.ngram_in)?;
                        gemm(0, p_ngram_e, n.val_w, p_ngram_v, hidden, n.ngram_in)?;
                        let keep = (n.kernel_size - 1) * n.dilation;
                        let past_off = state.layout.ngram_conv_offset.expect("ngram_conv slot");
                        let past_ptr = if keep > 0 { (act_base + past_off as u64) as *mut c_void } else { std::ptr::null_mut() };
                        let past_out_ptr = if keep > 0 { p_ngram_past_tmp as *mut c_void } else { std::ptr::null_mut() };
                        let rc = unsafe {
                            if is_bf16 != 0 {
                                super::qwen4_ngram_bf16(
                                    cur_h as *const c_void, p_ngram_k as *const c_void, p_ngram_v as *const c_void,
                                    n.key_scale as *const c_void, n.query_scale as *const c_void, n.conv_scale as *const c_void,
                                    past_ptr as *const c_void, n.conv_w as *const c_void,
                                    p_ngram_gated as *mut c_void, p_ngram_cin as *mut c_void,
                                    p_ngram_out as *mut c_void, past_out_ptr,
                                    1, hidden as c_int, n.streams as c_int, n.kernel_size as c_int, n.dilation as c_int, n.eps, raw_stream,
                                )
                            } else {
                                super::qwen4_ngram_f32(
                                    cur_h as *const c_void, p_ngram_k as *const c_void, p_ngram_v as *const c_void,
                                    n.key_scale as *const c_void, n.query_scale as *const c_void, n.conv_scale as *const c_void,
                                    past_ptr as *const c_void, n.conv_w as *const c_void,
                                    p_ngram_gated as *mut c_void, p_ngram_cin as *mut c_void,
                                    p_ngram_out as *mut c_void, past_out_ptr,
                                    1, hidden as c_int, n.streams as c_int, n.kernel_size as c_int, n.dilation as c_int, n.eps, raw_stream,
                                )
                            }
                        };
                        check_cuda(rc, "graph_ngram")?;
                        if keep > 0 {
                            super::memcpy_d2d_async(past_ptr, past_out_ptr as *const c_void, state.layout.ngram_conv_bytes, raw_stream)?;
                        }
                        let rc_add = unsafe {
                            if is_bf16 != 0 {
                                super::qwen4_graph_add_inplace_bf16(cur_h as *mut c_void, p_ngram_out as *const c_void, wide as c_int, raw_stream)
                            } else {
                                super::qwen4_graph_add_inplace_f32(cur_h as *mut c_void, p_ngram_out as *const c_void, wide as c_int, raw_stream)
                            }
                        };
                        check_cuda(rc_add, "graph_ngram_add")?;
                    }

                    // Mix in -> Mixer
                    run_sm(&l.mix_in, cur_h, p_mixed as *mut c_void, p_back as *mut c_void)?;
                    match &l.mixer {
                        MixerPtrs::Recurrent { in_proj, out_w, conv_w, decay, dt_bias, norm, key_heads, heads, kd, vd, kernel_size, eps } => {
                            let qkv = 2 * key_heads * kd + heads * vd;
                            let z = heads * vd;
                            gemm(1, p_mixed, *in_proj, p_gdn_proj, qkv + z + 2 * heads, hidden)?;
                            let mem_ptr = (act_base + state.layout.rec_mem_offsets[rec_idx] as u64) as *mut c_void;
                            let conv_ptr = if *kernel_size > 1 {
                                (act_base + state.layout.rec_conv_offsets[rec_idx] as u64) as *mut c_void
                            } else {
                                std::ptr::null_mut()
                            };
                            let rc = unsafe {
                                if is_bf16 != 0 {
                                    super::qwen4_gdn_decode_step_bf16(
                                        p_gdn_proj as *const c_void, conv_ptr as *const c_void, *conv_w as *const c_void,
                                        mem_ptr as *const c_void, *decay as *const c_void, *dt_bias as *const c_void, *norm as *const c_void,
                                        p_gdn_mixed as *mut f32, p_gdn_y as *mut f32, p_gdn_gated as *mut c_void, mem_ptr, conv_ptr,
                                        *key_heads as c_int, *heads as c_int, *kd as c_int, *vd as c_int, *kernel_size as c_int, *eps, raw_stream,
                                    )
                                } else {
                                    super::qwen4_gdn_decode_step_f32(
                                        p_gdn_proj as *const c_void, conv_ptr as *const c_void, *conv_w as *const c_void,
                                        mem_ptr as *const c_void, *decay as *const c_void, *dt_bias as *const c_void, *norm as *const c_void,
                                        p_gdn_mixed as *mut f32, p_gdn_y as *mut f32, p_gdn_gated as *mut c_void, mem_ptr, conv_ptr,
                                        *key_heads as c_int, *heads as c_int, *kd as c_int, *vd as c_int, *kernel_size as c_int, *eps, raw_stream,
                                    )
                                }
                            };
                            check_cuda(rc, "graph_gdn")?;
                            gemm(0, p_gdn_gated, *out_w, p_layer_out, hidden, z)?;
                            rec_idx += 1;
                        }
                        MixerPtrs::Attention {
                            qkv_search, out_w, q_scale, k_scale, sq_scale, sk_scale,
                            heads, kv_heads, dim, search_heads, search_dim, limit, group, eps,
                        } => {
                            let pc = heads * 2 * dim + 2 * kv_heads * dim + (search_heads + 1) * search_dim;
                            gemm(1, p_mixed, *qkv_search, p_attn_proj, pc, hidden)?;
                            let k_ptr = (k_base + (attn_idx * state.layout.kv_layer_bytes) as u64) as *mut c_void;
                            let v_ptr = (v_base + (attn_idx * state.layout.kv_layer_bytes) as u64) as *mut c_void;
                            let idx_ptr = (idx_base + (attn_idx * state.layout.index_layer_elems * 4) as u64) as *mut f32;
                            let tail_ptr = (act_base + state.layout.attn_tail_offsets[attn_idx] as u64) as *mut c_void;
                            let rc = unsafe {
                                if is_bf16 != 0 {
                                    super::qwen4_graph_attn_1tok_bf16(
                                        p_params as *const c_void, p_attn_proj as *const c_void, p_cos as *const c_void, p_sin as *const c_void,
                                        *q_scale as *const c_void, *k_scale as *const c_void, *sq_scale as *const c_void, *sk_scale as *const c_void,
                                        p_attn_q as *mut c_void, p_attn_sq as *mut f32, p_attn_scores as *mut f32, p_attn_sel as *mut c_int,
                                        p_attn_lse as *mut f32, p_attn_part_out as *mut f32,
                                        k_ptr, v_ptr, idx_ptr, tail_ptr, p_attn_y as *mut c_void,
                                        *heads as c_int, *kv_heads as c_int, *dim as c_int, *search_heads as c_int, *search_dim as c_int,
                                        rotary as c_int, *limit as c_int, *group as c_int, *eps, raw_stream,
                                    )
                                } else {
                                    super::qwen4_graph_attn_1tok_f32(
                                        p_params as *const c_void, p_attn_proj as *const c_void, p_cos as *const c_void, p_sin as *const c_void,
                                        *q_scale as *const c_void, *k_scale as *const c_void, *sq_scale as *const c_void, *sk_scale as *const c_void,
                                        p_attn_q as *mut c_void, p_attn_sq as *mut f32, p_attn_scores as *mut f32, p_attn_sel as *mut c_int,
                                        p_attn_lse as *mut f32, p_attn_part_out as *mut f32,
                                        k_ptr, v_ptr, idx_ptr, tail_ptr, p_attn_y as *mut c_void,
                                        *heads as c_int, *kv_heads as c_int, *dim as c_int, *search_heads as c_int, *search_dim as c_int,
                                        rotary as c_int, *limit as c_int, *group as c_int, *eps, raw_stream,
                                    )
                                }
                            };
                            check_cuda(rc, "graph_attn_1tok")?;
                            gemm(0, p_attn_y, *out_w, p_layer_out, hidden, heads * dim)?;
                            attn_idx += 1;
                        }
                    }

                    // add_back (ping-pong cur_h -> alt_h)
                    run_add_back(cur_h, alt_h)?;
                    std::mem::swap(&mut cur_h, &mut alt_h);

                    // MoE in -> MoE -> add_back
                    run_sm(&l.moe_in, cur_h, p_mixed as *mut c_void, p_back as *mut c_void)?;
                    gemm(0, p_mixed, l.moe.router_w, p_moe_router, l.moe.num_experts + 1, hidden)?;
                    let rc_moe = unsafe {
                        if is_bf16 != 0 {
                            super::qwen4_moe_decode_fused_bf16(
                                p_mixed as *const c_void, p_moe_router as *const c_void,
                                l.moe.gate_up as *const c_void, l.moe.down as *const c_void,
                                l.moe.shared_gu as *const c_void, l.moe.shared_dn as *const c_void,
                                p_layer_out as *mut c_void,
                                p_moe_top_idx as *mut u32, p_moe_top_w as *mut f32, p_moe_shared_w as *mut f32,
                                p_moe_inter as *mut c_void,
                                hidden as c_int, l.moe.inner as c_int, l.moe.num_experts as c_int, l.moe.top_k as c_int, raw_stream,
                            )
                        } else {
                            super::qwen4_moe_decode_fused_f32(
                                p_mixed as *const c_void, p_moe_router as *const c_void,
                                l.moe.gate_up as *const c_void, l.moe.down as *const c_void,
                                l.moe.shared_gu as *const c_void, l.moe.shared_dn as *const c_void,
                                p_layer_out as *mut c_void,
                                p_moe_top_idx as *mut u32, p_moe_top_w as *mut f32, p_moe_shared_w as *mut f32,
                                p_moe_inter as *mut c_void,
                                hidden as c_int, l.moe.inner as c_int, l.moe.num_experts as c_int, l.moe.top_k as c_int, raw_stream,
                            )
                        }
                    };
                    check_cuda(rc_moe, "graph_moe")?;
                    run_add_back(cur_h, alt_h)?;
                    std::mem::swap(&mut cur_h, &mut alt_h);
                }

                // If MTP is present, save the 4-stream HC residual before last_mix into active_buf.pending_h!
                if let Some(ph_off) = state.layout.pending_h_offset {
                    let ph_ptr = (act_base + ph_off as u64) as *mut c_void;
                    check_cuda(
                        unsafe { super::qwen4_cuda_memcpy_d2d_async(ph_ptr, cur_h as *const c_void, wide * dt_b, raw_stream) },
                        "graph_save_pending_h",
                    )?;
                }

                // Final last_mix -> writes directly into active_buf.last_hidden!
                let last_sm = SmPtrs {
                    scale: last_mix_p.0,
                    db: last_mix_p.1,
                    up: last_mix_p.2,
                    lowrank: spec.last_mix.lowrank,
                    has_back: false,
                    streams: spec.last_mix.streams,
                    eps: spec.last_mix.eps as f32,
                };
                let _ = last_sm.has_back;
                run_sm(&last_sm, cur_h, last_hidden_ptr, std::ptr::null_mut())?;

                if include_head {
                    gemm(0, last_hidden_ptr as u64, lm_head_p, p_logits, vocab, hidden)?;
                    let rc_am = unsafe {
                        if is_bf16 != 0 {
                            super::qwen4_argmax_bf16(
                                p_logits as *const c_void, p_am_vals as *mut f32, p_am_idxs as *mut u32,
                                p_next_token as *mut u32, vocab, raw_stream,
                            )
                        } else {
                            super::qwen4_argmax_f32(
                                p_logits as *const c_void, p_am_vals as *mut f32, p_am_idxs as *mut u32,
                                p_next_token as *mut u32, vocab, raw_stream,
                            )
                        }
                    };
                    check_cuda(rc_am, "graph_argmax")?;
                }
                Ok(())
            };

            // 2. Capture step_graph (x_in -> 40 layers -> active_buf.last_hidden).
            check_cuda(unsafe { super::qwen4_graph_begin_capture(raw_stream) }, "begin_capture(step)")?;
            if let Err(e) = emit_body(0, false) {
                unsafe { super::qwen4_graph_abort_capture(raw_stream) };
                return Err(e);
            }
            check_cuda(unsafe { super::qwen4_graph_end_capture_and_instantiate(raw_stream, &mut step_exec) }, "end_capture(step)")?;

            // 3. Capture step_and_pick_graph (embed[token_id] -> 40 layers -> active_buf.last_hidden -> lm_head -> argmax).
            check_cuda(unsafe { super::qwen4_graph_begin_capture(raw_stream) }, "begin_capture(step_pick)")?;
            if let Err(e) = emit_body(1, true) {
                unsafe { super::qwen4_graph_abort_capture(raw_stream) };
                return Err(e);
            }
            check_cuda(unsafe { super::qwen4_graph_end_capture_and_instantiate(raw_stream, &mut step_pick_exec) }, "end_capture(step_pick)")?;

            check_cublas(unsafe { super::qwen4_cublas_set_stream(cublas_handle, stream_ptr(&stream)) }, "cublasSetStream")?;
            Ok(())
        })();

        // Always destroy the temporary capture stream.
        unsafe { super::qwen4_cuda_stream_destroy(cap_stream) };

        if let Err(e) = capture_res {
            unsafe {
                super::qwen4_graph_destroy(step_exec);
                super::qwen4_graph_destroy(step_pick_exec);
                super::qwen4_cublas_destroy(cublas_handle);
                for ev in slot_events {
                    if !ev.is_null() {
                        super::qwen4_cuda_event_destroy(ev);
                    }
                }
                super::qwen4_cuda_free_host(host_pinned_raw);
            }
            return Err(e);
        }

        Ok(Self {
            dev,
            dtype,
            hidden,
            vocab_size: vocab,
            ngram_e_bytes,
            active_buf_addr,
            _keep_alive: keep_alive,
            cublas_handle,
            _cublas_ws: cublas_ws,
            step_exec,
            step_pick_exec,
            host_pinned: host_pinned_raw as *mut u8,
            host_slot_stride,
            host_ring_idx: 0,
            slot_events,
            d_params,
            _d_inv_axis: d_inv_axis,
            _d_inv_freq: d_inv_freq,
            d_x_in,
            _d_h_a: d_h_a,
            _d_h_b: d_h_b,
            _d_cos: d_cos,
            _d_sin: d_sin,
            _d_sm_normed: d_sm_normed,
            _d_sm_low: d_sm_low,
            _d_mixed: d_mixed,
            _d_back: d_back,
            _d_layer_out: d_layer_out,
            d_ngram_e,
            _d_ngram_k: d_ngram_k,
            _d_ngram_v: d_ngram_v,
            _d_ngram_gated: d_ngram_gated,
            _d_ngram_cin: d_ngram_cin,
            _d_ngram_out: d_ngram_out,
            _d_ngram_past_tmp: d_ngram_past_tmp,
            _d_gdn_proj: d_gdn_proj,
            _d_gdn_mixed: d_gdn_mixed,
            _d_gdn_y: d_gdn_y,
            _d_gdn_gated: d_gdn_gated,
            _d_attn_proj: d_attn_proj,
            _d_attn_q: d_attn_q,
            _d_attn_sq: d_attn_sq,
            _d_attn_scores: d_attn_scores,
            _d_attn_sel: d_attn_sel,
            _d_attn_lse: d_attn_lse,
            _d_attn_part_out: d_attn_part_out,
            _d_attn_y: d_attn_y,
            _d_moe_router: d_moe_router,
            _d_moe_top_idx: d_moe_top_idx,
            _d_moe_top_w: d_moe_top_w,
            _d_moe_shared_w: d_moe_shared_w,
            _d_moe_inter: d_moe_inter,
            _d_logits: d_logits,
            _d_am_vals: d_am_vals,
            _d_am_idxs: d_am_idxs,
            d_next_token,
        })
    }

    pub fn matches_state(&self, state: &CudaState) -> bool {
        state.active_buf_device_addr() == self.active_buf_addr
    }

    fn upload_step_inputs(&mut self, token_id: u32, pos: [u32; 3], past_len: usize, ngram_bytes: Option<&[u8]>) -> Result<()> {
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let raw_stream = stream_ptr(&stream);

        let slot = self.host_ring_idx % HOST_RING_SLOTS;
        self.host_ring_idx = self.host_ring_idx.wrapping_add(1);
        // Ensure any earlier async H2D DMA from this pinned ring slot has completed before overwriting it.
        check_cuda(unsafe { super::qwen4_cuda_event_sync(self.slot_events[slot]) }, "event_sync(host_ring)")?;
        let slot_base = unsafe { self.host_pinned.add(slot * self.host_slot_stride) };

        let params = DecodeStepParams { token_id, pos, past_len: past_len as i32 };
        unsafe {
            std::ptr::write(slot_base as *mut DecodeStepParams, params);
        }
        {
            let (dst_p, _g) = self.d_params.device_ptr_mut(&stream);
            check_cuda(
                unsafe {
                    super::qwen4_cuda_memcpy_h2d_async(
                        dst_p as *mut c_void,
                        slot_base as *const c_void,
                        std::mem::size_of::<DecodeStepParams>(),
                        raw_stream,
                    )
                },
                "h2d(DecodeStepParams)",
            )?;
        }

        if let Some(bytes) = ngram_bytes {
            ensure!(
                bytes.len() == self.ngram_e_bytes && HOST_NGRAM_OFFSET + bytes.len() <= self.host_slot_stride,
                "ngram_e_bytes length mismatch: {} vs {}",
                bytes.len(),
                self.ngram_e_bytes
            );
            let ngram_host = unsafe { slot_base.add(HOST_NGRAM_OFFSET) };
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ngram_host, bytes.len());
            }
            let (dst_ng, _g) = self.d_ngram_e.device_ptr_mut(&stream);
            check_cuda(
                unsafe {
                    super::qwen4_cuda_memcpy_h2d_async(
                        dst_ng as *mut c_void,
                        ngram_host as *const c_void,
                        bytes.len(),
                        raw_stream,
                    )
                },
                "h2d(ngram_e)",
            )?;
        }
        check_cuda(unsafe { super::qwen4_cuda_event_record(self.slot_events[slot], raw_stream) }, "event_record(host_ring)")?;
        Ok(())
    }

    /// Launches `step_graph` for `Model::read` (`T = 1`, untraced, arbitrary embedding `x_in[1, hidden]`).
    pub fn launch_step(&mut self, x_in: &Tensor, pos: [u32; 3], past_len: usize, ngram_bytes: Option<&[u8]>) -> Result<()> {
        let x_in = if x_in.is_contiguous() { x_in.clone() } else { x_in.contiguous()? };
        ensure!(x_in.dtype() == self.dtype && x_in.dims() == [1, self.hidden], "graph launch_step x_in shape/dtype mismatch");
        self.upload_step_inputs(0, pos, past_len, ngram_bytes)?;
        let stream = self.dev.cuda_stream();
        let raw_stream = stream_ptr(&stream);
        {
            let (xs, xl) = x_in.storage_and_layout();
            let Storage::Cuda(xc) = &*xs else { bail!("x_in must be on CUDA"); };
            ensure!(self.dev.same_device(&xc.device), "graph launch_step x_in on wrong CUDA device");
            let (xp, _gx) = storage_const_ptr(xc, xl, &stream, self.dtype)?;
            let (dst_x, _gd) = self.d_x_in.device_ptr_mut(&stream);
            super::memcpy_d2d_async(dst_x as *mut c_void, xp, self.hidden * self.dtype.size_in_bytes(), raw_stream)?;
        }
        check_cuda(unsafe { super::qwen4_graph_launch(self.step_exec, raw_stream) }, "cudaGraphLaunch(step)")
    }

    /// Launches `step_and_pick_graph` for `Session::write(Pick::Best)`: 1 graph launch + 4-byte D2H readback.
    pub fn launch_step_and_pick(&mut self, token_id: u32, pos: [u32; 3], past_len: usize, ngram_bytes: Option<&[u8]>) -> Result<u32> {
        ensure!((token_id as usize) < self.vocab_size, "token_id {token_id} >= vocab_size {}", self.vocab_size);
        self.upload_step_inputs(token_id, pos, past_len, ngram_bytes)?;
        let stream = self.dev.cuda_stream();
        let raw_stream = stream_ptr(&stream);
        check_cuda(unsafe { super::qwen4_graph_launch(self.step_pick_exec, raw_stream) }, "cudaGraphLaunch(step_pick)")?;
        let mut next_tok: u32 = 0;
        let (src_tok, _gt) = self.d_next_token.device_ptr(&stream);
        check_cuda(
            unsafe {
                super::qwen4_cuda_memcpy_d2h_sync(
                    (&mut next_tok as *mut u32) as *mut c_void,
                    src_tok as *const c_void,
                    std::mem::size_of::<u32>(),
                    raw_stream,
                )
            },
            "d2h(next_token)",
        )?;
        Ok(next_tok)
    }
}
