//! Native Qwen4 MTP (`K <= 7`, default `K = 4`) speculative decoding, single-pass `V = K + 1` CUDA Graph verify,
//! zero-weight-read GDN prefix-commit rollback, and incremental deferred snapshot materialization (Stage P2.6B).

use super::graph::{AttentionSpec, DecodePlanSpec, MixerSpec, MoeSpec, StreamMixSpec};
use super::state::{CudaSnapshotPool, CudaState};
use super::{check_cuda, memcpy_d2d_async, set_device, storage_const_ptr, stream_ptr};
use anyhow::{Result, bail, ensure};
use candle_core::backend::BackendDevice;
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use candle_core::{CudaDevice, DType, Storage, Tensor};
use std::ffi::{c_int, c_void};

const CUBLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
const MTP_MAX_V: usize = 8;
const HOST_NGRAM_OFFSET: usize = 64;

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
struct DecodeStepParams {
    token_id: u32,
    pos: [u32; 3],
    past_len: i32,
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
struct MtpDraftParams {
    base_pos: [u32; 3],
    base_past_len: i32,
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
struct MtpVerifyParams {
    tokens: [u32; MTP_MAX_V],
    base_pos: [u32; 3],
    past_len: i32,
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
struct MtpCatchupParams {
    token_id: u32,
    pos: [u32; 3],
    past_len: i32,
    h_src_row: i32,
}

pub struct MtpPlanSpec {
    pub pre_fc_norm_emb_scale: Tensor,
    pub pre_fc_norm_hid_scale: Tensor,
    pub fc_embedding_w: Tensor,
    pub fc_hidden_w: Tensor,
    pub mix_in: StreamMixSpec,
    pub attn: AttentionSpec,
    pub moe_in: StreamMixSpec,
    pub moe: MoeSpec,
    pub last_mix: StreamMixSpec,
    pub eps: f64,
}

pub struct SpecBatchResult {
    /// `accepted + 1` verified tokens `[t_out_0, ..., t_out_accepted]`.
    pub tokens: Vec<u32>,
    /// The `K` drafted tokens `[d_1, ..., d_K]`.
    pub draft_tokens: Vec<u32>,
    /// Number of drafted tokens accepted (`0..=K`).
    pub accepted: usize,
    pub base_kv_len: usize,
    pub base_pos: u32,
}

fn tensor_dev_ptr(t: &Tensor, expected_dtype: DType, dev: &CudaDevice) -> Result<(Tensor, u64)> {
    let t = if t.is_contiguous() { t.clone() } else { t.contiguous()? };
    ensure!(t.dtype() == expected_dtype, "mtp graph weight dtype mismatch: {:?} vs {expected_dtype:?}", t.dtype());
    let stream = dev.cuda_stream();
    let p = {
        let (s, l) = t.storage_and_layout();
        let Storage::Cuda(c) = &*s else {
            bail!("mtp graph weight must reside on CUDA");
        };
        ensure!(dev.same_device(&c.device), "mtp graph weight on wrong CUDA device");
        let (p, _g) = storage_const_ptr(c, l, &stream, expected_dtype)?;
        p as u64
    };
    Ok((t, p))
}

fn check_cublas(code: c_int, ctx: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        bail!("cuBLAS error {code} in {ctx}");
    }
}

pub struct CudaMtpPlan {
    dev: CudaDevice,
    dtype: DType,
    k_draft: usize,
    v_tokens: usize,
    hidden: usize,
    hc_count: usize,
    ngram_in: usize,
    has_ngram: bool,
    attn_tail_bytes: usize,
    total_fixed_bytes: usize,
    active_buf_addr: u64,
    k_slab_addr: u64,
    v_slab_addr: u64,
    idx_slab_addr: u64,
    mtp_k_slab_addr: u64,
    mtp_v_slab_addr: u64,
    mtp_idx_slab_addr: u64,

    // Offsets & geometry for zero-weight-read commit_range
    num_rec: usize,
    num_attn: usize,
    rec_heads: usize,
    rec_kd: usize,
    rec_vd: usize,
    rec_conv_keep: usize,
    rec_qkv_dim: usize,
    ngram_keep: usize,
    ngram_conv_offset: u64,
    last_hidden_offset: u64,
    pending_h_offset: u64,
    mtp_tail_offset: u64,
    attn_group: usize,
    attn_tail_stride: usize,
    d_rec_mem_offsets: CudaSlice<u64>,
    d_rec_conv_offsets: CudaSlice<u64>,
    d_attn_tail_offsets: CudaSlice<u64>,

    cublas: *mut c_void,
    draft_exec: *mut c_void,
    catchup_exec: *mut c_void,
    verify_exec: *mut c_void,

    // Pinned host staging buffers
    host_draft_ptr: *mut u8,
    host_verify_ptr: *mut u8,
    host_verify_bytes: usize,
    host_catchup_ptr: *mut u8,
    host_catchup_slot_bytes: usize,

    // Device parameter & output buffers
    d_draft_params: CudaSlice<u8>,
    d_draft_toks: CudaSlice<u32>,
    d_verify_params: CudaSlice<u8>,
    d_verify_ngram_rows: CudaSlice<u8>,
    d_target_toks: CudaSlice<u32>,
    d_catchup_params: CudaSlice<u8>,

    // Backup / rollback / commit scratch
    verify_backup: CudaSlice<u8>,
    materialize_scratch: CudaSlice<u8>,
    d_mtp_tail_per_step: CudaSlice<u8>,
    d_commit_gdn_steps: CudaSlice<f32>,
    d_commit_gdn_qkv: CudaSlice<u8>,
    d_commit_ngram_cin: CudaSlice<u8>,
    d_commit_attn_sk_cs: CudaSlice<u8>,
    d_commit_last_hidden: CudaSlice<u8>,
    d_commit_pending_h: CudaSlice<u8>,

    // Kept alive for the lifetime of the captured graphs
    _scratch: Vec<CudaSlice<u8>>,
    _scratch_f32: Vec<CudaSlice<f32>>,
    _scratch_i32: Vec<CudaSlice<i32>>,
    _scratch_u32: Vec<CudaSlice<u32>>,
    _keep_alive: Vec<Tensor>,
}

// Safety: CudaMtpPlan is owned exclusively by one CudaState (&mut self for every launch) and binds only
// to its own CudaDevice + cublasHandle_t + cudaGraphExec_t handles.
unsafe impl Send for CudaMtpPlan {}

impl Drop for CudaMtpPlan {
    fn drop(&mut self) {
        let _ = set_device(&self.dev);
        let _ = self.dev.cuda_stream().synchronize();
        unsafe {
            if !self.draft_exec.is_null() {
                let _ = super::qwen4_graph_destroy(self.draft_exec);
                self.draft_exec = std::ptr::null_mut();
            }
            if !self.catchup_exec.is_null() {
                let _ = super::qwen4_graph_destroy(self.catchup_exec);
                self.catchup_exec = std::ptr::null_mut();
            }
            if !self.verify_exec.is_null() {
                let _ = super::qwen4_graph_destroy(self.verify_exec);
                self.verify_exec = std::ptr::null_mut();
            }
            if !self.cublas.is_null() {
                let _ = super::qwen4_cublas_destroy(self.cublas);
                self.cublas = std::ptr::null_mut();
            }
            if !self.host_draft_ptr.is_null() {
                let _ = super::qwen4_cuda_free_host(self.host_draft_ptr as *mut c_void);
                self.host_draft_ptr = std::ptr::null_mut();
            }
            if !self.host_verify_ptr.is_null() {
                let _ = super::qwen4_cuda_free_host(self.host_verify_ptr as *mut c_void);
                self.host_verify_ptr = std::ptr::null_mut();
            }
            if !self.host_catchup_ptr.is_null() {
                let _ = super::qwen4_cuda_free_host(self.host_catchup_ptr as *mut c_void);
                self.host_catchup_ptr = std::ptr::null_mut();
            }
        }
    }
}

impl CudaMtpPlan {
    pub fn matches_state(&self, cs: &CudaState, k_draft: usize) -> bool {
        if self.k_draft != k_draft || !cs.layout.has_mtp {
            return false;
        }
        let stream = cs.dev.cuda_stream();
        let (act, _) = cs.active_buf.device_ptr(&stream);
        let slabs = cs.slabs.lock().unwrap_or_else(|e| e.into_inner());
        let (k, _) = slabs.k_slab.device_ptr(&stream);
        let (v, _) = slabs.v_slab.device_ptr(&stream);
        let (i, _) = slabs.index_slab.device_ptr(&stream);
        let (Some(mk), Some(mv), Some(mi)) = (&slabs.mtp_k_slab, &slabs.mtp_v_slab, &slabs.mtp_index_slab) else {
            return false;
        };
        let (mkp, _) = mk.device_ptr(&stream);
        let (mvp, _) = mv.device_ptr(&stream);
        let (mip, _) = mi.device_ptr(&stream);
        act == self.active_buf_addr
            && k == self.k_slab_addr
            && v == self.v_slab_addr
            && i == self.idx_slab_addr
            && mkp == self.mtp_k_slab_addr
            && mvp == self.mtp_v_slab_addr
            && mip == self.mtp_idx_slab_addr
    }

    pub fn build(spec: &DecodePlanSpec, mtp: &MtpPlanSpec, cs: &mut CudaState, k_draft: usize) -> Result<Self> {
        ensure!((1..MTP_MAX_V).contains(&k_draft), "k_draft must be in 1..{}", MTP_MAX_V);
        ensure!(cs.layout.has_mtp, "CudaState was built without MTP slabs");
        let v_tokens = k_draft + 1;
        let dev = cs.dev.clone();
        set_device(&dev)?;
        let dtype = spec.dtype;
        ensure!(matches!(dtype, DType::F32 | DType::BF16), "CudaMtpPlan supports F32/BF16");
        let is_bf16: c_int = if dtype == DType::BF16 { 1 } else { 0 };
        let dtype_bytes = dtype.size_in_bytes();
        let hidden = spec.hidden;
        let hc_count = spec.hc_count;
        let wide = hidden * hc_count;
        let vocab = spec.vocab_size;
        let rotary = spec.rotary;
        ensure!(cs.layout.rec_conv_keep <= 8, "rec_conv_keep {} > 8", cs.layout.rec_conv_keep);
        ensure!(cs.layout.rec_kd <= 128, "rec_kd {} > 128", cs.layout.rec_kd);
        ensure!(cs.layout.attn_dim <= 256 && cs.layout.attn_search_dim <= 256, "attn dim/search_dim > 256");
        let ngram_keep_chk = cs.layout.ngram_shape.map_or(0, |(h, _)| h);
        ensure!(ngram_keep_chk <= 16, "ngram_keep {} > 16", ngram_keep_chk);
        let max_inner_all = spec
            .layers
            .iter()
            .map(|l| l.moe.inner)
            .fold(mtp.moe.inner, usize::max);
        let max_topk_all = spec
            .layers
            .iter()
            .map(|l| l.moe.top_k)
            .fold(mtp.moe.top_k, usize::max);
        ensure!(max_topk_all <= 32, "moe top_k {max_topk_all} > 32");
        ensure!(
            v_tokens * hidden.max(max_inner_all) * dtype_bytes <= 48 * 1024,
            "verify MoE SMEM exceeds 48 KB for v_tokens={v_tokens} hidden={hidden} inner={max_inner_all} dtype={dtype:?}"
        );

        let pending_h_offset = cs.layout.pending_h_offset.ok_or_else(|| anyhow::anyhow!("missing pending_h_offset"))? as u64;
        let mtp_tail_offset = cs.layout.mtp_tail_offset.ok_or_else(|| anyhow::anyhow!("missing mtp_tail_offset"))? as u64;
        let last_hidden_offset = cs.layout.last_hidden_offset as u64;
        let ngram_conv_offset = cs.layout.ngram_conv_offset.map_or(u64::MAX, |o| o as u64);
        let ngram_keep = cs.layout.ngram_shape.map_or(0, |(h, _)| h);

        // Pin all weight tensors & resolve stable device pointers.
        let mut keep_alive: Vec<Tensor> = Vec::new();
        let mut pin = |t: &Tensor, dt: DType| -> Result<u64> {
            let (kept, ptr) = tensor_dev_ptr(t, dt, &dev)?;
            keep_alive.push(kept);
            Ok(ptr)
        };

        let embed_p = pin(&spec.embed, dtype)?;
        let lm_head_p = pin(&spec.lm_head_w, dtype)?;
        let last_mix_p = (
            pin(&spec.last_mix.norm_scale, DType::F32)?,
            pin(&spec.last_mix.down_and_back, dtype)?,
            pin(&spec.last_mix.up, dtype)?,
        );

        // MTP weights
        let mtp_emb_scale_p = pin(&mtp.pre_fc_norm_emb_scale, DType::F32)?;
        let mtp_hid_scale_p = pin(&mtp.pre_fc_norm_hid_scale, DType::F32)?;
        let mtp_fc_emb_p = pin(&mtp.fc_embedding_w, dtype)?;
        let mtp_fc_hid_p = pin(&mtp.fc_hidden_w, dtype)?;
        let mtp_mix_in_p = (
            pin(&mtp.mix_in.norm_scale, DType::F32)?,
            pin(&mtp.mix_in.down_and_back, dtype)?,
            pin(&mtp.mix_in.up, dtype)?,
        );
        let mtp_attn_p = (
            pin(&mtp.attn.qkv_search_proj, dtype)?,
            pin(&mtp.attn.out_w, dtype)?,
            pin(&mtp.attn.q_scale, DType::F32)?,
            pin(&mtp.attn.k_scale, DType::F32)?,
            pin(&mtp.attn.sq_scale, DType::F32)?,
            pin(&mtp.attn.sk_scale, DType::F32)?,
        );
        let mtp_moe_in_p = (
            pin(&mtp.moe_in.norm_scale, DType::F32)?,
            pin(&mtp.moe_in.down_and_back, dtype)?,
            pin(&mtp.moe_in.up, dtype)?,
        );
        let mtp_moe_p = (
            pin(&mtp.moe.router_and_sg_w, dtype)?,
            pin(&mtp.moe.gate_up, dtype)?,
            pin(&mtp.moe.down, dtype)?,
            pin(&mtp.moe.shared_gate_up, dtype)?,
            pin(&mtp.moe.shared_down, dtype)?,
        );
        let mtp_last_mix_p = (
            pin(&mtp.last_mix.norm_scale, DType::F32)?,
            pin(&mtp.last_mix.down_and_back, dtype)?,
            pin(&mtp.last_mix.up, dtype)?,
        );

        struct SmPtrs {
            scale: u64,
            db: u64,
            up: u64,
            lowrank: usize,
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
            streams: usize,
            kernel_size: usize,
            dilation: usize,
            eps: f32,
        }
        struct RecPtrs {
            rec_idx: usize,
            in_proj_all: u64,
            out_w: u64,
            conv_w: u64,
            decay: u64,
            dt_bias: u64,
            norm: u64,
            key_heads: usize,
            heads: usize,
            kd: usize,
            vd: usize,
            eps: f32,
        }
        struct AttnPtrs {
            attn_idx: usize,
            qkv_search_proj: u64,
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
        }
        enum MixPtrs {
            Rec(RecPtrs),
            Attn(AttnPtrs),
        }
        struct MoePtrs {
            router_sg: u64,
            gate_up: u64,
            down: u64,
            shared_gu: u64,
            shared_down: u64,
            num_experts: usize,
            top_k: usize,
            inner: usize,
        }
        struct LayerPtrs {
            ngram: Option<NgramPtrs>,
            mix_in: SmPtrs,
            mixer: MixPtrs,
            moe_in: SmPtrs,
            moe: MoePtrs,
        }

        let mut layer_ptrs = Vec::with_capacity(spec.layers.len());
        let (mut r_i, mut a_i) = (0usize, 0usize);
        let mut max_lowrank = spec.last_mix.lowrank.max(mtp.mix_in.lowrank).max(mtp.moe_in.lowrank).max(mtp.last_mix.lowrank);
        let mut max_gdn_proj = 0usize;
        let mut max_gdn_qkv = 0usize;
        let mut max_gdn_y = 0usize;
        let mut max_attn_proj = mtp.attn.heads * 2 * mtp.attn.dim + 2 * mtp.attn.kv_heads * mtp.attn.dim + (mtp.attn.search_heads + 1) * mtp.attn.search_dim;
        let mut max_attn_q = mtp.attn.heads * mtp.attn.dim;
        let mut max_attn_sq = mtp.attn.search_heads * mtp.attn.search_dim;
        let mut max_attn_heads = mtp.attn.heads;
        let mut max_attn_dim = mtp.attn.dim;
        let mut max_attn_groups = (cs.layout.cap / mtp.attn.group).max(1);
        let mut max_attn_sel = (mtp.attn.limit / mtp.attn.group).max(1);
        let mut max_experts = mtp.moe.num_experts;
        let mut max_top_k = mtp.moe.top_k;
        let mut max_moe_inner = mtp.moe.inner;
        let mut ngram_in = 0usize;
        let mut has_ngram = false;

        for l in &spec.layers {
            max_lowrank = max_lowrank.max(l.mix_in.lowrank).max(l.moe_in.lowrank);
            let ngram = if let Some(n) = &l.ngram {
                has_ngram = true;
                ngram_in = n.ngram_in;
                Some(NgramPtrs {
                    key_w: pin(&n.key_w, dtype)?,
                    val_w: pin(&n.val_w, dtype)?,
                    key_scale: pin(&n.key_scale, DType::F32)?,
                    query_scale: pin(&n.query_scale, DType::F32)?,
                    conv_scale: pin(&n.conv_scale, DType::F32)?,
                    conv_w: pin(&n.conv_w, dtype)?,
                    ngram_in: n.ngram_in,
                    streams: n.streams,
                    kernel_size: n.conv_w.dim(0)?,
                    dilation: n.dilation,
                    eps: n.eps as f32,
                })
            } else {
                None
            };
            let mix_in = SmPtrs {
                scale: pin(&l.mix_in.norm_scale, DType::F32)?,
                db: pin(&l.mix_in.down_and_back, dtype)?,
                up: pin(&l.mix_in.up, dtype)?,
                lowrank: l.mix_in.lowrank,
                streams: l.mix_in.streams,
                eps: l.mix_in.eps as f32,
            };
            let mixer = match &l.mixer {
                MixerSpec::Recurrent(r) => {
                    let qkv = 2 * r.key_heads * r.kd + r.heads * r.vd;
                    let proj = qkv + r.heads * r.vd + 2 * r.heads;
                    max_gdn_proj = max_gdn_proj.max(proj);
                    max_gdn_qkv = max_gdn_qkv.max(qkv);
                    max_gdn_y = max_gdn_y.max(r.heads * r.vd);
                    let idx = r_i;
                    r_i += 1;
                    MixPtrs::Rec(RecPtrs {
                        rec_idx: idx,
                        in_proj_all: pin(&r.in_proj_all, dtype)?,
                        out_w: pin(&r.out_w, dtype)?,
                        conv_w: pin(&r.conv_w, dtype)?,
                        decay: pin(&r.decay, DType::F32)?,
                        dt_bias: pin(&r.dt_bias, DType::F32)?,
                        norm: pin(&r.norm, DType::F32)?,
                        key_heads: r.key_heads,
                        heads: r.heads,
                        kd: r.kd,
                        vd: r.vd,
                        eps: r.eps as f32,
                    })
                }
                MixerSpec::Attention(a) => {
                    let proj = a.heads * 2 * a.dim + 2 * a.kv_heads * a.dim + (a.search_heads + 1) * a.search_dim;
                    max_attn_proj = max_attn_proj.max(proj);
                    max_attn_q = max_attn_q.max(a.heads * a.dim);
                    max_attn_sq = max_attn_sq.max(a.search_heads * a.search_dim);
                    max_attn_heads = max_attn_heads.max(a.heads);
                    max_attn_dim = max_attn_dim.max(a.dim);
                    max_attn_groups = max_attn_groups.max((cs.layout.cap / a.group).max(1));
                    max_attn_sel = max_attn_sel.max((a.limit / a.group).max(1));
                    let idx = a_i;
                    a_i += 1;
                    MixPtrs::Attn(AttnPtrs {
                        attn_idx: idx,
                        qkv_search_proj: pin(&a.qkv_search_proj, dtype)?,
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
                    })
                }
            };
            let moe_in = SmPtrs {
                scale: pin(&l.moe_in.norm_scale, DType::F32)?,
                db: pin(&l.moe_in.down_and_back, dtype)?,
                up: pin(&l.moe_in.up, dtype)?,
                lowrank: l.moe_in.lowrank,
                streams: l.moe_in.streams,
                eps: l.moe_in.eps as f32,
            };
            max_experts = max_experts.max(l.moe.num_experts);
            max_top_k = max_top_k.max(l.moe.top_k);
            max_moe_inner = max_moe_inner.max(l.moe.inner);
            let moe = MoePtrs {
                router_sg: pin(&l.moe.router_and_sg_w, dtype)?,
                gate_up: pin(&l.moe.gate_up, dtype)?,
                down: pin(&l.moe.down, dtype)?,
                shared_gu: pin(&l.moe.shared_gate_up, dtype)?,
                shared_down: pin(&l.moe.shared_down, dtype)?,
                num_experts: l.moe.num_experts,
                top_k: l.moe.top_k,
                inner: l.moe.inner,
            };
            layer_ptrs.push(LayerPtrs { ngram, mix_in, mixer, moe_in, moe });
        }

        // Static GPU scratch & parameter buffers
        let mut scratch: Vec<CudaSlice<u8>> = Vec::new();
        let mut scratch_f32: Vec<CudaSlice<f32>> = Vec::new();
        let mut scratch_i32: Vec<CudaSlice<i32>> = Vec::new();
        let mut scratch_u32: Vec<CudaSlice<u32>> = Vec::new();

        let alloc_u8 = |v: &mut Vec<CudaSlice<u8>>, bytes: usize| -> Result<u64> {
            let s = dev.alloc_zeros::<u8>(bytes.max(256))?;
            let p = {
                let st = dev.cuda_stream();
                let (p, _) = s.device_ptr(&st);
                p
            };
            v.push(s);
            Ok(p)
        };
        let alloc_f32 = |v: &mut Vec<CudaSlice<f32>>, len: usize| -> Result<u64> {
            let s = dev.alloc_zeros::<f32>(len.max(16))?;
            let p = {
                let st = dev.cuda_stream();
                let (p, _) = s.device_ptr(&st);
                p
            };
            v.push(s);
            Ok(p)
        };
        let alloc_i32 = |v: &mut Vec<CudaSlice<i32>>, len: usize| -> Result<u64> {
            let s = dev.alloc_zeros::<i32>(len.max(16))?;
            let p = {
                let st = dev.cuda_stream();
                let (p, _) = s.device_ptr(&st);
                p
            };
            v.push(s);
            Ok(p)
        };
        let alloc_u32 = |v: &mut Vec<CudaSlice<u32>>, len: usize| -> Result<u64> {
            let s = dev.alloc_zeros::<u32>(len.max(16))?;
            let p = {
                let st = dev.cuda_stream();
                let (p, _) = s.device_ptr(&st);
                p
            };
            v.push(s);
            Ok(p)
        };

        // Upload RoPE tables + active_buf offset tables
        let inv_axis_vec: Vec<i32> = spec.inv_freq.iter().map(|&(a, _)| a as i32).collect();
        let inv_freq_vec: Vec<f32> = spec.inv_freq.iter().map(|&(_, f)| f).collect();
        let d_inv_axis = dev.clone_htod(&inv_axis_vec)?;
        let d_inv_freq = dev.clone_htod(&inv_freq_vec)?;
        let (p_inv_axis, p_inv_freq) = {
            let st = dev.cuda_stream();
            let (a, _) = d_inv_axis.device_ptr(&st);
            let (f, _) = d_inv_freq.device_ptr(&st);
            (a, f)
        };
        scratch_i32.push(d_inv_axis);
        scratch_f32.push(d_inv_freq);

        let rec_mem_off_vec: Vec<u64> = cs.layout.rec_mem_offsets.iter().map(|&o| o as u64).collect();
        let rec_conv_off_vec: Vec<u64> = cs.layout.rec_conv_offsets.iter().map(|&o| o as u64).collect();
        let attn_tail_off_vec: Vec<u64> = cs.layout.attn_tail_offsets.iter().map(|&o| o as u64).collect();
        let d_rec_mem_offsets = dev.clone_htod(if rec_mem_off_vec.is_empty() { &[0u64][..] } else { &rec_mem_off_vec })?;
        let d_rec_conv_offsets = dev.clone_htod(if rec_conv_off_vec.is_empty() { &[0u64][..] } else { &rec_conv_off_vec })?;
        let d_attn_tail_offsets = dev.clone_htod(if attn_tail_off_vec.is_empty() { &[0u64][..] } else { &attn_tail_off_vec })?;

        // cuBLAS workspace
        let p_cublas_ws = alloc_u8(&mut scratch, CUBLAS_WORKSPACE_BYTES)?;

        // Parameter / I/O buffers
        let d_draft_params = dev.alloc_zeros::<u8>(std::mem::size_of::<MtpDraftParams>().max(32))?;
        let d_draft_toks = dev.alloc_zeros::<u32>(k_draft + 1)?;
        let d_verify_params = dev.alloc_zeros::<u8>(std::mem::size_of::<MtpVerifyParams>().max(64))?;
        let d_verify_ngram_rows = dev.alloc_zeros::<u8>((v_tokens * ngram_in * dtype_bytes).max(256))?;
        let d_target_toks = dev.alloc_zeros::<u32>(v_tokens)?;
        let d_catchup_params = dev.alloc_zeros::<u8>(std::mem::size_of::<MtpCatchupParams>().max(32))?;

        let (p_draft_params, p_draft_toks, p_verify_params, p_verify_ngram_rows, p_target_toks, p_catchup_params) = {
            let st = dev.cuda_stream();
            (
                d_draft_params.device_ptr(&st).0,
                d_draft_toks.device_ptr(&st).0,
                d_verify_params.device_ptr(&st).0,
                d_verify_ngram_rows.device_ptr(&st).0,
                d_target_toks.device_ptr(&st).0,
                d_catchup_params.device_ptr(&st).0,
            )
        };

        // Backup, materialize, and commit buffers
        let verify_backup = dev.alloc_zeros::<u8>(cs.layout.total_fixed_bytes)?;
        let materialize_scratch = dev.alloc_zeros::<u8>(cs.layout.total_fixed_bytes)?;
        let d_mtp_tail_per_step = dev.alloc_zeros::<u8>((v_tokens * cs.layout.attn_tail_bytes).max(256))?;
        let step_stride_f32 = cs.layout.rec_kd + cs.layout.rec_vd + 2;
        let commit_gdn_steps_elems = (cs.layout.num_rec * v_tokens * cs.layout.rec_heads * step_stride_f32).max(16);
        let d_commit_gdn_steps = dev.alloc_zeros::<f32>(commit_gdn_steps_elems)?;
        let d_commit_gdn_qkv = dev.alloc_zeros::<u8>((cs.layout.num_rec * v_tokens * cs.layout.rec_qkv_dim * dtype_bytes).max(256))?;
        let d_commit_ngram_cin = dev.alloc_zeros::<u8>((v_tokens * wide * dtype_bytes).max(256))?;
        let d_commit_attn_sk_cs = dev.alloc_zeros::<u8>((cs.layout.num_attn * v_tokens * cs.layout.attn_tail_stride * dtype_bytes).max(256))?;
        let d_commit_last_hidden = dev.alloc_zeros::<u8>((v_tokens * hidden * dtype_bytes).max(256))?;
        let d_commit_pending_h = dev.alloc_zeros::<u8>((v_tokens * wide * dtype_bytes).max(256))?;

        let (
            p_mtp_tail_per_step,
            p_commit_gdn_steps,
            p_commit_gdn_qkv,
            p_commit_ngram_cin,
            p_commit_attn_sk_cs,
            p_commit_last_hidden,
            p_commit_pending_h,
        ) = {
            let st = dev.cuda_stream();
            (
                d_mtp_tail_per_step.device_ptr(&st).0,
                d_commit_gdn_steps.device_ptr(&st).0,
                d_commit_gdn_qkv.device_ptr(&st).0,
                d_commit_ngram_cin.device_ptr(&st).0,
                d_commit_attn_sk_cs.device_ptr(&st).0,
                d_commit_last_hidden.device_ptr(&st).0,
                d_commit_pending_h.device_ptr(&st).0,
            )
        };

        // Shared computation scratch sized for `v_tokens`!
        let p_step_params = alloc_u8(&mut scratch, (k_draft + 1) * std::mem::size_of::<DecodeStepParams>())?;
        let p_h_a = alloc_u8(&mut scratch, v_tokens * wide * dtype_bytes)?;
        let p_h_b = alloc_u8(&mut scratch, v_tokens * wide * dtype_bytes)?;
        let p_cos = alloc_u8(&mut scratch, v_tokens * rotary * dtype_bytes)?;
        let p_sin = alloc_u8(&mut scratch, v_tokens * rotary * dtype_bytes)?;
        let p_e_norm = alloc_u8(&mut scratch, hidden * dtype_bytes)?;
        let p_h_norm = alloc_u8(&mut scratch, wide * dtype_bytes)?;
        let p_e_proj = alloc_u8(&mut scratch, hidden * dtype_bytes)?;
        let p_h_proj = alloc_u8(&mut scratch, wide * dtype_bytes)?;
        let p_mtp_last = alloc_u8(&mut scratch, hidden * dtype_bytes)?;

        let p_sm_normed = alloc_u8(&mut scratch, v_tokens * wide * dtype_bytes)?;
        let p_sm_db = alloc_u8(&mut scratch, v_tokens * (max_lowrank + hc_count) * dtype_bytes)?;
        let p_sm_low = alloc_u8(&mut scratch, v_tokens * max_lowrank * dtype_bytes)?;
        let p_sm_back = alloc_u8(&mut scratch, v_tokens * hc_count * dtype_bytes)?;
        let p_sm_up = alloc_u8(&mut scratch, v_tokens * wide * dtype_bytes)?;
        let p_layer_in = alloc_u8(&mut scratch, v_tokens * hidden * dtype_bytes)?;
        let p_layer_out = alloc_u8(&mut scratch, v_tokens * hidden * dtype_bytes)?;

        // Ngram V scratch
        let p_ng_k = alloc_u8(&mut scratch, v_tokens * wide * dtype_bytes)?;
        let p_ng_v = alloc_u8(&mut scratch, v_tokens * hidden * dtype_bytes)?;
        let p_ng_gated = alloc_u8(&mut scratch, v_tokens * wide * dtype_bytes)?;
        let p_ng_out = alloc_u8(&mut scratch, v_tokens * wide * dtype_bytes)?;
        let p_ng_past_tmp = alloc_u8(&mut scratch, cs.layout.ngram_conv_bytes.max(256))?;

        // GDN V scratch
        let p_gdn_proj = alloc_u8(&mut scratch, v_tokens * max_gdn_proj * dtype_bytes)?;
        let p_gdn_mixed = alloc_f32(&mut scratch_f32, v_tokens * max_gdn_qkv)?;
        let p_gdn_y = alloc_f32(&mut scratch_f32, v_tokens * max_gdn_y)?;
        let p_gdn_gated = alloc_u8(&mut scratch, v_tokens * max_gdn_y * dtype_bytes)?;

        // Attention V scratch
        let p_attn_proj = alloc_u8(&mut scratch, v_tokens * max_attn_proj * dtype_bytes)?;
        let p_attn_q = alloc_u8(&mut scratch, v_tokens * max_attn_q * dtype_bytes)?;
        let p_attn_sq = alloc_f32(&mut scratch_f32, v_tokens * max_attn_sq)?;
        let p_attn_scores = alloc_f32(&mut scratch_f32, v_tokens * max_attn_groups)?;
        let p_attn_sel = alloc_i32(&mut scratch_i32, v_tokens * max_attn_sel)?;
        let p_attn_lse = alloc_f32(&mut scratch_f32, v_tokens * 64 * max_attn_heads)?;
        let p_attn_part = alloc_f32(&mut scratch_f32, v_tokens * 64 * max_attn_heads * max_attn_dim)?;
        let p_attn_out = alloc_u8(&mut scratch, v_tokens * max_attn_q * dtype_bytes)?;

        // MoE V scratch (plus 1-tok MTP MoE)
        let p_moe_router = alloc_u8(&mut scratch, v_tokens * (max_experts + 1) * dtype_bytes)?;
        let p_moe_top_idx = alloc_u32(&mut scratch_u32, v_tokens * max_top_k)?;
        let p_moe_top_w = alloc_f32(&mut scratch_f32, v_tokens * max_top_k)?;
        let p_moe_shared_w = alloc_f32(&mut scratch_f32, v_tokens)?;
        let p_moe_unique_e = alloc_u32(&mut scratch_u32, v_tokens * max_top_k)?;
        let p_moe_unique_mask = alloc_u32(&mut scratch_u32, v_tokens * max_top_k)?;
        let p_moe_unique_slot = alloc_u8(&mut scratch, v_tokens * max_top_k * MTP_MAX_V)?;
        let p_moe_num_unique = alloc_i32(&mut scratch_i32, 4)?;
        let p_moe_inter = alloc_u8(&mut scratch, v_tokens * (max_top_k + 1) * max_moe_inner * dtype_bytes)?;
        let p_moe_part = alloc_u8(&mut scratch, v_tokens * max_top_k * hidden * dtype_bytes)?;
        let p_moe_shared_gu = alloc_u8(&mut scratch, v_tokens * 2 * max_moe_inner * dtype_bytes)?;
        let p_moe_shared_inter = alloc_u8(&mut scratch, v_tokens * max_moe_inner * dtype_bytes)?;
        let p_moe_shared_out = alloc_u8(&mut scratch, v_tokens * hidden * dtype_bytes)?;

        // Logits + argmax scratch (V rows for verify, 1 row for draft)
        let p_logits = alloc_u8(&mut scratch, v_tokens * vocab * dtype_bytes)?;
        let p_am_vals = alloc_f32(&mut scratch_f32, 1024)?;
        let p_am_idxs = alloc_u32(&mut scratch_u32, 1024)?;

        // Allocate pinned host buffers
        let mut host_draft_ptr: *mut c_void = std::ptr::null_mut();
        let mut host_verify_ptr: *mut c_void = std::ptr::null_mut();
        let mut host_catchup_ptr: *mut c_void = std::ptr::null_mut();
        let host_draft_bytes = std::mem::size_of::<MtpDraftParams>() + 16;
        let host_verify_bytes = HOST_NGRAM_OFFSET + (v_tokens * ngram_in * dtype_bytes).max(64);
        let host_catchup_slot_bytes = 32usize;
        check_cuda(unsafe { super::qwen4_cuda_malloc_host(&mut host_draft_ptr, host_draft_bytes) }, "malloc_host(draft)")?;
        if let Err(e) = check_cuda(unsafe { super::qwen4_cuda_malloc_host(&mut host_verify_ptr, host_verify_bytes) }, "malloc_host(verify)") {
            unsafe { let _ = super::qwen4_cuda_free_host(host_draft_ptr); }
            return Err(e);
        }
        if let Err(e) = check_cuda(
            unsafe { super::qwen4_cuda_malloc_host(&mut host_catchup_ptr, MTP_MAX_V * host_catchup_slot_bytes) },
            "malloc_host(catchup)",
        ) {
            unsafe {
                let _ = super::qwen4_cuda_free_host(host_draft_ptr);
                let _ = super::qwen4_cuda_free_host(host_verify_ptr);
            }
            return Err(e);
        }

        // Dedicated non-blocking capture stream (sync main_stream first so all async scratch/table allocs are visible!).
        let main_stream = dev.cuda_stream();
        let main_raw_stream = stream_ptr(&main_stream);
        main_stream.synchronize()?;
        let mut cap_stream: *mut c_void = std::ptr::null_mut();
        if let Err(e) = check_cuda(unsafe { super::qwen4_cuda_stream_create_nonblocking(&mut cap_stream) }, "create_cap_stream(mtp)") {
            unsafe {
                let _ = super::qwen4_cuda_free_host(host_draft_ptr);
                let _ = super::qwen4_cuda_free_host(host_verify_ptr);
                let _ = super::qwen4_cuda_free_host(host_catchup_ptr);
            }
            return Err(e);
        }

        // Create dedicated cuBLAS handle with static 32 MB workspace bound to cap_stream
        let mut cublas: *mut c_void = std::ptr::null_mut();
        if let Err(e) = check_cublas(
            unsafe { super::qwen4_cublas_create(&mut cublas, p_cublas_ws as *mut c_void, CUBLAS_WORKSPACE_BYTES, cap_stream) },
            "cublas_create(mtp)",
        ) {
            unsafe {
                let _ = super::qwen4_cuda_stream_destroy(cap_stream);
                let _ = super::qwen4_cuda_free_host(host_draft_ptr);
                let _ = super::qwen4_cuda_free_host(host_verify_ptr);
                let _ = super::qwen4_cuda_free_host(host_catchup_ptr);
            }
            return Err(e);
        }

        let (act_base, k_base, v_base, idx_base, mtp_k_base, mtp_v_base, mtp_idx_base) = {
            let act = cs.active_buf.device_ptr_mut(&main_stream).0;
            let mut slabs = cs.slabs.lock().unwrap_or_else(|e| e.into_inner());
            let k = slabs.k_slab.device_ptr_mut(&main_stream).0;
            let v = slabs.v_slab.device_ptr_mut(&main_stream).0;
            let i = slabs.index_slab.device_ptr_mut(&main_stream).0;
            let mk = slabs.mtp_k_slab.as_mut().expect("mtp_k_slab").device_ptr_mut(&main_stream).0;
            let mv = slabs.mtp_v_slab.as_mut().expect("mtp_v_slab").device_ptr_mut(&main_stream).0;
            let mi = slabs.mtp_index_slab.as_mut().expect("mtp_index_slab").device_ptr_mut(&main_stream).0;
            (act, k, v, i, mk, mv, mi)
        };

        let mut draft_exec: *mut c_void = std::ptr::null_mut();
        let mut catchup_exec: *mut c_void = std::ptr::null_mut();
        let mut verify_exec: *mut c_void = std::ptr::null_mut();

        let capture_res: Result<()> = (|| {
            check_cublas(unsafe { super::qwen4_cublas_set_stream(cublas, cap_stream) }, "cublas_set_stream(cap)")?;
            let raw_stream = cap_stream;

            let gemm = |trans_w: c_int, x: u64, w: u64, y: u64, m: usize, n: usize, k: usize| -> Result<()> {
                check_cublas(
                    unsafe {
                        super::qwen4_cublas_gemm(
                            cublas, trans_w, x as *const c_void, w as *const c_void, y as *mut c_void,
                            m as c_int, n as c_int, k as c_int, is_bf16,
                        )
                    },
                    "qwen4_cublas_gemm",
                )
            };

            let run_sm = |sm: &SmPtrs, h_ptr: u64, out_ptr: u64, back_ptr: *mut c_void, tokens: usize| -> Result<()> {
                let rc1 = unsafe {
                    if is_bf16 != 0 {
                        super::qwen4_rmsnorm_bf16(
                            h_ptr as *const c_void, sm.scale as *const c_void, p_sm_normed as *mut c_void,
                            tokens as c_int, sm.streams as c_int, hidden as c_int, sm.eps, raw_stream,
                        )
                    } else {
                        super::qwen4_rmsnorm_f32(
                            h_ptr as *const c_void, sm.scale as *const c_void, p_sm_normed as *mut c_void,
                            tokens as c_int, sm.streams as c_int, hidden as c_int, sm.eps, raw_stream,
                        )
                    }
                };
                check_cuda(rc1, "mtp_sm_rmsnorm")?;
                let has_back = !back_ptr.is_null();
                let db_cols = sm.lowrank + if has_back { sm.streams } else { 0 };
                gemm(1, p_sm_normed, sm.db, p_sm_db, tokens, db_cols, wide)?;
                let rc2 = unsafe {
                    if is_bf16 != 0 {
                        super::qwen4_stream_mix_split_act_bf16(
                            p_sm_db as *const c_void, p_sm_low as *mut c_void, back_ptr,
                            tokens as c_int, sm.lowrank as c_int, sm.streams as c_int, raw_stream,
                        )
                    } else {
                        super::qwen4_stream_mix_split_act_f32(
                            p_sm_db as *const c_void, p_sm_low as *mut c_void, back_ptr,
                            tokens as c_int, sm.lowrank as c_int, sm.streams as c_int, raw_stream,
                        )
                    }
                };
                check_cuda(rc2, "mtp_sm_split")?;
                gemm(1, p_sm_low, sm.up, p_sm_up, tokens, wide, sm.lowrank)?;
                let rc3 = unsafe {
                    if is_bf16 != 0 {
                        super::qwen4_stream_mix_sigmoid_mean_bf16(
                            p_sm_up as *const c_void, p_sm_normed as *const c_void, out_ptr as *mut c_void,
                            tokens as c_int, hidden as c_int, sm.streams as c_int, raw_stream,
                        )
                    } else {
                        super::qwen4_stream_mix_sigmoid_mean_f32(
                            p_sm_up as *const c_void, p_sm_normed as *const c_void, out_ptr as *mut c_void,
                            tokens as c_int, hidden as c_int, sm.streams as c_int, raw_stream,
                        )
                    }
                };
                check_cuda(rc3, "mtp_sm_mean")
            };

            let run_add_back = |h_in: u64, h_out: u64, tokens: usize| -> Result<()> {
                let rc = unsafe {
                    if is_bf16 != 0 {
                        super::qwen4_add_back_bf16(
                            h_in as *const c_void, p_layer_out as *const c_void, p_sm_back as *const c_void,
                            h_out as *mut c_void, tokens as c_int, hidden as c_int, hc_count as c_int, raw_stream,
                        )
                    } else {
                        super::qwen4_add_back_f32(
                            h_in as *const c_void, p_layer_out as *const c_void, p_sm_back as *const c_void,
                            h_out as *mut c_void, tokens as c_int, hidden as c_int, hc_count as c_int, raw_stream,
                        )
                    }
                };
                check_cuda(rc, "mtp_add_back")
            };

            let mtp_mix_in = SmPtrs {
                scale: mtp_mix_in_p.0,
                db: mtp_mix_in_p.1,
                up: mtp_mix_in_p.2,
                lowrank: mtp.mix_in.lowrank,
                streams: mtp.mix_in.streams,
                eps: mtp.mix_in.eps as f32,
            };
            let mtp_moe_in = SmPtrs {
                scale: mtp_moe_in_p.0,
                db: mtp_moe_in_p.1,
                up: mtp_moe_in_p.2,
                lowrank: mtp.moe_in.lowrank,
                streams: mtp.moe_in.streams,
                eps: mtp.moe_in.eps as f32,
            };
            let mtp_last_sm = SmPtrs {
                scale: mtp_last_mix_p.0,
                db: mtp_last_mix_p.1,
                up: mtp_last_mix_p.2,
                lowrank: mtp.last_mix.lowrank,
                streams: mtp.last_mix.streams,
                eps: mtp.last_mix.eps as f32,
            };
            let mtp_attn_proj_cols = mtp.attn.heads * 2 * mtp.attn.dim
                + 2 * mtp.attn.kv_heads * mtp.attn.dim
                + (mtp.attn.search_heads + 1) * mtp.attn.search_dim;
            let mtp_tail_ptr = (act_base + mtp_tail_offset) as *mut c_void;

            // Helper emitting 1 MTP layer step (after e_norm/h_norm/cos/sin/step_params are prepared).
            let emit_mtp_1tok_layer = |step_params_addr: u64, save_tail_0: bool, do_head_step: Option<usize>| -> Result<()> {
                // Fuse: e_proj = e_norm @ fc_embedding (M=1), h_proj = h_norm @ fc_hidden (M=hc_count)
                gemm(0, p_e_norm, mtp_fc_emb_p, p_e_proj, 1, hidden, hidden)?;
                gemm(0, p_h_norm, mtp_fc_hid_p, p_h_proj, hc_count, hidden, hidden)?;
                let rc_fuse = unsafe {
                    if is_bf16 != 0 {
                        super::qwen4_mtp_fuse_add_bf16(
                            p_e_proj as *const c_void, p_h_proj as *const c_void, p_h_a as *mut c_void,
                            hidden as c_int, wide as c_int, raw_stream,
                        )
                    } else {
                        super::qwen4_mtp_fuse_add_f32(
                            p_e_proj as *const c_void, p_h_proj as *const c_void, p_h_a as *mut c_void,
                            hidden as c_int, wide as c_int, raw_stream,
                        )
                    }
                };
                check_cuda(rc_fuse, "mtp_fuse_add")?;

                // MTP attention
                run_sm(&mtp_mix_in, p_h_a, p_layer_in, p_sm_back as *mut c_void, 1)?;
                gemm(1, p_layer_in, mtp_attn_p.0, p_attn_proj, 1, mtp_attn_proj_cols, hidden)?;
                let rc_a = unsafe {
                    if is_bf16 != 0 {
                        super::qwen4_graph_attn_1tok_bf16(
                            step_params_addr as *const c_void,
                            p_attn_proj as *const c_void, p_cos as *const c_void, p_sin as *const c_void,
                            mtp_attn_p.2 as *const c_void, mtp_attn_p.3 as *const c_void,
                            mtp_attn_p.4 as *const c_void, mtp_attn_p.5 as *const c_void,
                            p_attn_q as *mut c_void, p_attn_sq as *mut f32, p_attn_scores as *mut f32,
                            p_attn_sel as *mut c_int, p_attn_lse as *mut f32, p_attn_part as *mut f32,
                            mtp_k_base as *mut c_void, mtp_v_base as *mut c_void, mtp_idx_base as *mut f32,
                            mtp_tail_ptr, p_attn_out as *mut c_void,
                            mtp.attn.heads as c_int, mtp.attn.kv_heads as c_int, mtp.attn.dim as c_int,
                            mtp.attn.search_heads as c_int, mtp.attn.search_dim as c_int, rotary as c_int,
                            mtp.attn.limit as c_int, mtp.attn.group as c_int, mtp.attn.eps as f32, raw_stream,
                        )
                    } else {
                        super::qwen4_graph_attn_1tok_f32(
                            step_params_addr as *const c_void,
                            p_attn_proj as *const c_void, p_cos as *const c_void, p_sin as *const c_void,
                            mtp_attn_p.2 as *const c_void, mtp_attn_p.3 as *const c_void,
                            mtp_attn_p.4 as *const c_void, mtp_attn_p.5 as *const c_void,
                            p_attn_q as *mut c_void, p_attn_sq as *mut f32, p_attn_scores as *mut f32,
                            p_attn_sel as *mut c_int, p_attn_lse as *mut f32, p_attn_part as *mut f32,
                            mtp_k_base as *mut c_void, mtp_v_base as *mut c_void, mtp_idx_base as *mut f32,
                            mtp_tail_ptr, p_attn_out as *mut c_void,
                            mtp.attn.heads as c_int, mtp.attn.kv_heads as c_int, mtp.attn.dim as c_int,
                            mtp.attn.search_heads as c_int, mtp.attn.search_dim as c_int, rotary as c_int,
                            mtp.attn.limit as c_int, mtp.attn.group as c_int, mtp.attn.eps as f32, raw_stream,
                        )
                    }
                };
                check_cuda(rc_a, "mtp_attn_1tok")?;
                if save_tail_0 {
                    // Save exact mtp_tail right after draft step 0 (cell L) into d_mtp_tail_per_step[0]!
                    check_cuda(
                        unsafe {
                            super::qwen4_cuda_memcpy_d2d_async(
                                p_mtp_tail_per_step as *mut c_void,
                                mtp_tail_ptr as *const c_void,
                                cs.layout.attn_tail_bytes,
                                raw_stream,
                            )
                        },
                        "save_mtp_tail_0",
                    )?;
                }
                gemm(0, p_attn_out, mtp_attn_p.1, p_layer_out, 1, hidden, mtp.attn.heads * mtp.attn.dim)?;
                run_add_back(p_h_a, p_h_b, 1)?;

                // MTP MoE (writes final 4-stream HC residual back to p_h_a)
                run_sm(&mtp_moe_in, p_h_b, p_layer_in, p_sm_back as *mut c_void, 1)?;
                gemm(0, p_layer_in, mtp_moe_p.0, p_moe_router, 1, mtp.moe.num_experts + 1, hidden)?;
                let rc_moe = unsafe {
                    if is_bf16 != 0 {
                        super::qwen4_moe_decode_fused_bf16(
                            p_layer_in as *const c_void, p_moe_router as *const c_void,
                            mtp_moe_p.1 as *const c_void, mtp_moe_p.2 as *const c_void,
                            mtp_moe_p.3 as *const c_void, mtp_moe_p.4 as *const c_void,
                            p_layer_out as *mut c_void,
                            p_moe_top_idx as *mut u32, p_moe_top_w as *mut f32, p_moe_shared_w as *mut f32,
                            p_moe_inter as *mut c_void,
                            hidden as c_int, mtp.moe.inner as c_int, mtp.moe.num_experts as c_int, mtp.moe.top_k as c_int,
                            raw_stream,
                        )
                    } else {
                        super::qwen4_moe_decode_fused_f32(
                            p_layer_in as *const c_void, p_moe_router as *const c_void,
                            mtp_moe_p.1 as *const c_void, mtp_moe_p.2 as *const c_void,
                            mtp_moe_p.3 as *const c_void, mtp_moe_p.4 as *const c_void,
                            p_layer_out as *mut c_void,
                            p_moe_top_idx as *mut u32, p_moe_top_w as *mut f32, p_moe_shared_w as *mut f32,
                            p_moe_inter as *mut c_void,
                            hidden as c_int, mtp.moe.inner as c_int, mtp.moe.num_experts as c_int, mtp.moe.top_k as c_int,
                            raw_stream,
                        )
                    }
                };
                check_cuda(rc_moe, "mtp_moe_1tok")?;
                run_add_back(p_h_b, p_h_a, 1)?;

                if let Some(step_idx) = do_head_step {
                    run_sm(&mtp_last_sm, p_h_a, p_mtp_last, std::ptr::null_mut(), 1)?;
                    gemm(0, p_mtp_last, lm_head_p, p_logits, 1, vocab, hidden)?;
                    let dst_tok_ptr = (p_draft_toks + ((step_idx + 1) * std::mem::size_of::<u32>()) as u64) as *mut u32;
                    let rc_am = unsafe {
                        if is_bf16 != 0 {
                            super::qwen4_argmax_bf16(
                                p_logits as *const c_void, p_am_vals as *mut f32, p_am_idxs as *mut u32,
                                dst_tok_ptr, vocab, raw_stream,
                            )
                        } else {
                            super::qwen4_argmax_f32(
                                p_logits as *const c_void, p_am_vals as *mut f32, p_am_idxs as *mut u32,
                                dst_tok_ptr, vocab, raw_stream,
                            )
                        }
                    };
                    check_cuda(rc_am, "mtp_draft_argmax")?;
                }
                Ok(())
            };

            // 1. Warm up every distinct cuBLAS GEMM shape on cap_stream before graph capture (zero state mutation!).
            gemm(0, p_e_norm, mtp_fc_emb_p, p_e_proj, 1, hidden, hidden)?;
            gemm(0, p_h_norm, mtp_fc_hid_p, p_h_proj, hc_count, hidden, hidden)?;
            gemm(1, p_sm_normed, mtp_mix_in.db, p_sm_db, 1, mtp_mix_in.lowrank + hc_count, wide)?;
            gemm(1, p_sm_low, mtp_mix_in.up, p_sm_up, 1, wide, mtp_mix_in.lowrank)?;
            gemm(1, p_sm_normed, mtp_moe_in.db, p_sm_db, 1, mtp_moe_in.lowrank + hc_count, wide)?;
            gemm(1, p_sm_low, mtp_moe_in.up, p_sm_up, 1, wide, mtp_moe_in.lowrank)?;
            gemm(1, p_layer_in, mtp_attn_p.0, p_attn_proj, 1, mtp_attn_proj_cols, hidden)?;
            gemm(0, p_attn_out, mtp_attn_p.1, p_layer_out, 1, hidden, mtp.attn.heads * mtp.attn.dim)?;
            gemm(0, p_layer_in, mtp_moe_p.0, p_moe_router, 1, mtp.moe.num_experts + 1, hidden)?;
            gemm(1, p_sm_normed, mtp_last_sm.db, p_sm_db, 1, mtp_last_sm.lowrank, wide)?;
            gemm(1, p_sm_low, mtp_last_sm.up, p_sm_up, 1, wide, mtp_last_sm.lowrank)?;
            gemm(0, p_mtp_last, lm_head_p, p_logits, 1, vocab, hidden)?;
            // Warm up each distinct V-token GEMM shape once!
            let (mut w_rec, mut w_attn, mut w_moe) = (false, false, false);
            for l in &layer_ptrs {
                if let Some(n) = &l.ngram {
                    gemm(0, p_verify_ngram_rows, n.key_w, p_ng_k, v_tokens, wide, n.ngram_in)?;
                    gemm(0, p_verify_ngram_rows, n.val_w, p_ng_v, v_tokens, hidden, n.ngram_in)?;
                }
                if !w_rec || !w_attn {
                    gemm(1, p_sm_normed, l.mix_in.db, p_sm_db, v_tokens, l.mix_in.lowrank + hc_count, wide)?;
                    gemm(1, p_sm_low, l.mix_in.up, p_sm_up, v_tokens, wide, l.mix_in.lowrank)?;
                    gemm(1, p_sm_normed, l.moe_in.db, p_sm_db, v_tokens, l.moe_in.lowrank + hc_count, wide)?;
                    gemm(1, p_sm_low, l.moe_in.up, p_sm_up, v_tokens, wide, l.moe_in.lowrank)?;
                }
                match &l.mixer {
                    MixPtrs::Rec(r) if !w_rec => {
                        w_rec = true;
                        let proj_cols = 2 * r.key_heads * r.kd + 2 * r.heads * r.vd + 2 * r.heads;
                        gemm(1, p_layer_in, r.in_proj_all, p_gdn_proj, v_tokens, proj_cols, hidden)?;
                        gemm(0, p_gdn_gated, r.out_w, p_layer_out, v_tokens, hidden, r.heads * r.vd)?;
                    }
                    MixPtrs::Attn(a) if !w_attn => {
                        w_attn = true;
                        let proj_cols = a.heads * 2 * a.dim + 2 * a.kv_heads * a.dim + (a.search_heads + 1) * a.search_dim;
                        gemm(1, p_layer_in, a.qkv_search_proj, p_attn_proj, v_tokens, proj_cols, hidden)?;
                        gemm(0, p_attn_out, a.out_w, p_layer_out, v_tokens, hidden, a.heads * a.dim)?;
                    }
                    _ => {}
                }
                if !w_moe {
                    w_moe = true;
                    gemm(0, p_layer_in, l.moe.router_sg, p_moe_router, v_tokens, l.moe.num_experts + 1, hidden)?;
                    gemm(1, p_layer_in, l.moe.shared_gu, p_moe_shared_gu, v_tokens, 2 * l.moe.inner, hidden)?;
                    gemm(1, p_moe_shared_inter, l.moe.shared_down, p_moe_shared_out, v_tokens, hidden, l.moe.inner)?;
                }
            }
            gemm(1, p_sm_normed, last_mix_p.1, p_sm_db, v_tokens, spec.last_mix.lowrank, wide)?;
            gemm(1, p_sm_low, last_mix_p.2, p_sm_up, v_tokens, wide, spec.last_mix.lowrank)?;
            gemm(0, p_commit_last_hidden, lm_head_p, p_logits, v_tokens, vocab, hidden)?;
            check_cuda(unsafe { super::qwen4_cuda_stream_sync(raw_stream) }, "warmup_sync(mtp)")?;

            // 2. Capture `draft_exec` (all K sequential draft steps in ONE graph!).
            check_cuda(unsafe { super::qwen4_graph_begin_capture(raw_stream) }, "begin_capture(draft)")?;
            let draft_body: Result<()> = (|| {
                let pending_h_ptr = act_base + pending_h_offset;
                for step in 0..k_draft {
                    let h_in_ptr = if step == 0 { pending_h_ptr } else { p_h_a };
                    let step_p_addr = p_step_params + (step * std::mem::size_of::<DecodeStepParams>()) as u64;
                    let rc_prep = unsafe {
                        if is_bf16 != 0 {
                            super::qwen4_mtp_draft_prep_1tok_bf16(
                                p_draft_params as *const c_void, p_draft_toks as *const u32,
                                embed_p as *const c_void, h_in_ptr as *const c_void,
                                mtp_emb_scale_p as *const c_void, mtp_hid_scale_p as *const c_void,
                                p_inv_axis as *const c_int, p_inv_freq as *const f32,
                                step_p_addr as *mut c_void,
                                p_e_norm as *mut c_void, p_h_norm as *mut c_void,
                                p_cos as *mut c_void, p_sin as *mut c_void,
                                step as c_int, hidden as c_int, hc_count as c_int, rotary as c_int,
                                mtp.eps as f32, raw_stream,
                            )
                        } else {
                            super::qwen4_mtp_draft_prep_1tok_f32(
                                p_draft_params as *const c_void, p_draft_toks as *const u32,
                                embed_p as *const c_void, h_in_ptr as *const c_void,
                                mtp_emb_scale_p as *const c_void, mtp_hid_scale_p as *const c_void,
                                p_inv_axis as *const c_int, p_inv_freq as *const f32,
                                step_p_addr as *mut c_void,
                                p_e_norm as *mut c_void, p_h_norm as *mut c_void,
                                p_cos as *mut c_void, p_sin as *mut c_void,
                                step as c_int, hidden as c_int, hc_count as c_int, rotary as c_int,
                                mtp.eps as f32, raw_stream,
                            )
                        }
                    };
                    check_cuda(rc_prep, "mtp_draft_prep")?;
                    emit_mtp_1tok_layer(step_p_addr, step == 0, Some(step))?;
                }
                Ok(())
            })();
            if let Err(e) = draft_body {
                unsafe { super::qwen4_graph_abort_capture(raw_stream) };
                return Err(e);
            }
            check_cuda(unsafe { super::qwen4_graph_end_capture_and_instantiate(raw_stream, &mut draft_exec) }, "end_capture(draft)")?;

            // 3. Capture `catchup_exec` (1-token MTP KV catch-up, NO lm_head!).
            check_cuda(unsafe { super::qwen4_graph_begin_capture(raw_stream) }, "begin_capture(catchup)")?;
            let catchup_body: Result<()> = (|| {
                let step_p_addr = p_step_params + (k_draft * std::mem::size_of::<DecodeStepParams>()) as u64;
                let rc_prep = unsafe {
                    if is_bf16 != 0 {
                        super::qwen4_mtp_catchup_prep_1tok_bf16(
                            p_catchup_params as *const c_void,
                            embed_p as *const c_void, p_commit_pending_h as *const c_void,
                            mtp_emb_scale_p as *const c_void, mtp_hid_scale_p as *const c_void,
                            p_inv_axis as *const c_int, p_inv_freq as *const f32,
                            step_p_addr as *mut c_void,
                            p_e_norm as *mut c_void, p_h_norm as *mut c_void,
                            p_cos as *mut c_void, p_sin as *mut c_void,
                            hidden as c_int, hc_count as c_int, rotary as c_int,
                            mtp.eps as f32, raw_stream,
                        )
                    } else {
                        super::qwen4_mtp_catchup_prep_1tok_f32(
                            p_catchup_params as *const c_void,
                            embed_p as *const c_void, p_commit_pending_h as *const c_void,
                            mtp_emb_scale_p as *const c_void, mtp_hid_scale_p as *const c_void,
                            p_inv_axis as *const c_int, p_inv_freq as *const f32,
                            step_p_addr as *mut c_void,
                            p_e_norm as *mut c_void, p_h_norm as *mut c_void,
                            p_cos as *mut c_void, p_sin as *mut c_void,
                            hidden as c_int, hc_count as c_int, rotary as c_int,
                            mtp.eps as f32, raw_stream,
                        )
                    }
                };
                check_cuda(rc_prep, "mtp_catchup_prep")?;
                emit_mtp_1tok_layer(step_p_addr, false, None)
            })();
            if let Err(e) = catchup_body {
                unsafe { super::qwen4_graph_abort_capture(raw_stream) };
                return Err(e);
            }
            check_cuda(unsafe { super::qwen4_graph_end_capture_and_instantiate(raw_stream, &mut catchup_exec) }, "end_capture(catchup)")?;

            // 4. Capture `verify_exec` (full 40-layer T = V pass + last_mix + lm_head + argmax_v!).
            check_cuda(unsafe { super::qwen4_graph_begin_capture(raw_stream) }, "begin_capture(verify)")?;
            let verify_body: Result<()> = (|| {
                let rc_emb = unsafe {
                    if is_bf16 != 0 {
                        super::qwen4_verify_embed_rope_v_bf16(
                            p_verify_params as *const c_void, embed_p as *const c_void,
                            p_inv_axis as *const c_int, p_inv_freq as *const f32,
                            p_h_a as *mut c_void, p_cos as *mut c_void, p_sin as *mut c_void,
                            hidden as c_int, hc_count as c_int, rotary as c_int, v_tokens as c_int, raw_stream,
                        )
                    } else {
                        super::qwen4_verify_embed_rope_v_f32(
                            p_verify_params as *const c_void, embed_p as *const c_void,
                            p_inv_axis as *const c_int, p_inv_freq as *const f32,
                            p_h_a as *mut c_void, p_cos as *mut c_void, p_sin as *mut c_void,
                            hidden as c_int, hc_count as c_int, rotary as c_int, v_tokens as c_int, raw_stream,
                        )
                    }
                };
                check_cuda(rc_emb, "verify_embed_rope_v")?;

                let (mut cur_h, mut alt_h) = (p_h_a, p_h_b);
                let gdn_layer_steps_bytes = (v_tokens * cs.layout.rec_heads * step_stride_f32 * 4) as u64;
                let gdn_layer_qkv_bytes = (v_tokens * cs.layout.rec_qkv_dim * dtype_bytes) as u64;
                let attn_layer_sk_bytes = (v_tokens * cs.layout.attn_tail_stride * dtype_bytes) as u64;

                for l in &layer_ptrs {
                    // Optional Layer-1 Ngram (T = V, saving conv_in to p_commit_ngram_cin!)
                    if let Some(n) = &l.ngram {
                        gemm(0, p_verify_ngram_rows, n.key_w, p_ng_k, v_tokens, wide, n.ngram_in)?;
                        gemm(0, p_verify_ngram_rows, n.val_w, p_ng_v, v_tokens, hidden, n.ngram_in)?;
                        let ng_past_ptr = if ngram_keep > 0 {
                            let ng_off = cs.layout.ngram_conv_offset.expect("ngram_conv_offset");
                            (act_base + ng_off as u64) as *mut c_void
                        } else {
                            std::ptr::null_mut()
                        };
                        let ng_past_out_ptr = if ngram_keep > 0 { p_ng_past_tmp as *mut c_void } else { std::ptr::null_mut() };
                        let rc_ng = unsafe {
                            if is_bf16 != 0 {
                                super::qwen4_ngram_bf16(
                                    cur_h as *const c_void, p_ng_k as *const c_void, p_ng_v as *const c_void,
                                    n.key_scale as *const c_void, n.query_scale as *const c_void, n.conv_scale as *const c_void,
                                    ng_past_ptr as *const c_void, n.conv_w as *const c_void,
                                    p_ng_gated as *mut c_void, p_commit_ngram_cin as *mut c_void,
                                    p_ng_out as *mut c_void, ng_past_out_ptr,
                                    v_tokens as c_int, hidden as c_int, n.streams as c_int,
                                    n.kernel_size as c_int, n.dilation as c_int, n.eps, raw_stream,
                                )
                            } else {
                                super::qwen4_ngram_f32(
                                    cur_h as *const c_void, p_ng_k as *const c_void, p_ng_v as *const c_void,
                                    n.key_scale as *const c_void, n.query_scale as *const c_void, n.conv_scale as *const c_void,
                                    ng_past_ptr as *const c_void, n.conv_w as *const c_void,
                                    p_ng_gated as *mut c_void, p_commit_ngram_cin as *mut c_void,
                                    p_ng_out as *mut c_void, ng_past_out_ptr,
                                    v_tokens as c_int, hidden as c_int, n.streams as c_int,
                                    n.kernel_size as c_int, n.dilation as c_int, n.eps, raw_stream,
                                )
                            }
                        };
                        check_cuda(rc_ng, "verify_ngram")?;
                        if ngram_keep > 0 {
                            check_cuda(
                                unsafe {
                                    super::qwen4_cuda_memcpy_d2d_async(
                                        ng_past_ptr, p_ng_past_tmp as *const c_void, cs.layout.ngram_conv_bytes, raw_stream,
                                    )
                                },
                                "verify_ngram_past_copy",
                            )?;
                        }
                        let rc_add = unsafe {
                            if is_bf16 != 0 {
                                super::qwen4_graph_add_inplace_bf16(
                                    cur_h as *mut c_void, p_ng_out as *const c_void, (v_tokens * wide) as c_int, raw_stream,
                                )
                            } else {
                                super::qwen4_graph_add_inplace_f32(
                                    cur_h as *mut c_void, p_ng_out as *const c_void, (v_tokens * wide) as c_int, raw_stream,
                                )
                            }
                        };
                        check_cuda(rc_add, "verify_ngram_add")?;
                    }

                    // Mixer input StreamMix
                    run_sm(&l.mix_in, cur_h, p_layer_in, p_sm_back as *mut c_void, v_tokens)?;

                    match &l.mixer {
                        MixPtrs::Rec(r) => {
                            let proj_cols = 2 * r.key_heads * r.kd + 2 * r.heads * r.vd + 2 * r.heads;
                            gemm(1, p_layer_in, r.in_proj_all, p_gdn_proj, v_tokens, proj_cols, hidden)?;
                            let mem_ptr = (act_base + cs.layout.rec_mem_offsets[r.rec_idx] as u64) as *mut f32;
                            let conv_ptr = (act_base + cs.layout.rec_conv_offsets[r.rec_idx] as u64) as *mut c_void;
                            let commit_qkv_ptr = (p_commit_gdn_qkv + r.rec_idx as u64 * gdn_layer_qkv_bytes) as *mut c_void;
                            let commit_steps_ptr = (p_commit_gdn_steps + r.rec_idx as u64 * gdn_layer_steps_bytes) as *mut f32;
                            let kernel_size = cs.layout.rec_conv_keep + 1;
                            let rc_gdn = unsafe {
                                if is_bf16 != 0 {
                                    super::qwen4_verify_gdn_v_bf16(
                                        p_gdn_proj as *const c_void, conv_ptr, r.conv_w as *const c_void,
                                        r.decay as *const c_void, r.dt_bias as *const c_void, r.norm as *const c_void,
                                        mem_ptr, p_gdn_mixed as *mut f32, p_gdn_y as *mut f32,
                                        p_gdn_gated as *mut c_void, commit_qkv_ptr, commit_steps_ptr,
                                        r.key_heads as c_int, r.heads as c_int, r.kd as c_int, r.vd as c_int,
                                        kernel_size as c_int, v_tokens as c_int, r.eps, raw_stream,
                                    )
                                } else {
                                    super::qwen4_verify_gdn_v_f32(
                                        p_gdn_proj as *const c_void, conv_ptr, r.conv_w as *const c_void,
                                        r.decay as *const c_void, r.dt_bias as *const c_void, r.norm as *const c_void,
                                        mem_ptr, p_gdn_mixed as *mut f32, p_gdn_y as *mut f32,
                                        p_gdn_gated as *mut c_void, commit_qkv_ptr, commit_steps_ptr,
                                        r.key_heads as c_int, r.heads as c_int, r.kd as c_int, r.vd as c_int,
                                        kernel_size as c_int, v_tokens as c_int, r.eps, raw_stream,
                                    )
                                }
                            };
                            check_cuda(rc_gdn, "verify_gdn_v")?;
                            gemm(0, p_gdn_gated, r.out_w, p_layer_out, v_tokens, hidden, r.heads * r.vd)?;
                        }
                        MixPtrs::Attn(a) => {
                            let proj_cols = a.heads * 2 * a.dim + 2 * a.kv_heads * a.dim + (a.search_heads + 1) * a.search_dim;
                            gemm(1, p_layer_in, a.qkv_search_proj, p_attn_proj, v_tokens, proj_cols, hidden)?;
                            let k_ptr = (k_base + (a.attn_idx * cs.layout.kv_layer_bytes) as u64) as *mut c_void;
                            let v_ptr = (v_base + (a.attn_idx * cs.layout.kv_layer_bytes) as u64) as *mut c_void;
                            let idx_ptr = (idx_base + (a.attn_idx * cs.layout.index_layer_elems * 4) as u64) as *mut f32;
                            let tail_ptr = (act_base + cs.layout.attn_tail_offsets[a.attn_idx] as u64) as *mut c_void;
                            let commit_sk_ptr = (p_commit_attn_sk_cs + a.attn_idx as u64 * attn_layer_sk_bytes) as *mut c_void;
                            let rc_a = unsafe {
                                if is_bf16 != 0 {
                                    super::qwen4_verify_attn_v_bf16(
                                        p_verify_params as *const c_void,
                                        p_attn_proj as *const c_void, p_cos as *const c_void, p_sin as *const c_void,
                                        a.q_scale as *const c_void, a.k_scale as *const c_void,
                                        a.sq_scale as *const c_void, a.sk_scale as *const c_void,
                                        p_attn_q as *mut c_void, p_attn_sq as *mut f32, p_attn_scores as *mut f32,
                                        p_attn_sel as *mut c_int, p_attn_lse as *mut f32, p_attn_part as *mut f32,
                                        k_ptr, v_ptr, idx_ptr, tail_ptr, commit_sk_ptr, p_attn_out as *mut c_void,
                                        a.heads as c_int, a.kv_heads as c_int, a.dim as c_int,
                                        a.search_heads as c_int, a.search_dim as c_int, rotary as c_int,
                                        a.limit as c_int, a.group as c_int, max_attn_groups as c_int,
                                        v_tokens as c_int, a.eps, raw_stream,
                                    )
                                } else {
                                    super::qwen4_verify_attn_v_f32(
                                        p_verify_params as *const c_void,
                                        p_attn_proj as *const c_void, p_cos as *const c_void, p_sin as *const c_void,
                                        a.q_scale as *const c_void, a.k_scale as *const c_void,
                                        a.sq_scale as *const c_void, a.sk_scale as *const c_void,
                                        p_attn_q as *mut c_void, p_attn_sq as *mut f32, p_attn_scores as *mut f32,
                                        p_attn_sel as *mut c_int, p_attn_lse as *mut f32, p_attn_part as *mut f32,
                                        k_ptr, v_ptr, idx_ptr, tail_ptr, commit_sk_ptr, p_attn_out as *mut c_void,
                                        a.heads as c_int, a.kv_heads as c_int, a.dim as c_int,
                                        a.search_heads as c_int, a.search_dim as c_int, rotary as c_int,
                                        a.limit as c_int, a.group as c_int, max_attn_groups as c_int,
                                        v_tokens as c_int, a.eps, raw_stream,
                                    )
                                }
                            };
                            check_cuda(rc_a, "verify_attn_v")?;
                            gemm(0, p_attn_out, a.out_w, p_layer_out, v_tokens, hidden, a.heads * a.dim)?;
                        }
                    }

                    run_add_back(cur_h, alt_h, v_tokens)?;
                    std::mem::swap(&mut cur_h, &mut alt_h);

                    // MoE at T = V (deduplicated single-HBM-read routed experts + cuBLAS shared expert)
                    run_sm(&l.moe_in, cur_h, p_layer_in, p_sm_back as *mut c_void, v_tokens)?;
                    gemm(0, p_layer_in, l.moe.router_sg, p_moe_router, v_tokens, l.moe.num_experts + 1, hidden)?;
                    gemm(1, p_layer_in, l.moe.shared_gu, p_moe_shared_gu, v_tokens, 2 * l.moe.inner, hidden)?;
                    let rc_silu = unsafe {
                        if is_bf16 != 0 {
                            super::qwen4_verify_silu_mul_v_bf16(
                                p_moe_shared_gu as *const c_void, p_moe_shared_inter as *mut c_void,
                                l.moe.inner as c_int, v_tokens as c_int, raw_stream,
                            )
                        } else {
                            super::qwen4_verify_silu_mul_v_f32(
                                p_moe_shared_gu as *const c_void, p_moe_shared_inter as *mut c_void,
                                l.moe.inner as c_int, v_tokens as c_int, raw_stream,
                            )
                        }
                    };
                    check_cuda(rc_silu, "verify_silu_mul_v")?;
                    gemm(1, p_moe_shared_inter, l.moe.shared_down, p_moe_shared_out, v_tokens, hidden, l.moe.inner)?;
                    let rc_moe = unsafe {
                        if is_bf16 != 0 {
                            super::qwen4_verify_moe_v_bf16(
                                p_layer_in as *const c_void, p_moe_router as *const c_void,
                                l.moe.gate_up as *const c_void, l.moe.down as *const c_void,
                                p_moe_shared_out as *const c_void,
                                p_moe_top_idx as *mut u32, p_moe_top_w as *mut f32, p_moe_shared_w as *mut f32,
                                p_moe_unique_e as *mut u32, p_moe_unique_mask as *mut u32,
                                p_moe_unique_slot as *mut u8, p_moe_num_unique as *mut c_int,
                                p_moe_inter as *mut c_void, p_moe_part as *mut c_void, p_layer_out as *mut c_void,
                                hidden as c_int, l.moe.inner as c_int, l.moe.num_experts as c_int, l.moe.top_k as c_int,
                                v_tokens as c_int, raw_stream,
                            )
                        } else {
                            super::qwen4_verify_moe_v_f32(
                                p_layer_in as *const c_void, p_moe_router as *const c_void,
                                l.moe.gate_up as *const c_void, l.moe.down as *const c_void,
                                p_moe_shared_out as *const c_void,
                                p_moe_top_idx as *mut u32, p_moe_top_w as *mut f32, p_moe_shared_w as *mut f32,
                                p_moe_unique_e as *mut u32, p_moe_unique_mask as *mut u32,
                                p_moe_unique_slot as *mut u8, p_moe_num_unique as *mut c_int,
                                p_moe_inter as *mut c_void, p_moe_part as *mut c_void, p_layer_out as *mut c_void,
                                hidden as c_int, l.moe.inner as c_int, l.moe.num_experts as c_int, l.moe.top_k as c_int,
                                v_tokens as c_int, raw_stream,
                            )
                        }
                    };
                    check_cuda(rc_moe, "verify_moe_v")?;
                    run_add_back(cur_h, alt_h, v_tokens)?;
                    std::mem::swap(&mut cur_h, &mut alt_h);
                }

                // Save all V rows of post-layer-39 4-stream HC residual into d_commit_pending_h[0..V]
                check_cuda(
                    unsafe {
                        super::qwen4_cuda_memcpy_d2d_async(
                            p_commit_pending_h as *mut c_void, cur_h as *const c_void,
                            v_tokens * wide * dtype_bytes, raw_stream,
                        )
                    },
                    "verify_save_pending_h",
                )?;
                // Copy last row (V - 1) directly into active_buf.pending_h (fast path when accepted == K)
                check_cuda(
                    unsafe {
                        super::qwen4_cuda_memcpy_d2d_async(
                            (act_base + pending_h_offset) as *mut c_void,
                            (cur_h + ((v_tokens - 1) * wide * dtype_bytes) as u64) as *const c_void,
                            wide * dtype_bytes,
                            raw_stream,
                        )
                    },
                    "verify_write_active_pending_h",
                )?;

                // Final last_mix -> d_commit_last_hidden[0..V]
                let last_sm = SmPtrs {
                    scale: last_mix_p.0,
                    db: last_mix_p.1,
                    up: last_mix_p.2,
                    lowrank: spec.last_mix.lowrank,
                    streams: spec.last_mix.streams,
                    eps: spec.last_mix.eps as f32,
                };
                run_sm(&last_sm, cur_h, p_commit_last_hidden, std::ptr::null_mut(), v_tokens)?;
                // Copy last row (V - 1) into active_buf.last_hidden
                check_cuda(
                    unsafe {
                        super::qwen4_cuda_memcpy_d2d_async(
                            (act_base + last_hidden_offset) as *mut c_void,
                            (p_commit_last_hidden + ((v_tokens - 1) * hidden * dtype_bytes) as u64) as *const c_void,
                            hidden * dtype_bytes,
                            raw_stream,
                        )
                    },
                    "verify_write_active_last_hidden",
                )?;

                // lm_head (M = V) + verify_argmax_v
                gemm(0, p_commit_last_hidden, lm_head_p, p_logits, v_tokens, vocab, hidden)?;
                let rc_am = unsafe {
                    if is_bf16 != 0 {
                        super::qwen4_verify_argmax_v_bf16(
                            p_logits as *const c_void, p_target_toks as *mut u32,
                            vocab as c_int, v_tokens as c_int, raw_stream,
                        )
                    } else {
                        super::qwen4_verify_argmax_v_f32(
                            p_logits as *const c_void, p_target_toks as *mut u32,
                            vocab as c_int, v_tokens as c_int, raw_stream,
                        )
                    }
                };
                check_cuda(rc_am, "verify_argmax_v")
            })();
            if let Err(e) = verify_body {
                unsafe { super::qwen4_graph_abort_capture(raw_stream) };
                return Err(e);
            }
            check_cuda(unsafe { super::qwen4_graph_end_capture_and_instantiate(raw_stream, &mut verify_exec) }, "end_capture(verify)")?;

            // Re-bind cuBLAS handle to Candle's active stream for execution.
            check_cublas(unsafe { super::qwen4_cublas_set_stream(cublas, main_raw_stream) }, "cublas_set_stream(main)")
        })();

        let _ = unsafe { super::qwen4_cuda_stream_sync(cap_stream) };
        let _ = unsafe { super::qwen4_cuda_stream_destroy(cap_stream) };

        if let Err(e) = capture_res {
            unsafe {
                if !draft_exec.is_null() { let _ = super::qwen4_graph_destroy(draft_exec); }
                if !catchup_exec.is_null() { let _ = super::qwen4_graph_destroy(catchup_exec); }
                if !verify_exec.is_null() { let _ = super::qwen4_graph_destroy(verify_exec); }
                let _ = super::qwen4_cublas_destroy(cublas);
                let _ = super::qwen4_cuda_free_host(host_draft_ptr);
                let _ = super::qwen4_cuda_free_host(host_verify_ptr);
                let _ = super::qwen4_cuda_free_host(host_catchup_ptr);
            }
            return Err(e);
        }

        Ok(Self {
            dev,
            dtype,
            k_draft,
            v_tokens,
            hidden,
            hc_count,
            ngram_in,
            has_ngram,
            attn_tail_bytes: cs.layout.attn_tail_bytes,
            total_fixed_bytes: cs.layout.total_fixed_bytes,
            active_buf_addr: act_base,
            k_slab_addr: k_base,
            v_slab_addr: v_base,
            idx_slab_addr: idx_base,
            mtp_k_slab_addr: mtp_k_base,
            mtp_v_slab_addr: mtp_v_base,
            mtp_idx_slab_addr: mtp_idx_base,
            num_rec: cs.layout.num_rec,
            num_attn: cs.layout.num_attn,
            rec_heads: cs.layout.rec_heads,
            rec_kd: cs.layout.rec_kd,
            rec_vd: cs.layout.rec_vd,
            rec_conv_keep: cs.layout.rec_conv_keep,
            rec_qkv_dim: cs.layout.rec_qkv_dim,
            ngram_keep,
            ngram_conv_offset,
            last_hidden_offset,
            pending_h_offset,
            mtp_tail_offset,
            attn_group: cs.layout.attn_group,
            attn_tail_stride: cs.layout.attn_tail_stride,
            d_rec_mem_offsets,
            d_rec_conv_offsets,
            d_attn_tail_offsets,
            cublas,
            draft_exec,
            catchup_exec,
            verify_exec,
            host_draft_ptr: host_draft_ptr as *mut u8,
            host_verify_ptr: host_verify_ptr as *mut u8,
            host_verify_bytes,
            host_catchup_ptr: host_catchup_ptr as *mut u8,
            host_catchup_slot_bytes,
            d_draft_params,
            d_draft_toks,
            d_verify_params,
            d_verify_ngram_rows,
            d_target_toks,
            d_catchup_params,
            verify_backup,
            materialize_scratch,
            d_mtp_tail_per_step,
            d_commit_gdn_steps,
            d_commit_gdn_qkv,
            d_commit_ngram_cin,
            d_commit_attn_sk_cs,
            d_commit_last_hidden,
            d_commit_pending_h,
            _scratch: scratch,
            _scratch_f32: scratch_f32,
            _scratch_i32: scratch_i32,
            _scratch_u32: scratch_u32,
            _keep_alive: keep_alive,
        })
    }

    fn launch_commit_range(&self, dst_active_buf: u64, base_kv_len: usize, start_step: usize, end_step: usize) -> Result<()> {
        if start_step >= end_step {
            return Ok(());
        }
        let stream = self.dev.cuda_stream();
        let raw_stream = stream_ptr(&stream);
        let (rec_mem_off, _g0) = self.d_rec_mem_offsets.device_ptr(&stream);
        let (rec_conv_off, _g1) = self.d_rec_conv_offsets.device_ptr(&stream);
        let (attn_tail_off, _g2) = self.d_attn_tail_offsets.device_ptr(&stream);
        let (c_gdn_steps, _g3) = self.d_commit_gdn_steps.device_ptr(&stream);
        let (c_gdn_qkv, _g4) = self.d_commit_gdn_qkv.device_ptr(&stream);
        let (c_ngram_cin, _g5) = self.d_commit_ngram_cin.device_ptr(&stream);
        let (c_attn_sk, _g6) = self.d_commit_attn_sk_cs.device_ptr(&stream);
        let (c_last_h, _g7) = self.d_commit_last_hidden.device_ptr(&stream);
        let (c_pend_h, _g8) = self.d_commit_pending_h.device_ptr(&stream);
        let wide = self.hc_count * self.hidden;

        let rc = unsafe {
            if self.dtype == DType::BF16 {
                super::qwen4_commit_range_bf16(
                    dst_active_buf as *mut u8,
                    rec_mem_off as *const u64, rec_conv_off as *const u64, attn_tail_off as *const u64,
                    self.ngram_conv_offset, self.last_hidden_offset, self.pending_h_offset,
                    c_gdn_steps as *const f32, c_gdn_qkv as *const c_void, c_ngram_cin as *const c_void,
                    c_attn_sk as *const c_void, c_last_h as *const c_void, c_pend_h as *const c_void,
                    self.num_rec as c_int, self.num_attn as c_int, self.has_ngram as c_int,
                    self.rec_heads as c_int, self.rec_kd as c_int, self.rec_vd as c_int,
                    self.rec_conv_keep as c_int, self.rec_qkv_dim as c_int,
                    self.ngram_keep as c_int, wide as c_int, self.hidden as c_int,
                    self.attn_group as c_int, self.attn_tail_stride as c_int,
                    self.v_tokens as c_int, base_kv_len as c_int, start_step as c_int, end_step as c_int,
                    raw_stream,
                )
            } else {
                super::qwen4_commit_range_f32(
                    dst_active_buf as *mut u8,
                    rec_mem_off as *const u64, rec_conv_off as *const u64, attn_tail_off as *const u64,
                    self.ngram_conv_offset, self.last_hidden_offset, self.pending_h_offset,
                    c_gdn_steps as *const f32, c_gdn_qkv as *const c_void, c_ngram_cin as *const c_void,
                    c_attn_sk as *const c_void, c_last_h as *const c_void, c_pend_h as *const c_void,
                    self.num_rec as c_int, self.num_attn as c_int, self.has_ngram as c_int,
                    self.rec_heads as c_int, self.rec_kd as c_int, self.rec_vd as c_int,
                    self.rec_conv_keep as c_int, self.rec_qkv_dim as c_int,
                    self.ngram_keep as c_int, wide as c_int, self.hidden as c_int,
                    self.attn_group as c_int, self.attn_tail_stride as c_int,
                    self.v_tokens as c_int, base_kv_len as c_int, start_step as c_int, end_step as c_int,
                    raw_stream,
                )
            }
        };
        check_cuda(rc, "qwen4_commit_range")
    }

    /// Executes one complete `K`-draft + `V = K + 1` single-pass verify + zero-weight-read rollback + MTP catch-up cycle.
    #[allow(clippy::too_many_arguments)]
    pub fn spec_step<F>(
        &mut self,
        cs: &mut CudaState,
        cur_tok: u32,
        pos0: u32,
        last2: [u32; 2],
        mut ngram_gather: F,
        force_accept: Option<usize>,
    ) -> Result<SpecBatchResult>
    where
        F: FnMut(&[u32], [u32; 2], &mut Vec<u8>) -> Result<()>,
    {
        let base_kv_len = cs.kv_len;
        ensure!(cs.mtp_kv_len == base_kv_len, "MTP kv_len {} out of sync with target kv_len {}", cs.mtp_kv_len, base_kv_len);
        cs.check_capacity(self.v_tokens)?;
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let raw_stream = stream_ptr(&stream);

        let profile = std::env::var("ENGINE_MTP_PROFILE").as_deref() == Ok("1");
        let t0 = if profile { Some(std::time::Instant::now()) } else { None };
        // 1. Pre-verify backup (`active_buf` at L -> `verify_backup`, ~36 us async D2D).
        {
            let (src, _gs) = cs.active_buf.device_ptr(&stream);
            let (dst, _gd) = self.verify_backup.device_ptr_mut(&stream);
            memcpy_d2d_async(dst as *mut c_void, src as *const c_void, self.total_fixed_bytes, raw_stream)?;
        }

        // 2. Stage MtpDraftParams + draft_toks[0] = cur_tok and launch `draft_exec` (all K steps on GPU!).
        let dp = MtpDraftParams { base_pos: [pos0, pos0, pos0], base_past_len: base_kv_len as i32 };
        unsafe {
            std::ptr::write(self.host_draft_ptr as *mut MtpDraftParams, dp);
            std::ptr::write(self.host_draft_ptr.add(std::mem::size_of::<MtpDraftParams>()) as *mut u32, cur_tok);
        }
        {
            let (dp_dev, _g0) = self.d_draft_params.device_ptr_mut(&stream);
            let (dt_dev, _g1) = self.d_draft_toks.device_ptr_mut(&stream);
            check_cuda(
                unsafe {
                    super::qwen4_cuda_memcpy_h2d_async(
                        dp_dev as *mut c_void, self.host_draft_ptr as *const c_void,
                        std::mem::size_of::<MtpDraftParams>(), raw_stream,
                    )
                },
                "h2d(draft_params)",
            )?;
            check_cuda(
                unsafe {
                    super::qwen4_cuda_memcpy_h2d_async(
                        dt_dev as *mut c_void,
                        self.host_draft_ptr.add(std::mem::size_of::<MtpDraftParams>()) as *const c_void,
                        std::mem::size_of::<u32>(),
                        raw_stream,
                    )
                },
                "h2d(draft_tok0)",
            )?;
        }
        check_cuda(unsafe { super::qwen4_graph_launch(self.draft_exec, raw_stream) }, "launch(draft_exec)")?;

        // 3. Read back K drafted tokens [d_1..d_K] (4 * K bytes).
        let mut draft_tokens = vec![0u32; self.k_draft];
        {
            let (dt_dev, _g) = self.d_draft_toks.device_ptr(&stream);
            check_cuda(
                unsafe {
                    super::qwen4_cuda_memcpy_d2h_sync(
                        draft_tokens.as_mut_ptr() as *mut c_void,
                        (dt_dev + std::mem::size_of::<u32>() as u64) as *const c_void,
                        self.k_draft * std::mem::size_of::<u32>(),
                        raw_stream,
                    )
                },
                "d2h(draft_tokens)",
            )?;
        }

        let t_draft = if profile { Some(std::time::Instant::now()) } else { None };
        // 4. Prepare V = K + 1 verify tokens [cur_tok, d_1, ..., d_K] + gather Ngram rows on CPU.
        let mut vp = MtpVerifyParams {
            tokens: [0u32; MTP_MAX_V],
            base_pos: [pos0, pos0, pos0],
            past_len: base_kv_len as i32,
        };
        vp.tokens[0] = cur_tok;
        for (i, &dt) in draft_tokens.iter().enumerate() {
            vp.tokens[i + 1] = dt;
        }
        let mut ngram_buf = Vec::new();
        if self.has_ngram {
            ngram_gather(&vp.tokens[..self.v_tokens], last2, &mut ngram_buf)?;
            let expected = self.v_tokens * self.ngram_in * self.dtype.size_in_bytes();
            ensure!(
                ngram_buf.len() == expected && HOST_NGRAM_OFFSET + ngram_buf.len() <= self.host_verify_bytes,
                "verify ngram buffer mismatch: got {} expected {expected}",
                ngram_buf.len()
            );
        }
        unsafe {
            std::ptr::write(self.host_verify_ptr as *mut MtpVerifyParams, vp);
            if !ngram_buf.is_empty() {
                std::ptr::copy_nonoverlapping(ngram_buf.as_ptr(), self.host_verify_ptr.add(HOST_NGRAM_OFFSET), ngram_buf.len());
            }
        }
        {
            let (vp_dev, _g0) = self.d_verify_params.device_ptr_mut(&stream);
            let (ng_dev, _g1) = self.d_verify_ngram_rows.device_ptr_mut(&stream);
            check_cuda(
                unsafe {
                    super::qwen4_cuda_memcpy_h2d_async(
                        vp_dev as *mut c_void, self.host_verify_ptr as *const c_void,
                        std::mem::size_of::<MtpVerifyParams>(), raw_stream,
                    )
                },
                "h2d(verify_params)",
            )?;
            if !ngram_buf.is_empty() {
                check_cuda(
                    unsafe {
                        super::qwen4_cuda_memcpy_h2d_async(
                            ng_dev as *mut c_void,
                            self.host_verify_ptr.add(HOST_NGRAM_OFFSET) as *const c_void,
                            ngram_buf.len(),
                            raw_stream,
                        )
                    },
                    "h2d(verify_ngram)",
                )?;
            }
        }

        // 5. Launch single-pass 40-layer `verify_exec` (T = V) and read back V target tokens.
        check_cuda(unsafe { super::qwen4_graph_launch(self.verify_exec, raw_stream) }, "launch(verify_exec)")?;
        let mut target_tokens = vec![0u32; self.v_tokens];
        {
            let (tt_dev, _g) = self.d_target_toks.device_ptr(&stream);
            check_cuda(
                unsafe {
                    super::qwen4_cuda_memcpy_d2h_sync(
                        target_tokens.as_mut_ptr() as *mut c_void,
                        tt_dev as *const c_void,
                        self.v_tokens * std::mem::size_of::<u32>(),
                        raw_stream,
                    )
                },
                "d2h(target_tokens)",
            )?;
        }

        let t_verify = if profile { Some(std::time::Instant::now()) } else { None };
        // 6. Compute exact greedy acceptance count (optionally clamped by `force_accept` in tests).
        let mut accepted = 0usize;
        while accepted < self.k_draft && target_tokens[accepted] == draft_tokens[accepted] {
            accepted += 1;
        }
        if let Some(cap_acc) = force_accept {
            accepted = accepted.min(cap_acc);
        }

        // 7. Commit or zero-weight-read rollback of main `active_buf` to `L + accepted + 1`.
        if accepted < self.k_draft {
            let (src, _gs) = self.verify_backup.device_ptr(&stream);
            let (dst, _gd) = cs.active_buf.device_ptr_mut(&stream);
            memcpy_d2d_async(dst as *mut c_void, src as *const c_void, self.total_fixed_bytes, raw_stream)?;
            self.launch_commit_range(dst, base_kv_len, 0, accepted + 1)?;
        }
        cs.kv_len = base_kv_len + accepted + 1;

        // 8. Exact MTP KV catch-up:
        //    - Cell L (`cur_tok` paired with target `H_{L-1}`) is already exact from draft step 0;
        //      restore `d_mtp_tail_per_step[0]` into `active_buf.mtp_tail`.
        //    - For `i in 0..accepted`, run 1-layer `catchup_exec` for `(d_{i+1}, H_{L+i})` at cell `L+1+i`
        //      and snapshot `active_buf.mtp_tail` into `d_mtp_tail_per_step[i + 1]`.
        {
            let (act, _ga) = cs.active_buf.device_ptr_mut(&stream);
            let (mtps, _gm) = self.d_mtp_tail_per_step.device_ptr(&stream);
            memcpy_d2d_async(
                (act + self.mtp_tail_offset) as *mut c_void,
                mtps as *const c_void,
                self.attn_tail_bytes,
                raw_stream,
            )?;
        }
        for (i, &tok_i) in draft_tokens.iter().take(accepted).enumerate() {
            let pos_i = pos0 + 1 + i as u32;
            let cp = MtpCatchupParams {
                token_id: tok_i,
                pos: [pos_i, pos_i, pos_i],
                past_len: (base_kv_len + 1 + i) as i32,
                h_src_row: i as i32,
            };
            unsafe {
                let slot_ptr = self.host_catchup_ptr.add(i * self.host_catchup_slot_bytes);
                std::ptr::write(slot_ptr as *mut MtpCatchupParams, cp);
                let (cp_dev, _gc) = self.d_catchup_params.device_ptr_mut(&stream);
                check_cuda(
                    super::qwen4_cuda_memcpy_h2d_async(
                        cp_dev as *mut c_void, slot_ptr as *const c_void,
                        std::mem::size_of::<MtpCatchupParams>(), raw_stream,
                    ),
                    "h2d(catchup_params)",
                )?;
                check_cuda(super::qwen4_graph_launch(self.catchup_exec, raw_stream), "launch(catchup_exec)")?;
            }
            let (act, _ga) = cs.active_buf.device_ptr(&stream);
            let (mtps, _gm) = self.d_mtp_tail_per_step.device_ptr_mut(&stream);
            let dst_off = ((i + 1) * self.attn_tail_bytes) as u64;
            memcpy_d2d_async(
                (mtps + dst_off) as *mut c_void,
                (act + self.mtp_tail_offset) as *const c_void,
                self.attn_tail_bytes,
                raw_stream,
            )?;
        }
        cs.mtp_kv_len = base_kv_len + accepted + 1;
        if let (Some(t0), Some(td), Some(tv)) = (t0, t_draft, t_verify) {
            let _ = stream.synchronize();
            let t_end = std::time::Instant::now();
            eprintln!(
                "[mtp-prof K={}] acc={}/{} draft={:.2}ms verify={:.2}ms commit+catchup={:.2}ms total={:.2}ms",
                self.k_draft,
                accepted,
                self.k_draft,
                (td - t0).as_secs_f64() * 1000.0,
                (tv - td).as_secs_f64() * 1000.0,
                (t_end - tv).as_secs_f64() * 1000.0,
                (t_end - t0).as_secs_f64() * 1000.0
            );
        }

        target_tokens.truncate(accepted + 1);
        Ok(SpecBatchResult {
            tokens: target_tokens,
            draft_tokens,
            accepted,
            base_kv_len,
            base_pos: pos0,
        })
    }

    /// Rewinds `cs.active_buf` (including `mtp_tail`, `last_hidden`, `pending_h`) to exact `base_kv_len + prefix_steps`
    /// (`0 <= prefix_steps <= v_tokens`) using `verify_backup` + zero-weight-read commit + saved `mtp_tail`.
    pub fn rewind_active_to_prefix(&mut self, cs: &mut CudaState, base_kv_len: usize, prefix_steps: usize) -> Result<()> {
        ensure!(prefix_steps <= self.v_tokens, "prefix_steps {prefix_steps} > v_tokens {}", self.v_tokens);
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let raw_stream = stream_ptr(&stream);
        {
            let (src, _gs) = self.verify_backup.device_ptr(&stream);
            let (dst, _gd) = cs.active_buf.device_ptr_mut(&stream);
            memcpy_d2d_async(dst as *mut c_void, src as *const c_void, self.total_fixed_bytes, raw_stream)?;
            if prefix_steps > 0 {
                self.launch_commit_range(dst, base_kv_len, 0, prefix_steps)?;
                let (mtps, _gm) = self.d_mtp_tail_per_step.device_ptr(&stream);
                let src_off = ((prefix_steps - 1) * self.attn_tail_bytes) as u64;
                memcpy_d2d_async(
                    (dst + self.mtp_tail_offset) as *mut c_void,
                    (mtps + src_off) as *const c_void,
                    self.attn_tail_bytes,
                    raw_stream,
                )?;
            }
        }
        cs.kv_len = base_kv_len + prefix_steps;
        cs.mtp_kv_len = base_kv_len + prefix_steps;
        Ok(())
    }

    /// Incrementally materializes deferred snapshots `(pool_slot, prefix_steps)` (sorted by ascending `prefix_steps >= 1`)
    /// into `pool` using `materialize_scratch`, leaving `cs.active_buf` untouched.
    pub fn materialize_deferred_snapshots(
        &mut self,
        pool: &mut CudaSnapshotPool,
        base_kv_len: usize,
        pending: &[(usize, usize)],
    ) -> Result<()> {
        if pending.is_empty() {
            return Ok(());
        }
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let raw_stream = stream_ptr(&stream);
        let mat_addr = {
            let (src, _gs) = self.verify_backup.device_ptr(&stream);
            let (dst, _gd) = self.materialize_scratch.device_ptr_mut(&stream);
            memcpy_d2d_async(dst as *mut c_void, src as *const c_void, self.total_fixed_bytes, raw_stream)?;
            dst
        };
        let mut cur_step = 0usize;
        for &(slot, target_step) in pending {
            ensure!(target_step >= 1 && target_step <= self.v_tokens, "invalid deferred snapshot step {target_step}");
            ensure!(target_step >= cur_step, "deferred snapshots must be sorted by ascending prefix_steps");
            if target_step > cur_step {
                self.launch_commit_range(mat_addr, base_kv_len, cur_step, target_step)?;
                cur_step = target_step;
            }
            {
                let (mtps, _gm) = self.d_mtp_tail_per_step.device_ptr(&stream);
                let src_off = ((target_step - 1) * self.attn_tail_bytes) as u64;
                memcpy_d2d_async(
                    (mat_addr + self.mtp_tail_offset) as *mut c_void,
                    (mtps + src_off) as *const c_void,
                    self.attn_tail_bytes,
                    raw_stream,
                )?;
            }
            pool.save_addr_to_slot(mat_addr, slot)?;
        }
        Ok(())
    }

    /// Read-only extraction of `(state_values, last_hidden)` at exact `base_kv_len + prefix_steps` without mutating `cs`.
    pub fn values_at_prefix(
        &self,
        cs: &CudaState,
        base_kv_len: usize,
        prefix_steps: usize,
    ) -> Result<(Vec<Tensor>, Tensor)> {
        ensure!(prefix_steps <= self.v_tokens, "values_at_prefix {prefix_steps} > v_tokens {}", self.v_tokens);
        set_device(&self.dev)?;
        let stream = self.dev.cuda_stream();
        let raw_stream = stream_ptr(&stream);
        let mut tmp_buf = self.dev.alloc_zeros::<u8>(self.total_fixed_bytes)?;
        {
            let (src, _gs) = self.verify_backup.device_ptr(&stream);
            let (dst, _gd) = tmp_buf.device_ptr_mut(&stream);
            memcpy_d2d_async(dst as *mut c_void, src as *const c_void, self.total_fixed_bytes, raw_stream)?;
            if prefix_steps > 0 {
                self.launch_commit_range(dst, base_kv_len, 0, prefix_steps)?;
            }
        }
        let vals = cs.values_from_buf(&tmp_buf, base_kv_len + prefix_steps)?;
        let last_h = cs.last_hidden_from_buf(&tmp_buf)?;
        Ok((vals, last_h))
    }
}
