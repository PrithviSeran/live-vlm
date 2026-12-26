//! Safe RAII Rust bindings over Apple's `mlx-c` (0.8.x) C API.
//!
//! Keeps the FFI surface minimal, zero-overhead, and strictly matching the installed `mlx/c/*.h` headers.
//! Every MLX C call checks its integer status code and surfaces MLX error messages via `anyhow::Result`.

#![allow(dead_code)]

use anyhow::{Result, bail, ensure};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::ptr;
use std::sync::Once;

// ---------------------------------------------------------------- raw C ABI

#[repr(C)]
#[derive(Copy, Clone)]
pub struct MlxArray {
    pub ctx: *mut c_void,
}

impl MlxArray {
    pub const EMPTY: Self = Self { ctx: ptr::null_mut() };
}

#[repr(C)]
#[derive(Copy, Clone)]
struct MlxStream {
    ctx: *mut c_void,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct MlxVectorArray {
    ctx: *mut c_void,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct MlxMapStringToArray {
    ctx: *mut c_void,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct MlxMapStringToArrayIterator {
    ctx: *mut c_void,
    map_ctx: *mut c_void,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct MlxMapStringToString {
    ctx: *mut c_void,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct MlxString {
    ctx: *mut c_void,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct MlxOptionalInt {
    value: c_int,
    has_value: bool,
}

impl MlxOptionalInt {
    fn some(v: i32) -> Self {
        Self { value: v, has_value: true }
    }
    fn none() -> Self {
        Self { value: 0, has_value: false }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
struct MlxOptionalDtype {
    value: DType,
    has_value: bool,
}

impl MlxOptionalDtype {
    fn none() -> Self {
        Self { value: DType::Float32, has_value: false }
    }
    fn some(d: DType) -> Self {
        Self { value: d, has_value: true }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum DType {
    Bool = 0,
    Uint8 = 1,
    Uint16 = 2,
    Uint32 = 3,
    Uint64 = 4,
    Int8 = 5,
    Int16 = 6,
    Int32 = 7,
    Int64 = 8,
    Float16 = 9,
    Float32 = 10,
    Float64 = 11,
    Bfloat16 = 12,
    Complex64 = 13,
}

impl DType {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "f32" | "float32" => Ok(Self::Float32),
            "f16" | "float16" => Ok(Self::Float16),
            "bf16" | "bfloat16" => Ok(Self::Bfloat16),
            other => bail!("unsupported MLX dtype {other}: expected f32, f16, or bf16"),
        }
    }
}

type ErrorHandlerFn = extern "C" fn(msg: *const c_char, data: *mut c_void);

unsafe extern "C" {
    // Error handling
    fn mlx_set_error_handler(handler: ErrorHandlerFn, data: *mut c_void, dtor: Option<extern "C" fn(*mut c_void)>);

    // Streams
    fn mlx_default_gpu_stream_new() -> MlxStream;
    fn mlx_default_cpu_stream_new() -> MlxStream;
    fn mlx_stream_free(s: MlxStream) -> c_int;
    fn mlx_synchronize(s: MlxStream) -> c_int;

    // Memory
    fn mlx_clear_cache() -> c_int;
    fn mlx_get_active_memory(res: *mut usize) -> c_int;
    fn mlx_get_cache_memory(res: *mut usize) -> c_int;
    fn mlx_get_peak_memory(res: *mut usize) -> c_int;
    fn mlx_reset_peak_memory() -> c_int;
    fn mlx_set_cache_limit(res: *mut usize, limit: usize) -> c_int;
    fn mlx_set_memory_limit(res: *mut usize, limit: usize) -> c_int;
    fn mlx_set_wired_limit(res: *mut usize, limit: usize) -> c_int;

    // Arrays
    fn mlx_array_new() -> MlxArray;
    fn mlx_array_free(arr: MlxArray) -> c_int;
    fn mlx_array_set(arr: *mut MlxArray, src: MlxArray) -> c_int;
    fn mlx_array_new_bool(val: bool) -> MlxArray;
    fn mlx_array_new_int(val: c_int) -> MlxArray;
    fn mlx_array_new_float32(val: f32) -> MlxArray;
    fn mlx_array_new_data(data: *const c_void, shape: *const c_int, dim: c_int, dtype: DType) -> MlxArray;
    fn mlx_array_size(arr: MlxArray) -> usize;
    fn mlx_array_nbytes(arr: MlxArray) -> usize;
    fn mlx_array_ndim(arr: MlxArray) -> usize;
    fn mlx_array_shape(arr: MlxArray) -> *const c_int;
    fn mlx_array_dim(arr: MlxArray, dim: c_int) -> c_int;
    fn mlx_array_dtype(arr: MlxArray) -> DType;
    fn mlx_array_eval(arr: MlxArray) -> c_int;
    fn mlx_array_item_float32(res: *mut f32, arr: MlxArray) -> c_int;
    fn mlx_array_item_uint32(res: *mut u32, arr: MlxArray) -> c_int;
    fn mlx_array_item_int32(res: *mut i32, arr: MlxArray) -> c_int;
    fn mlx_array_data_float32(arr: MlxArray) -> *const f32;
    fn mlx_array_data_uint32(arr: MlxArray) -> *const u32;
    fn mlx_array_data_int64(arr: MlxArray) -> *const i64;
    fn mlx_array_data_uint16(arr: MlxArray) -> *const u16;

    // Vectors & Eval
    fn mlx_vector_array_new() -> MlxVectorArray;
    fn mlx_vector_array_new_data(data: *const MlxArray, size: usize) -> MlxVectorArray;
    fn mlx_vector_array_free(vec: MlxVectorArray) -> c_int;
    fn mlx_vector_array_size(vec: MlxVectorArray) -> usize;
    fn mlx_vector_array_get(res: *mut MlxArray, vec: MlxVectorArray, idx: usize) -> c_int;
    fn mlx_eval(outputs: MlxVectorArray) -> c_int;
    fn mlx_async_eval(outputs: MlxVectorArray) -> c_int;

    // Maps & IO
    fn mlx_map_string_to_array_new() -> MlxMapStringToArray;
    fn mlx_map_string_to_array_free(map: MlxMapStringToArray) -> c_int;
    fn mlx_map_string_to_array_iterator_new(map: MlxMapStringToArray) -> MlxMapStringToArrayIterator;
    fn mlx_map_string_to_array_iterator_free(it: MlxMapStringToArrayIterator) -> c_int;
    fn mlx_map_string_to_array_iterator_next(key: *mut *const c_char, value: *mut MlxArray, it: MlxMapStringToArrayIterator) -> c_int;
    fn mlx_map_string_to_string_new() -> MlxMapStringToString;
    fn mlx_map_string_to_string_free(map: MlxMapStringToString) -> c_int;
    fn mlx_load_safetensors(
        res_0: *mut MlxMapStringToArray,
        res_1: *mut MlxMapStringToString,
        file: *const c_char,
        s: MlxStream,
    ) -> c_int;

    // Creation & shape ops
    fn mlx_zeros(res: *mut MlxArray, shape: *const c_int, shape_num: usize, dtype: DType, s: MlxStream) -> c_int;
    fn mlx_ones(res: *mut MlxArray, shape: *const c_int, shape_num: usize, dtype: DType, s: MlxStream) -> c_int;
    fn mlx_full(res: *mut MlxArray, shape: *const c_int, shape_num: usize, vals: MlxArray, dtype: DType, s: MlxStream) -> c_int;
    fn mlx_arange(res: *mut MlxArray, start: f64, stop: f64, step: f64, dtype: DType, s: MlxStream) -> c_int;
    fn mlx_eye(res: *mut MlxArray, n: c_int, m: c_int, k: c_int, dtype: DType, s: MlxStream) -> c_int;
    fn mlx_astype(res: *mut MlxArray, a: MlxArray, dtype: DType, s: MlxStream) -> c_int;
    fn mlx_contiguous(res: *mut MlxArray, a: MlxArray, allow_col_major: bool, s: MlxStream) -> c_int;
    fn mlx_copy(res: *mut MlxArray, a: MlxArray, s: MlxStream) -> c_int;
    fn mlx_reshape(res: *mut MlxArray, a: MlxArray, shape: *const c_int, shape_num: usize, s: MlxStream) -> c_int;
    fn mlx_transpose(res: *mut MlxArray, a: MlxArray, s: MlxStream) -> c_int;
    fn mlx_transpose_axes(res: *mut MlxArray, a: MlxArray, axes: *const c_int, axes_num: usize, s: MlxStream) -> c_int;
    fn mlx_swapaxes(res: *mut MlxArray, a: MlxArray, axis1: c_int, axis2: c_int, s: MlxStream) -> c_int;
    fn mlx_expand_dims(res: *mut MlxArray, a: MlxArray, axis: c_int, s: MlxStream) -> c_int;
    fn mlx_squeeze_axis(res: *mut MlxArray, a: MlxArray, axis: c_int, s: MlxStream) -> c_int;
    fn mlx_flatten(res: *mut MlxArray, a: MlxArray, start_axis: c_int, end_axis: c_int, s: MlxStream) -> c_int;
    fn mlx_broadcast_to(res: *mut MlxArray, a: MlxArray, shape: *const c_int, shape_num: usize, s: MlxStream) -> c_int;
    fn mlx_repeat_axis(res: *mut MlxArray, arr: MlxArray, repeats: c_int, axis: c_int, s: MlxStream) -> c_int;
    fn mlx_tile(res: *mut MlxArray, arr: MlxArray, reps: *const c_int, reps_num: usize, s: MlxStream) -> c_int;

    // Elementwise & reductions
    fn mlx_add(res: *mut MlxArray, a: MlxArray, b: MlxArray, s: MlxStream) -> c_int;
    fn mlx_subtract(res: *mut MlxArray, a: MlxArray, b: MlxArray, s: MlxStream) -> c_int;
    fn mlx_multiply(res: *mut MlxArray, a: MlxArray, b: MlxArray, s: MlxStream) -> c_int;
    fn mlx_divide(res: *mut MlxArray, a: MlxArray, b: MlxArray, s: MlxStream) -> c_int;
    fn mlx_negative(res: *mut MlxArray, a: MlxArray, s: MlxStream) -> c_int;
    fn mlx_abs(res: *mut MlxArray, a: MlxArray, s: MlxStream) -> c_int;
    fn mlx_sign(res: *mut MlxArray, a: MlxArray, s: MlxStream) -> c_int;
    fn mlx_sqrt(res: *mut MlxArray, a: MlxArray, s: MlxStream) -> c_int;
    fn mlx_rsqrt(res: *mut MlxArray, a: MlxArray, s: MlxStream) -> c_int;
    fn mlx_square(res: *mut MlxArray, a: MlxArray, s: MlxStream) -> c_int;
    fn mlx_exp(res: *mut MlxArray, a: MlxArray, s: MlxStream) -> c_int;
    fn mlx_log(res: *mut MlxArray, a: MlxArray, s: MlxStream) -> c_int;
    fn mlx_log1p(res: *mut MlxArray, a: MlxArray, s: MlxStream) -> c_int;
    fn mlx_erf(res: *mut MlxArray, a: MlxArray, s: MlxStream) -> c_int;
    fn mlx_tanh(res: *mut MlxArray, a: MlxArray, s: MlxStream) -> c_int;
    fn mlx_sigmoid(res: *mut MlxArray, a: MlxArray, s: MlxStream) -> c_int;
    fn mlx_maximum(res: *mut MlxArray, a: MlxArray, b: MlxArray, s: MlxStream) -> c_int;
    fn mlx_minimum(res: *mut MlxArray, a: MlxArray, b: MlxArray, s: MlxStream) -> c_int;
    fn mlx_where(res: *mut MlxArray, cond: MlxArray, x: MlxArray, y: MlxArray, s: MlxStream) -> c_int;
    fn mlx_greater(res: *mut MlxArray, a: MlxArray, b: MlxArray, s: MlxStream) -> c_int;
    fn mlx_greater_equal(res: *mut MlxArray, a: MlxArray, b: MlxArray, s: MlxStream) -> c_int;
    fn mlx_less(res: *mut MlxArray, a: MlxArray, b: MlxArray, s: MlxStream) -> c_int;
    fn mlx_less_equal(res: *mut MlxArray, a: MlxArray, b: MlxArray, s: MlxStream) -> c_int;
    fn mlx_sum_axis(res: *mut MlxArray, a: MlxArray, axis: c_int, keepdims: bool, s: MlxStream) -> c_int;
    fn mlx_mean_axis(res: *mut MlxArray, a: MlxArray, axis: c_int, keepdims: bool, s: MlxStream) -> c_int;
    fn mlx_max_axis(res: *mut MlxArray, a: MlxArray, axis: c_int, keepdims: bool, s: MlxStream) -> c_int;
    fn mlx_argmax_axis(res: *mut MlxArray, a: MlxArray, axis: c_int, keepdims: bool, s: MlxStream) -> c_int;
    fn mlx_cumsum_axis(
        res: *mut MlxArray,
        a: MlxArray,
        axis: c_int,
        reverse: bool,
        inclusive: bool,
        dtype: MlxOptionalDtype,
        s: MlxStream,
    ) -> c_int;
    fn mlx_softmax_axis(res: *mut MlxArray, a: MlxArray, axis: c_int, precise: bool, s: MlxStream) -> c_int;

    // Matmul, Quantization, MoE gather
    fn mlx_matmul(res: *mut MlxArray, a: MlxArray, b: MlxArray, s: MlxStream) -> c_int;
    fn mlx_quantize(
        res: *mut MlxVectorArray,
        w: MlxArray,
        group_size: MlxOptionalInt,
        bits: MlxOptionalInt,
        mode: *const c_char,
        global_scale: MlxArray,
        s: MlxStream,
    ) -> c_int;
    fn mlx_dequantize(
        res: *mut MlxArray,
        w: MlxArray,
        scales: MlxArray,
        biases: MlxArray,
        group_size: MlxOptionalInt,
        bits: MlxOptionalInt,
        mode: *const c_char,
        global_scale: MlxArray,
        dtype: MlxOptionalDtype,
        s: MlxStream,
    ) -> c_int;
    fn mlx_quantized_matmul(
        res: *mut MlxArray,
        x: MlxArray,
        w: MlxArray,
        scales: MlxArray,
        biases: MlxArray,
        transpose: bool,
        group_size: MlxOptionalInt,
        bits: MlxOptionalInt,
        mode: *const c_char,
        s: MlxStream,
    ) -> c_int;
    fn mlx_gather_mm(
        res: *mut MlxArray,
        a: MlxArray,
        b: MlxArray,
        lhs_indices: MlxArray,
        rhs_indices: MlxArray,
        sorted_indices: bool,
        s: MlxStream,
    ) -> c_int;
    fn mlx_gather_qmm(
        res: *mut MlxArray,
        x: MlxArray,
        w: MlxArray,
        scales: MlxArray,
        biases: MlxArray,
        lhs_indices: MlxArray,
        rhs_indices: MlxArray,
        transpose: bool,
        group_size: MlxOptionalInt,
        bits: MlxOptionalInt,
        mode: *const c_char,
        global_scale: MlxArray,
        sorted_indices: bool,
        s: MlxStream,
    ) -> c_int;

    // Conv, indexing, slicing, sorting
    fn mlx_conv1d(
        res: *mut MlxArray,
        input: MlxArray,
        weight: MlxArray,
        stride: c_int,
        padding: c_int,
        dilation: c_int,
        groups: c_int,
        s: MlxStream,
    ) -> c_int;
    fn mlx_concatenate_axis(res: *mut MlxArray, arrays: MlxVectorArray, axis: c_int, s: MlxStream) -> c_int;
    fn mlx_stack_axis(res: *mut MlxArray, arrays: MlxVectorArray, axis: c_int, s: MlxStream) -> c_int;
    fn mlx_split_sections(
        res: *mut MlxVectorArray,
        a: MlxArray,
        indices: *const c_int,
        indices_num: usize,
        axis: c_int,
        s: MlxStream,
    ) -> c_int;
    fn mlx_slice(
        res: *mut MlxArray,
        a: MlxArray,
        start: *const c_int,
        start_num: usize,
        stop: *const c_int,
        stop_num: usize,
        strides: *const c_int,
        strides_num: usize,
        s: MlxStream,
    ) -> c_int;
    fn mlx_slice_update(
        res: *mut MlxArray,
        src: MlxArray,
        update: MlxArray,
        start: *const c_int,
        start_num: usize,
        stop: *const c_int,
        stop_num: usize,
        strides: *const c_int,
        strides_num: usize,
        s: MlxStream,
    ) -> c_int;
    fn mlx_pad(
        res: *mut MlxArray,
        a: MlxArray,
        axes: *const c_int,
        axes_num: usize,
        low_pad_size: *const c_int,
        low_pad_size_num: usize,
        high_pad_size: *const c_int,
        high_pad_size_num: usize,
        pad_value: MlxArray,
        mode: *const c_char,
        s: MlxStream,
    ) -> c_int;
    fn mlx_take_axis(res: *mut MlxArray, a: MlxArray, indices: MlxArray, axis: c_int, s: MlxStream) -> c_int;
    fn mlx_take_along_axis(res: *mut MlxArray, a: MlxArray, indices: MlxArray, axis: c_int, s: MlxStream) -> c_int;
    fn mlx_argpartition_axis(res: *mut MlxArray, a: MlxArray, kth: c_int, axis: c_int, s: MlxStream) -> c_int;
    fn mlx_argsort_axis(res: *mut MlxArray, a: MlxArray, axis: c_int, s: MlxStream) -> c_int;
    fn mlx_topk_axis(res: *mut MlxArray, a: MlxArray, k: c_int, axis: c_int, s: MlxStream) -> c_int;
    fn mlx_tril(res: *mut MlxArray, x: MlxArray, k: c_int, s: MlxStream) -> c_int;
    fn mlx_triu(res: *mut MlxArray, x: MlxArray, k: c_int, s: MlxStream) -> c_int;

    // Fast Metal kernels
    fn mlx_fast_rms_norm(res: *mut MlxArray, x: MlxArray, weight: MlxArray, eps: f32, s: MlxStream) -> c_int;
    fn mlx_fast_layer_norm(res: *mut MlxArray, x: MlxArray, weight: MlxArray, bias: MlxArray, eps: f32, s: MlxStream) -> c_int;
    fn mlx_fast_scaled_dot_product_attention(
        res: *mut MlxArray,
        queries: MlxArray,
        keys: MlxArray,
        values: MlxArray,
        scale: f32,
        window_size: c_int,
        mask_mode: *const c_char,
        mask_arr: MlxArray,
        sinks: MlxArray,
        force_fused: bool,
        s: MlxStream,
    ) -> c_int;
    fn mlx_fast_gated_delta_update(
        res: *mut MlxVectorArray,
        queries: MlxArray,
        keys: MlxArray,
        values: MlxArray,
        gates: MlxArray,
        beta_: MlxArray,
        initial_state: MlxArray,
        mask: MlxArray,
        s: MlxStream,
    ) -> c_int;
}

// ---------------------------------------------------------------- error handling & thread-local stream

static INIT_ERROR_HANDLER: Once = Once::new();

thread_local! {
    static LAST_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
    static GPU_STREAM: StreamGuard = StreamGuard::gpu();
    static CPU_STREAM: StreamGuard = StreamGuard::cpu();
}

extern "C" fn error_handler(msg: *const c_char, _data: *mut c_void) {
    let text = if msg.is_null() {
        "unknown MLX error".to_string()
    } else {
        unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned()
    };
    LAST_ERROR.with(|slot| *slot.borrow_mut() = Some(text));
}

pub fn init_runtime() {
    INIT_ERROR_HANDLER.call_once(|| unsafe {
        mlx_set_error_handler(error_handler, ptr::null_mut(), None);
    });
}

fn check(code: c_int, op: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let detail = LAST_ERROR
        .with(|slot| slot.borrow_mut().take())
        .unwrap_or_else(|| format!("status {code}"));
    bail!("MLX {op} failed: {detail}");
}

struct StreamGuard(MlxStream);

impl StreamGuard {
    fn gpu() -> Self {
        init_runtime();
        Self(unsafe { mlx_default_gpu_stream_new() })
    }
    fn cpu() -> Self {
        init_runtime();
        Self(unsafe { mlx_default_cpu_stream_new() })
    }
}

impl Drop for StreamGuard {
    fn drop(&mut self) {
        if !self.0.ctx.is_null() {
            unsafe { mlx_stream_free(self.0) };
        }
    }
}

#[inline]
fn gpu_stream() -> MlxStream {
    GPU_STREAM.with(|s| s.0)
}

#[inline]
fn cpu_stream() -> MlxStream {
    CPU_STREAM.with(|s| s.0)
}

// ---------------------------------------------------------------- memory & sync helpers

pub fn synchronize() -> Result<()> {
    check(unsafe { mlx_synchronize(gpu_stream()) }, "synchronize")
}

pub fn clear_cache() -> Result<()> {
    init_runtime();
    check(unsafe { mlx_clear_cache() }, "clear_cache")
}

pub fn active_memory() -> Result<usize> {
    init_runtime();
    let mut n = 0usize;
    check(unsafe { mlx_get_active_memory(&mut n) }, "get_active_memory")?;
    Ok(n)
}

pub fn peak_memory() -> Result<usize> {
    init_runtime();
    let mut n = 0usize;
    check(unsafe { mlx_get_peak_memory(&mut n) }, "get_peak_memory")?;
    Ok(n)
}

pub fn cache_memory() -> Result<usize> {
    init_runtime();
    let mut n = 0usize;
    check(unsafe { mlx_get_cache_memory(&mut n) }, "get_cache_memory")?;
    Ok(n)
}

pub fn reset_peak_memory() -> Result<()> {
    init_runtime();
    check(unsafe { mlx_reset_peak_memory() }, "reset_peak_memory")
}

pub fn set_cache_limit(bytes: usize) -> Result<usize> {
    init_runtime();
    let mut prev = 0usize;
    check(unsafe { mlx_set_cache_limit(&mut prev, bytes) }, "set_cache_limit")?;
    Ok(prev)
}

pub fn set_memory_limit(bytes: usize) -> Result<usize> {
    init_runtime();
    let mut prev = 0usize;
    check(unsafe { mlx_set_memory_limit(&mut prev, bytes) }, "set_memory_limit")?;
    Ok(prev)
}

pub fn set_wired_limit(bytes: usize) -> Result<usize> {
    init_runtime();
    let mut prev = 0usize;
    check(unsafe { mlx_set_wired_limit(&mut prev, bytes) }, "set_wired_limit")?;
    Ok(prev)
}

pub fn eval_all(arrays: &[&Array]) -> Result<()> {
    if arrays.is_empty() {
        return Ok(());
    }
    let raw: Vec<MlxArray> = arrays.iter().map(|a| a.0).collect();
    let vec = VectorGuard(unsafe { mlx_vector_array_new_data(raw.as_ptr(), raw.len()) });
    check(unsafe { mlx_eval(vec.0) }, "eval")
}

pub fn async_eval_all(arrays: &[&Array]) -> Result<()> {
    if arrays.is_empty() {
        return Ok(());
    }
    let raw: Vec<MlxArray> = arrays.iter().map(|a| a.0).collect();
    let vec = VectorGuard(unsafe { mlx_vector_array_new_data(raw.as_ptr(), raw.len()) });
    check(unsafe { mlx_async_eval(vec.0) }, "async_eval")
}

/// Loads all tensors from a `.safetensors` file as lazy MLX arrays (nothing is materialized until evaluated).
pub fn load_safetensors(path: &Path) -> Result<HashMap<String, Array>> {
    init_runtime();
    let cpath = CString::new(path.to_str().ok_or_else(|| anyhow::anyhow!("non-UTF8 path: {}", path.display()))?)?;
    let mut map = unsafe { mlx_map_string_to_array_new() };
    let mut meta = unsafe { mlx_map_string_to_string_new() };
    let rc = unsafe { mlx_load_safetensors(&mut map, &mut meta, cpath.as_ptr(), cpu_stream()) };
    unsafe { mlx_map_string_to_string_free(meta) };
    if rc != 0 {
        unsafe { mlx_map_string_to_array_free(map) };
        check(rc, "load_safetensors")?;
    }

    let mut out = HashMap::new();
    let it = unsafe { mlx_map_string_to_array_iterator_new(map) };
    loop {
        let mut key: *const c_char = ptr::null();
        let mut val = unsafe { mlx_array_new() };
        let rc = unsafe { mlx_map_string_to_array_iterator_next(&mut key, &mut val, it) };
        if rc != 0 {
            unsafe { mlx_array_free(val) };
            break;
        }
        let name = unsafe { CStr::from_ptr(key) }.to_string_lossy().into_owned();
        out.insert(name, Array(val));
    }
    unsafe {
        mlx_map_string_to_array_iterator_free(it);
        mlx_map_string_to_array_free(map);
    }
    Ok(out)
}

struct VectorGuard(MlxVectorArray);

impl Drop for VectorGuard {
    fn drop(&mut self) {
        if !self.0.ctx.is_null() {
            unsafe { mlx_vector_array_free(self.0) };
        }
    }
}

fn unpack_vector(vec: MlxVectorArray) -> Result<Vec<Array>> {
    let guard = VectorGuard(vec);
    let n = unsafe { mlx_vector_array_size(guard.0) };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut elem = unsafe { mlx_array_new() };
        check(unsafe { mlx_vector_array_get(&mut elem, guard.0, i) }, "vector_array_get")?;
        out.push(Array(elem));
    }
    Ok(out)
}

// ---------------------------------------------------------------- Array wrapper

/// Owned RAII handle to an MLX array (`mlx_array`). Cloning is O(1) refcount bump.
pub struct Array(pub(crate) MlxArray);

// Safety: MLX arrays are refcounted immutable values once constructed; evaluation is serialized by callers.
unsafe impl Send for Array {}
unsafe impl Sync for Array {}

impl Clone for Array {
    fn clone(&self) -> Self {
        let mut dst = unsafe { mlx_array_new() };
        let rc = unsafe { mlx_array_set(&mut dst, self.0) };
        assert_eq!(rc, 0, "mlx_array_set failed during clone");
        Self(dst)
    }
}

impl Drop for Array {
    fn drop(&mut self) {
        if !self.0.ctx.is_null() {
            unsafe { mlx_array_free(self.0) };
            self.0.ctx = ptr::null_mut();
        }
    }
}

impl std::fmt::Debug for Array {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MlxArray({:?}, {:?})", self.shape(), self.dtype())
    }
}

impl Array {
    // ---- constructors ----

    pub fn from_f32(v: f32) -> Self {
        init_runtime();
        Self(unsafe { mlx_array_new_float32(v) })
    }

    pub fn from_i32(v: i32) -> Self {
        init_runtime();
        Self(unsafe { mlx_array_new_int(v) })
    }

    pub fn from_bool(v: bool) -> Self {
        init_runtime();
        Self(unsafe { mlx_array_new_bool(v) })
    }

    pub fn from_slice_f32(data: &[f32], shape: &[i32]) -> Result<Self> {
        init_runtime();
        let expected: usize = shape.iter().map(|&d| d as usize).product();
        ensure!(data.len() == expected, "f32 slice len {} != shape {:?}", data.len(), shape);
        Ok(Self(unsafe {
            mlx_array_new_data(data.as_ptr() as *const c_void, shape.as_ptr(), shape.len() as c_int, DType::Float32)
        }))
    }

    pub fn from_slice_u32(data: &[u32], shape: &[i32]) -> Result<Self> {
        init_runtime();
        let expected: usize = shape.iter().map(|&d| d as usize).product();
        ensure!(data.len() == expected, "u32 slice len {} != shape {:?}", data.len(), shape);
        Ok(Self(unsafe {
            mlx_array_new_data(data.as_ptr() as *const c_void, shape.as_ptr(), shape.len() as c_int, DType::Uint32)
        }))
    }

    pub fn from_slice_i32(data: &[i32], shape: &[i32]) -> Result<Self> {
        init_runtime();
        let expected: usize = shape.iter().map(|&d| d as usize).product();
        ensure!(data.len() == expected, "i32 slice len {} != shape {:?}", data.len(), shape);
        Ok(Self(unsafe {
            mlx_array_new_data(data.as_ptr() as *const c_void, shape.as_ptr(), shape.len() as c_int, DType::Int32)
        }))
    }

    /// Creates an array from raw little-endian bytes (e.g. mmap'd BF16/F16/F32 safetensors rows).
    pub fn from_raw_bytes(bytes: &[u8], shape: &[i32], dtype: DType) -> Result<Self> {
        init_runtime();
        let elem_bytes = match dtype {
            DType::Bool | DType::Uint8 | DType::Int8 => 1,
            DType::Uint16 | DType::Int16 | DType::Float16 | DType::Bfloat16 => 2,
            DType::Uint32 | DType::Int32 | DType::Float32 => 4,
            DType::Uint64 | DType::Int64 | DType::Float64 | DType::Complex64 => 8,
        };
        let expected: usize = shape.iter().map(|&d| d as usize).product::<usize>() * elem_bytes;
        ensure!(bytes.len() == expected, "raw bytes {} != expected {} for {:?} {:?}", bytes.len(), expected, shape, dtype);
        Ok(Self(unsafe {
            mlx_array_new_data(bytes.as_ptr() as *const c_void, shape.as_ptr(), shape.len() as c_int, dtype)
        }))
    }

    pub fn zeros(shape: &[i32], dtype: DType) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_zeros(&mut res, shape.as_ptr(), shape.len(), dtype, gpu_stream()) }, "zeros")?;
        Ok(Self(res))
    }

    pub fn ones(shape: &[i32], dtype: DType) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_ones(&mut res, shape.as_ptr(), shape.len(), dtype, gpu_stream()) }, "ones")?;
        Ok(Self(res))
    }

    pub fn full(shape: &[i32], val: &Array, dtype: DType) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_full(&mut res, shape.as_ptr(), shape.len(), val.0, dtype, gpu_stream()) }, "full")?;
        Ok(Self(res))
    }

    pub fn arange(start: f64, stop: f64, step: f64, dtype: DType) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_arange(&mut res, start, stop, step, dtype, gpu_stream()) }, "arange")?;
        Ok(Self(res))
    }

    pub fn eye(n: i32, dtype: DType) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_eye(&mut res, n, n, 0, dtype, gpu_stream()) }, "eye")?;
        Ok(Self(res))
    }

    // ---- metadata & extraction ----

    pub fn ndim(&self) -> usize {
        unsafe { mlx_array_ndim(self.0) }
    }

    pub fn shape(&self) -> Vec<i32> {
        let n = self.ndim();
        if n == 0 {
            return vec![];
        }
        let ptr = unsafe { mlx_array_shape(self.0) };
        unsafe { std::slice::from_raw_parts(ptr, n) }.to_vec()
    }

    pub fn dim(&self, axis: i32) -> i32 {
        unsafe { mlx_array_dim(self.0, axis) }
    }

    pub fn size(&self) -> usize {
        unsafe { mlx_array_size(self.0) }
    }

    pub fn nbytes(&self) -> usize {
        unsafe { mlx_array_nbytes(self.0) }
    }

    pub fn dtype(&self) -> DType {
        unsafe { mlx_array_dtype(self.0) }
    }

    pub fn eval(&self) -> Result<()> {
        check(unsafe { mlx_array_eval(self.0) }, "array_eval")
    }

    pub fn item_f32(&self) -> Result<f32> {
        let a = if self.dtype() == DType::Float32 { self.clone() } else { self.astype(DType::Float32)? };
        a.eval()?;
        let mut out = 0.0f32;
        check(unsafe { mlx_array_item_float32(&mut out, a.0) }, "item_float32")?;
        Ok(out)
    }

    pub fn item_u32(&self) -> Result<u32> {
        let a = if self.dtype() == DType::Uint32 { self.clone() } else { self.astype(DType::Uint32)? };
        a.eval()?;
        let mut out = 0u32;
        check(unsafe { mlx_array_item_uint32(&mut out, a.0) }, "item_uint32")?;
        Ok(out)
    }

    pub fn item_i32(&self) -> Result<i32> {
        let a = if self.dtype() == DType::Int32 { self.clone() } else { self.astype(DType::Int32)? };
        a.eval()?;
        let mut out = 0i32;
        check(unsafe { mlx_array_item_int32(&mut out, a.0) }, "item_int32")?;
        Ok(out)
    }

    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        let a = self.astype(DType::Float32)?.contiguous()?;
        a.eval()?;
        let n = a.size();
        if n == 0 {
            return Ok(vec![]);
        }
        let ptr = unsafe { mlx_array_data_float32(a.0) };
        ensure!(!ptr.is_null(), "mlx_array_data_float32 returned null");
        Ok(unsafe { std::slice::from_raw_parts(ptr, n) }.to_vec())
    }

    pub fn to_vec_u32(&self) -> Result<Vec<u32>> {
        let a = self.astype(DType::Uint32)?.contiguous()?;
        a.eval()?;
        let n = a.size();
        if n == 0 {
            return Ok(vec![]);
        }
        let ptr = unsafe { mlx_array_data_uint32(a.0) };
        ensure!(!ptr.is_null(), "mlx_array_data_uint32 returned null");
        Ok(unsafe { std::slice::from_raw_parts(ptr, n) }.to_vec())
    }

    pub fn to_vec_i64(&self) -> Result<Vec<i64>> {
        let a = self.astype(DType::Int64)?.contiguous()?;
        a.eval()?;
        let n = a.size();
        if n == 0 {
            return Ok(vec![]);
        }
        let ptr = unsafe { mlx_array_data_int64(a.0) };
        ensure!(!ptr.is_null(), "mlx_array_data_int64 returned null");
        Ok(unsafe { std::slice::from_raw_parts(ptr, n) }.to_vec())
    }

    // ---- shape & layout ops ----

    pub fn astype(&self, dtype: DType) -> Result<Self> {
        if self.dtype() == dtype {
            return Ok(self.clone());
        }
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_astype(&mut res, self.0, dtype, gpu_stream()) }, "astype")?;
        Ok(Self(res))
    }

    pub fn contiguous(&self) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_contiguous(&mut res, self.0, false, gpu_stream()) }, "contiguous")?;
        Ok(Self(res))
    }

    pub fn deep_copy(&self) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_copy(&mut res, self.0, gpu_stream()) }, "copy")?;
        Ok(Self(res))
    }

    pub fn reshape(&self, shape: &[i32]) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_reshape(&mut res, self.0, shape.as_ptr(), shape.len(), gpu_stream()) }, "reshape")?;
        Ok(Self(res))
    }

    pub fn transpose(&self) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_transpose(&mut res, self.0, gpu_stream()) }, "transpose")?;
        Ok(Self(res))
    }

    pub fn transpose_axes(&self, axes: &[i32]) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_transpose_axes(&mut res, self.0, axes.as_ptr(), axes.len(), gpu_stream()) }, "transpose_axes")?;
        Ok(Self(res))
    }

    pub fn swapaxes(&self, a1: i32, a2: i32) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_swapaxes(&mut res, self.0, a1, a2, gpu_stream()) }, "swapaxes")?;
        Ok(Self(res))
    }

    pub fn expand_dims(&self, axis: i32) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_expand_dims(&mut res, self.0, axis, gpu_stream()) }, "expand_dims")?;
        Ok(Self(res))
    }

    pub fn squeeze(&self, axis: i32) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_squeeze_axis(&mut res, self.0, axis, gpu_stream()) }, "squeeze")?;
        Ok(Self(res))
    }

    pub fn flatten(&self, start: i32, end: i32) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_flatten(&mut res, self.0, start, end, gpu_stream()) }, "flatten")?;
        Ok(Self(res))
    }

    pub fn broadcast_to(&self, shape: &[i32]) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_broadcast_to(&mut res, self.0, shape.as_ptr(), shape.len(), gpu_stream()) }, "broadcast_to")?;
        Ok(Self(res))
    }

    pub fn repeat(&self, repeats: i32, axis: i32) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_repeat_axis(&mut res, self.0, repeats, axis, gpu_stream()) }, "repeat")?;
        Ok(Self(res))
    }

    pub fn tile(&self, reps: &[i32]) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_tile(&mut res, self.0, reps.as_ptr(), reps.len(), gpu_stream()) }, "tile")?;
        Ok(Self(res))
    }

    // ---- elementwise & reductions ----

    pub fn add(&self, other: &Array) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_add(&mut res, self.0, other.0, gpu_stream()) }, "add")?;
        Ok(Self(res))
    }

    pub fn sub(&self, other: &Array) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_subtract(&mut res, self.0, other.0, gpu_stream()) }, "subtract")?;
        Ok(Self(res))
    }

    pub fn mul(&self, other: &Array) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_multiply(&mut res, self.0, other.0, gpu_stream()) }, "multiply")?;
        Ok(Self(res))
    }

    pub fn div(&self, other: &Array) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_divide(&mut res, self.0, other.0, gpu_stream()) }, "divide")?;
        Ok(Self(res))
    }

    pub fn neg(&self) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_negative(&mut res, self.0, gpu_stream()) }, "negative")?;
        Ok(Self(res))
    }

    pub fn abs(&self) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_abs(&mut res, self.0, gpu_stream()) }, "abs")?;
        Ok(Self(res))
    }

    pub fn sign(&self) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_sign(&mut res, self.0, gpu_stream()) }, "sign")?;
        Ok(Self(res))
    }

    pub fn sqrt(&self) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_sqrt(&mut res, self.0, gpu_stream()) }, "sqrt")?;
        Ok(Self(res))
    }

    pub fn rsqrt(&self) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_rsqrt(&mut res, self.0, gpu_stream()) }, "rsqrt")?;
        Ok(Self(res))
    }

    pub fn square(&self) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_square(&mut res, self.0, gpu_stream()) }, "square")?;
        Ok(Self(res))
    }

    pub fn exp(&self) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_exp(&mut res, self.0, gpu_stream()) }, "exp")?;
        Ok(Self(res))
    }

    pub fn log(&self) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_log(&mut res, self.0, gpu_stream()) }, "log")?;
        Ok(Self(res))
    }

    pub fn log1p(&self) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_log1p(&mut res, self.0, gpu_stream()) }, "log1p")?;
        Ok(Self(res))
    }

    pub fn erf(&self) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_erf(&mut res, self.0, gpu_stream()) }, "erf")?;
        Ok(Self(res))
    }

    pub fn tanh(&self) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_tanh(&mut res, self.0, gpu_stream()) }, "tanh")?;
        Ok(Self(res))
    }

    pub fn sigmoid(&self) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_sigmoid(&mut res, self.0, gpu_stream()) }, "sigmoid")?;
        Ok(Self(res))
    }

    pub fn silu(&self) -> Result<Self> {
        let s = self.sigmoid()?;
        self.mul(&s)
    }

    pub fn relu(&self) -> Result<Self> {
        let z = Array::from_f32(0.0).astype(self.dtype())?;
        self.maximum(&z)
    }

    pub fn softplus(&self) -> Result<Self> {
        // Numerically stable: max(x, 0) + log1p(exp(-|x|))
        let z = Array::from_f32(0.0).astype(self.dtype())?;
        let pos = self.maximum(&z)?;
        let neg_abs = self.abs()?.neg()?.exp()?.log1p()?;
        pos.add(&neg_abs)
    }

    /// Exact PyTorch `gelu(approximate="tanh")` matching `vision.rs` ViT blocks.
    pub fn gelu_tanh(&self) -> Result<Self> {
        let dt = self.dtype();
        let x = self.astype(DType::Float32)?;
        let c = Array::from_f32((2.0f32 / std::f32::consts::PI).sqrt());
        let k = Array::from_f32(0.044715);
        let half = Array::from_f32(0.5);
        let one = Array::from_f32(1.0);
        let x3 = x.mul(&x)?.mul(&x)?;
        let inner = x.add(&x3.mul(&k)?)?.mul(&c)?.tanh()?;
        let y = x.mul(&half)?.mul(&one.add(&inner)?)?;
        y.astype(dt)
    }

    /// Exact `gelu(approximate="none")` (`erf`) matching `vision.rs` merger.
    pub fn gelu_erf(&self) -> Result<Self> {
        let dt = self.dtype();
        let x = self.astype(DType::Float32)?;
        let inv_sqrt2 = Array::from_f32(std::f32::consts::FRAC_1_SQRT_2);
        let half = Array::from_f32(0.5);
        let one = Array::from_f32(1.0);
        let y = x.mul(&half)?.mul(&one.add(&x.mul(&inv_sqrt2)?.erf()?)?)?;
        y.astype(dt)
    }

    pub fn maximum(&self, other: &Array) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_maximum(&mut res, self.0, other.0, gpu_stream()) }, "maximum")?;
        Ok(Self(res))
    }

    pub fn minimum(&self, other: &Array) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_minimum(&mut res, self.0, other.0, gpu_stream()) }, "minimum")?;
        Ok(Self(res))
    }

    pub fn where_cond(cond: &Array, x: &Array, y: &Array) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_where(&mut res, cond.0, x.0, y.0, gpu_stream()) }, "where")?;
        Ok(Self(res))
    }

    pub fn greater(&self, other: &Array) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_greater(&mut res, self.0, other.0, gpu_stream()) }, "greater")?;
        Ok(Self(res))
    }

    pub fn greater_equal(&self, other: &Array) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_greater_equal(&mut res, self.0, other.0, gpu_stream()) }, "greater_equal")?;
        Ok(Self(res))
    }

    pub fn less(&self, other: &Array) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_less(&mut res, self.0, other.0, gpu_stream()) }, "less")?;
        Ok(Self(res))
    }

    pub fn less_equal(&self, other: &Array) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_less_equal(&mut res, self.0, other.0, gpu_stream()) }, "less_equal")?;
        Ok(Self(res))
    }

    pub fn sum_axis(&self, axis: i32, keepdims: bool) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_sum_axis(&mut res, self.0, axis, keepdims, gpu_stream()) }, "sum_axis")?;
        Ok(Self(res))
    }

    pub fn mean_axis(&self, axis: i32, keepdims: bool) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_mean_axis(&mut res, self.0, axis, keepdims, gpu_stream()) }, "mean_axis")?;
        Ok(Self(res))
    }

    pub fn max_axis(&self, axis: i32, keepdims: bool) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_max_axis(&mut res, self.0, axis, keepdims, gpu_stream()) }, "max_axis")?;
        Ok(Self(res))
    }

    pub fn argmax_axis(&self, axis: i32, keepdims: bool) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_argmax_axis(&mut res, self.0, axis, keepdims, gpu_stream()) }, "argmax_axis")?;
        Ok(Self(res))
    }

    pub fn cumsum_axis(&self, axis: i32) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(
            unsafe { mlx_cumsum_axis(&mut res, self.0, axis, false, true, MlxOptionalDtype::none(), gpu_stream()) },
            "cumsum_axis",
        )?;
        Ok(Self(res))
    }

    pub fn softmax_axis(&self, axis: i32, precise: bool) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_softmax_axis(&mut res, self.0, axis, precise, gpu_stream()) }, "softmax_axis")?;
        Ok(Self(res))
    }

    // ---- linear algebra, quantization, MoE ----

    pub fn matmul(&self, other: &Array) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_matmul(&mut res, self.0, other.0, gpu_stream()) }, "matmul")?;
        Ok(Self(res))
    }

    /// Quantizes `self` using affine group quantization. Returns `(weight_u32, scales, biases)`.
    pub fn quantize_affine(&self, group_size: i32, bits: i32) -> Result<(Array, Array, Array)> {
        let mut vec = unsafe { mlx_vector_array_new() };
        let mode = c"affine";
        check(
            unsafe {
                mlx_quantize(
                    &mut vec,
                    self.0,
                    MlxOptionalInt::some(group_size),
                    MlxOptionalInt::some(bits),
                    mode.as_ptr(),
                    MlxArray::EMPTY,
                    gpu_stream(),
                )
            },
            "quantize",
        )?;
        let mut parts = unpack_vector(vec)?;
        ensure!(parts.len() == 3, "expected 3 arrays from affine quantize, got {}", parts.len());
        let biases = parts.pop().unwrap();
        let scales = parts.pop().unwrap();
        let weight = parts.pop().unwrap();
        Ok((weight, scales, biases))
    }

    pub fn quantized_matmul(
        &self,
        weight: &Array,
        scales: &Array,
        biases: Option<&Array>,
        transpose: bool,
        group_size: i32,
        bits: i32,
    ) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        let mode = c"affine";
        let b = biases.map_or(MlxArray::EMPTY, |x| x.0);
        check(
            unsafe {
                mlx_quantized_matmul(
                    &mut res,
                    self.0,
                    weight.0,
                    scales.0,
                    b,
                    transpose,
                    MlxOptionalInt::some(group_size),
                    MlxOptionalInt::some(bits),
                    mode.as_ptr(),
                    gpu_stream(),
                )
            },
            "quantized_matmul",
        )?;
        Ok(Self(res))
    }

    pub fn gather_mm(
        &self,
        b: &Array,
        lhs_indices: Option<&Array>,
        rhs_indices: Option<&Array>,
        sorted_indices: bool,
    ) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        let lhs = lhs_indices.map_or(MlxArray::EMPTY, |x| x.0);
        let rhs = rhs_indices.map_or(MlxArray::EMPTY, |x| x.0);
        check(unsafe { mlx_gather_mm(&mut res, self.0, b.0, lhs, rhs, sorted_indices, gpu_stream()) }, "gather_mm")?;
        Ok(Self(res))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmm(
        &self,
        w: &Array,
        scales: &Array,
        biases: Option<&Array>,
        lhs_indices: Option<&Array>,
        rhs_indices: Option<&Array>,
        transpose: bool,
        group_size: i32,
        bits: i32,
        sorted_indices: bool,
    ) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        let mode = c"affine";
        let b = biases.map_or(MlxArray::EMPTY, |x| x.0);
        let lhs = lhs_indices.map_or(MlxArray::EMPTY, |x| x.0);
        let rhs = rhs_indices.map_or(MlxArray::EMPTY, |x| x.0);
        check(
            unsafe {
                mlx_gather_qmm(
                    &mut res,
                    self.0,
                    w.0,
                    scales.0,
                    b,
                    lhs,
                    rhs,
                    transpose,
                    MlxOptionalInt::some(group_size),
                    MlxOptionalInt::some(bits),
                    mode.as_ptr(),
                    MlxArray::EMPTY,
                    sorted_indices,
                    gpu_stream(),
                )
            },
            "gather_qmm",
        )?;
        Ok(Self(res))
    }

    // ---- conv, slice, concat, index, sort ----

    pub fn conv1d(&self, weight: &Array, stride: i32, padding: i32, dilation: i32, groups: i32) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(
            unsafe { mlx_conv1d(&mut res, self.0, weight.0, stride, padding, dilation, groups, gpu_stream()) },
            "conv1d",
        )?;
        Ok(Self(res))
    }

    pub fn concat(arrays: &[&Array], axis: i32) -> Result<Self> {
        ensure!(!arrays.is_empty(), "concat requires at least 1 array");
        if arrays.len() == 1 {
            return Ok(arrays[0].clone());
        }
        let raw: Vec<MlxArray> = arrays.iter().map(|a| a.0).collect();
        let vec = VectorGuard(unsafe { mlx_vector_array_new_data(raw.as_ptr(), raw.len()) });
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_concatenate_axis(&mut res, vec.0, axis, gpu_stream()) }, "concatenate_axis")?;
        Ok(Self(res))
    }

    pub fn stack(arrays: &[&Array], axis: i32) -> Result<Self> {
        ensure!(!arrays.is_empty(), "stack requires at least 1 array");
        let raw: Vec<MlxArray> = arrays.iter().map(|a| a.0).collect();
        let vec = VectorGuard(unsafe { mlx_vector_array_new_data(raw.as_ptr(), raw.len()) });
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_stack_axis(&mut res, vec.0, axis, gpu_stream()) }, "stack_axis")?;
        Ok(Self(res))
    }

    pub fn split_sections(&self, sections: &[i32], axis: i32) -> Result<Vec<Array>> {
        let mut vec = unsafe { mlx_vector_array_new() };
        check(
            unsafe { mlx_split_sections(&mut vec, self.0, sections.as_ptr(), sections.len(), axis, gpu_stream()) },
            "split_sections",
        )?;
        unpack_vector(vec)
    }

    pub fn slice(&self, start: &[i32], stop: &[i32]) -> Result<Self> {
        let strides = vec![1i32; start.len()];
        self.slice_strided(start, stop, &strides)
    }

    pub fn slice_strided(&self, start: &[i32], stop: &[i32], strides: &[i32]) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(
            unsafe {
                mlx_slice(
                    &mut res,
                    self.0,
                    start.as_ptr(),
                    start.len(),
                    stop.as_ptr(),
                    stop.len(),
                    strides.as_ptr(),
                    strides.len(),
                    gpu_stream(),
                )
            },
            "slice",
        )?;
        Ok(Self(res))
    }

    /// Slices `[from .. from + len]` along `axis` (equivalent to Candle's `narrow`).
    pub fn narrow(&self, axis: usize, from: i32, len: i32) -> Result<Self> {
        let shape = self.shape();
        ensure!(axis < shape.len(), "narrow axis {axis} out of range for {:?}", shape);
        let mut start = vec![0i32; shape.len()];
        let mut stop = shape;
        start[axis] = from;
        stop[axis] = from + len;
        self.slice(&start, &stop)
    }

    /// Updates `src[start..stop]` with `update`. Runs in-place on MLX when `src` has refcount 1!
    pub fn slice_update(self, update: &Array, start: &[i32], stop: &[i32]) -> Result<Self> {
        let strides = vec![1i32; start.len()];
        let mut res = unsafe { mlx_array_new() };
        check(
            unsafe {
                mlx_slice_update(
                    &mut res,
                    self.0,
                    update.0,
                    start.as_ptr(),
                    start.len(),
                    stop.as_ptr(),
                    stop.len(),
                    strides.as_ptr(),
                    strides.len(),
                    gpu_stream(),
                )
            },
            "slice_update",
        )?;
        Ok(Self(res))
    }

    pub fn pad_axis(&self, axis: i32, low: i32, high: i32, val: &Array) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        let axes = [axis];
        let lows = [low];
        let highs = [high];
        let mode = c"constant";
        check(
            unsafe {
                mlx_pad(
                    &mut res,
                    self.0,
                    axes.as_ptr(),
                    1,
                    lows.as_ptr(),
                    1,
                    highs.as_ptr(),
                    1,
                    val.0,
                    mode.as_ptr(),
                    gpu_stream(),
                )
            },
            "pad",
        )?;
        Ok(Self(res))
    }

    pub fn take_axis(&self, indices: &Array, axis: i32) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_take_axis(&mut res, self.0, indices.0, axis, gpu_stream()) }, "take_axis")?;
        Ok(Self(res))
    }

    pub fn take_along_axis(&self, indices: &Array, axis: i32) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_take_along_axis(&mut res, self.0, indices.0, axis, gpu_stream()) }, "take_along_axis")?;
        Ok(Self(res))
    }

    pub fn argpartition_axis(&self, kth: i32, axis: i32) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_argpartition_axis(&mut res, self.0, kth, axis, gpu_stream()) }, "argpartition_axis")?;
        Ok(Self(res))
    }

    pub fn argsort_axis(&self, axis: i32) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_argsort_axis(&mut res, self.0, axis, gpu_stream()) }, "argsort_axis")?;
        Ok(Self(res))
    }

    pub fn topk_axis(&self, k: i32, axis: i32) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_topk_axis(&mut res, self.0, k, axis, gpu_stream()) }, "topk_axis")?;
        Ok(Self(res))
    }

    pub fn tril(&self, k: i32) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        check(unsafe { mlx_tril(&mut res, self.0, k, gpu_stream()) }, "tril")?;
        Ok(Self(res))
    }

    // ---- fast Metal kernels ----

    pub fn fast_rms_norm(&self, weight: Option<&Array>, eps: f32) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        let w = weight.map_or(MlxArray::EMPTY, |a| a.0);
        check(unsafe { mlx_fast_rms_norm(&mut res, self.0, w, eps, gpu_stream()) }, "fast_rms_norm")?;
        Ok(Self(res))
    }

    pub fn fast_layer_norm(&self, weight: Option<&Array>, bias: Option<&Array>, eps: f32) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        let w = weight.map_or(MlxArray::EMPTY, |a| a.0);
        let b = bias.map_or(MlxArray::EMPTY, |a| a.0);
        check(unsafe { mlx_fast_layer_norm(&mut res, self.0, w, b, eps, gpu_stream()) }, "fast_layer_norm")?;
        Ok(Self(res))
    }

    /// MLX fused Metal scaled dot-product attention.
    /// `queries`: `[B, H_q, L_q, D]`, `keys`/`values`: `[B, H_kv, L_kv, D]`.
    /// `mask_mode`: `""` (no mask), `"causal"`, or `"array"` (with `mask_arr`).
    pub fn fast_sdpa(
        queries: &Array,
        keys: &Array,
        values: &Array,
        scale: f32,
        mask_mode: &str,
        mask_arr: Option<&Array>,
    ) -> Result<Self> {
        let mut res = unsafe { mlx_array_new() };
        let mode = CString::new(mask_mode)?;
        let m = mask_arr.map_or(MlxArray::EMPTY, |a| a.0);
        check(
            unsafe {
                mlx_fast_scaled_dot_product_attention(
                    &mut res,
                    queries.0,
                    keys.0,
                    values.0,
                    scale,
                    -1,
                    mode.as_ptr(),
                    m,
                    MlxArray::EMPTY,
                    false,
                    gpu_stream(),
                )
            },
            "fast_scaled_dot_product_attention",
        )?;
        Ok(Self(res))
    }

    /// MLX native fused Metal Gated DeltaNet recurrence update!
    /// Returns `(y, next_state)`.
    pub fn fast_gated_delta_update(
        queries: &Array,
        keys: &Array,
        values: &Array,
        gates: &Array,
        beta: &Array,
        initial_state: Option<&Array>,
        mask: Option<&Array>,
    ) -> Result<(Array, Array)> {
        let mut vec = unsafe { mlx_vector_array_new() };
        let st = initial_state.map_or(MlxArray::EMPTY, |a| a.0);
        let mk = mask.map_or(MlxArray::EMPTY, |a| a.0);
        check(
            unsafe {
                mlx_fast_gated_delta_update(
                    &mut vec,
                    queries.0,
                    keys.0,
                    values.0,
                    gates.0,
                    beta.0,
                    st,
                    mk,
                    gpu_stream(),
                )
            },
            "fast_gated_delta_update",
        )?;
        let mut parts = unpack_vector(vec)?;
        ensure!(parts.len() == 2, "expected 2 arrays from fast_gated_delta_update, got {}", parts.len());
        let state = parts.pop().unwrap();
        let y = parts.pop().unwrap();
        Ok((y, state))
    }
}
