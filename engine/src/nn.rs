//! Small building blocks shared by the text model and the vision encoder.

use crate::weights::Weights;
use anyhow::Result;
use candle_core::{D, DType, Tensor};

pub struct Linear {
    w: Tensor,
    bias: Option<Tensor>,
}

impl Linear {
    /// `w` is `[in, out]`.
    pub fn new(w: Tensor, bias: Option<Tensor>) -> Self {
        Self { w, bias }
    }

    pub fn load(w: &Weights, name: &str, bias: bool) -> Result<Self> {
        let weight = if w.is_packed() {
            w.get(&format!("{name}.weight_t"))?
        } else {
            w.get(&format!("{name}.weight"))?.t()?.contiguous()?
        };
        Ok(Self {
            w: weight,
            bias: if bias { Some(w.get(&format!("{name}.bias"))?) } else { None },
        })
    }

    /// `x` is `[tokens, in]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.matmul(&self.w)?;
        Ok(match &self.bias {
            Some(b) => y.broadcast_add(b)?,
            None => y,
        })
    }

    pub fn weight(&self) -> &Tensor {
        &self.w
    }

    pub fn has_bias(&self) -> bool {
        self.bias.is_some()
    }
}

/// Qwen4's RMS norm: the stored weight is an offset from one, and wide streams are normalised in groups.
pub struct RmsNorm {
    scale: Tensor,
    groups: usize,
    eps: f64,
}

impl RmsNorm {
    pub fn load(w: &Weights, name: &str, groups: usize, eps: f64) -> Result<Self> {
        let scale = if w.is_packed() {
            w.get(&format!("{name}.scale_f32"))?
        } else {
            (w.get(&format!("{name}.weight"))?.to_dtype(DType::F32)? + 1.0)?
        };
        Ok(Self { scale, groups, eps })
    }

    pub fn scale(&self) -> &Tensor {
        &self.scale
    }

    pub fn eps(&self) -> f64 {
        self.eps
    }

    /// Normalises the last dimension.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if x.device().is_cuda() && matches!(x.dtype(), DType::F32 | DType::BF16) {
            return crate::cuda::rmsnorm(x, &self.scale, self.groups, self.eps);
        }
        self.forward_candle(x)
    }

    /// Reference Candle implementation kept for CPU/Metal and CUDA parity tests.
    pub fn forward_candle(&self, x: &Tensor) -> Result<Tensor> {
        rmsnorm_candle(x, &self.scale, self.groups, self.eps)
    }
}

/// Reference grouped RMSNorm in Candle (computed in FP32, cast back to `x.dtype()`).
pub fn rmsnorm_candle(x: &Tensor, scale: &Tensor, groups: usize, eps: f64) -> Result<Tensor> {
    let dtype = x.dtype();
    let wide = x.to_dtype(DType::F32)?;
    let y = if groups == 1 {
        rms(&wide, eps)?
    } else {
        let full = wide.dims().to_vec();
        let size = full[full.len() - 1] / groups;
        rms(&wide.reshape(((), groups, size))?, eps)?.reshape(full)?
    };
    Ok(y.broadcast_mul(scale)?.to_dtype(dtype)?)
}

/// Reference LayerNorm in Candle (computed in FP32, cast back to `x.dtype()`).
pub fn layernorm_candle(x: &Tensor, scale: &Tensor, shift: &Tensor, eps: f64) -> Result<Tensor> {
    let wide = x.to_dtype(DType::F32)?;
    let wide = wide.broadcast_sub(&wide.mean_keepdim(D::Minus1)?)?;
    Ok(rms(&wide, eps)?.broadcast_mul(scale)?.broadcast_add(shift)?.to_dtype(x.dtype())?)
}

pub fn rms(x: &Tensor, eps: f64) -> Result<Tensor> {
    let inv = (x.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?.recip()?;
    Ok(x.broadcast_mul(&inv)?)
}

pub fn l2norm(x: &Tensor) -> Result<Tensor> {
    let inv = (x.sqr()?.sum_keepdim(D::Minus1)? + 1e-6)?.sqrt()?.recip()?;
    Ok(x.broadcast_mul(&inv)?)
}

/// `1 / (1 + exp(-x))`. Written this way round because the model leans on how small a small result is: in 16-bit,
/// `tanh(x / 2) / 2 + 1 / 2` gives exactly 0 for every `x` below about -7, and steps of 1/512 above that.
/// A large negative `x` gives `1 / infinity`, which is 0.
pub fn sigmoid(x: &Tensor) -> Result<Tensor> {
    Ok(x.neg()?.exp()?.affine(1.0, 1.0)?.recip()?)
}

/// `ln(1 + exp(x))`, without overflow.
pub fn softplus(x: &Tensor) -> Result<Tensor> {
    let tail = (x.abs()?.neg()?.exp()? + 1.0)?.log()?;
    Ok((x.relu()? + tail)?)
}

/// Worked out in 32-bit whatever format `x` is in, as the official code does: the sum runs over every token being
/// looked at, and in 16-bit it would lose most of its digits.
pub fn softmax_last(x: &Tensor) -> Result<Tensor> {
    let wide = x.to_dtype(DType::F32)?;
    let e = wide.broadcast_sub(&wide.max_keepdim(D::Minus1)?)?.exp()?;
    Ok(e.broadcast_div(&e.sum_keepdim(D::Minus1)?)?.to_dtype(x.dtype())?)
}

/// Swaps the two halves of the last dimension, negating the second: `[-x2, x1]`.
pub fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let half = x.dim(D::Minus1)? / 2;
    Ok(Tensor::cat(&[x.narrow(D::Minus1, half, half)?.neg()?, x.narrow(D::Minus1, 0, half)?], D::Minus1)?)
}

/// Rotates the first `cos.len()` values of the last dimension; the rest pass through. `x` is `[tokens, heads, dim]`,
/// `cos` and `sin` are `[tokens, rotary]`.
pub fn rotate(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (_, _, dim) = x.dims3()?;
    let rotary = cos.dim(1)?;
    let (cos, sin) = (cos.unsqueeze(1)?, sin.unsqueeze(1)?);
    let head = x.narrow(2, 0, rotary)?;
    let head = (head.broadcast_mul(&cos)? + rotate_half(&head)?.broadcast_mul(&sin)?)?;
    Ok(if rotary == dim { head } else { Tensor::cat(&[head, x.narrow(2, rotary, dim - rotary)?], 2)? })
}

/// Causal depthwise convolution over `[tokens, channels]`. `past` holds the inputs just before `x`
/// (`(kernel - 1) * dilation` rows), and `weight` is `[kernel, channels]`. Returns the output and the new `past`.
pub fn causal_conv(x: &Tensor, past: &Tensor, weight: &Tensor, dilation: usize) -> Result<(Tensor, Tensor)> {
    let (tokens, kernel) = (x.dim(0)?, weight.dim(0)?);
    let joined = Tensor::cat(&[past, x], 0)?;
    let out = if tokens == 1 && dilation == 1 {
        (&joined * weight)?.sum_keepdim(0)?
    } else {
        let mut out = joined.narrow(0, 0, tokens)?.broadcast_mul(&weight.get(0)?)?;
        for j in 1..kernel {
            out = (out + joined.narrow(0, j * dilation, tokens)?.broadcast_mul(&weight.get(j)?)?)?;
        }
        out
    };
    let keep = past.dim(0)?;
    // `copy` so a snapshot holding this state does not keep the whole input alive.
    let past = joined.narrow(0, joined.dim(0)? - keep, keep)?.copy()?;
    Ok((out, past))
}

/// Loads a depthwise kernel `[channels, 1, kernel]` as `[kernel, channels]`.
pub fn conv_weight(w: &Weights, name: &str) -> Result<Tensor> {
    if w.is_packed() {
        return w.get(&format!("{name}.weight_kc"));
    }
    Ok(w.get(&format!("{name}.weight"))?.squeeze(1)?.t()?.contiguous()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    /// The real model runs in 16-bit and the tiny one in 32-bit, so this is the only place a 16-bit slip shows here.
    /// Qwen4's n-gram layer makes gates of -4 to -8 and then rescales them, so it is the ratio that has to be right.
    #[test]
    fn sigmoid_keeps_small_results_in_16_bit() -> Result<()> {
        let x = [-12.0f32, -8.0, -6.0, -3.5, -1.0, 0.0, 2.0, 9.0];
        let got: Vec<f32> = sigmoid(&Tensor::new(&x, &Device::Cpu)?.to_dtype(DType::BF16)?)?.to_dtype(DType::F32)?.to_vec1()?;
        for (x, got) in x.iter().zip(got) {
            let want = 1.0 / (1.0 + (-x).exp());
            assert!((got - want).abs() <= want * 0.02, "sigmoid({x}) is {want}, got {got}");
        }
        Ok(())
    }
}
