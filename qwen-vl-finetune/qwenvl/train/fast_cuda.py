"""Runtime-compiled CUDA kernels (NVRTC + driver API through ctypes).

The container has no host C compiler, so Triton / Inductor cannot build launchers.  These kernels
are compiled once per process with NVRTC and launched with cuLaunchKernel on PyTorch's current
stream.  Every kernel is deterministic (fixed reduction orders, no atomics).

Numerics follow the reference PyTorch graph: values that the reference materialises in BF16 are
rounded to BF16 at the same points, and FP32 math stays FP32 (or better).
"""
import ctypes
import os
import struct
import sys
import threading

import torch

_SRC = r'''
#include <cuda_bf16.h>
typedef __nv_bfloat16 bf16;
#define DEV __device__ __forceinline__
#define FULL 0xffffffffu
#define INFINITY __int_as_float(0x7f800000)
DEV float b2f(bf16 x) { return __bfloat162float(x); }
DEV bf16 f2b(float x) { return __float2bfloat16_rn(x); }
DEV float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
DEV float mul(float a, float b) { return __fmul_rn(a, b); }
DEV float add(float a, float b) { return __fadd_rn(a, b); }
DEV float sub(float a, float b) { return __fsub_rn(a, b); }

struct __align__(16) V8 { bf16 v[8]; };
struct __align__(8) V4 { bf16 v[4]; };
struct __align__(4) V2 { bf16 v[2]; };

DEV float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
  return v;
}
DEV float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL, v, o));
  return v;
}
template <int NT> DEV float block_sum(float v, float* sh) {
  v = warp_sum(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (l == 0) sh[w] = v;
  __syncthreads();
  if (w == 0) {
    float r = (l < NT / 32) ? sh[l] : 0.f;
    r = warp_sum(r);
    if (l == 0) sh[32] = r;
  }
  __syncthreads();
  const float res = sh[32];
  __syncthreads();
  return res;
}
template <int NT> DEV float block_max(float v, float* sh) {
  v = warp_max(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (l == 0) sh[w] = v;
  __syncthreads();
  if (w == 0) {
    float r = (l < NT / 32) ? sh[l] : -INFINITY;
    r = warp_max(r);
    if (l == 0) sh[32] = r;
  }
  __syncthreads();
  const float res = sh[32];
  __syncthreads();
  return res;
}

// ---------------------------------------------------------------- RMSNorm (D = 2048), one warp per row
// The mean of squares reproduces the reduction order of PyTorch's reduce kernel for this shape
// (vectorised float4 loads per lane at stride 128, four accumulators, shfl_down tree), so the
// forward is bitwise identical to `x.float().pow(2).mean(-1)` followed by rsqrt.
DEV float ref_rowsum2048(const float* v) {  // v[64]: element 4*lane + 128*j + i at v[4*j + i]
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j++) { a0 = add(a0, v[4 * j]); a1 = add(a1, v[4 * j + 1]); a2 = add(a2, v[4 * j + 2]); a3 = add(a3, v[4 * j + 3]); }
  float r = add(add(add(a0, a1), a2), a3);
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) r = add(r, __shfl_down_sync(FULL, r, o));
  return __shfl_sync(FULL, r, 0);
}
// y = bf16(w * bf16(s * rsqrt(mean(s^2) + eps))), s = x (+ res, rounded to bf16)
extern "C" __global__ void __launch_bounds__(256) rms_fwd(
    const bf16* __restrict__ x, const bf16* __restrict__ res, bf16* __restrict__ sum_out,
    const bf16* __restrict__ w, bf16* __restrict__ y, float* __restrict__ rstd_out, float eps, int T) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= T) return;
  const long long base = (long long)row * 2048 + lane * 4;
  float s[64], q[64];
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const V4 xv = *reinterpret_cast<const V4*>(x + base + 128 * j);
    if (res != nullptr) {
      const V4 rv = *reinterpret_cast<const V4*>(res + base + 128 * j);
      V4 sv;
#pragma unroll
      for (int i = 0; i < 4; i++) { sv.v[i] = f2b(add(b2f(xv.v[i]), b2f(rv.v[i]))); s[4 * j + i] = b2f(sv.v[i]); }
      if (sum_out != nullptr) *reinterpret_cast<V4*>(sum_out + base + 128 * j) = sv;
    } else {
#pragma unroll
      for (int i = 0; i < 4; i++) s[4 * j + i] = b2f(xv.v[i]);
    }
  }
#pragma unroll
  for (int k = 0; k < 64; k++) q[k] = mul(s[k], s[k]);
  const float ss = ref_rowsum2048(q);
  const float r = rsqrtf(add(mul(ss, 1.0f / 2048.f), eps));
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const V4 wv = *reinterpret_cast<const V4*>(w + lane * 4 + 128 * j);
    V4 yv;
#pragma unroll
    for (int i = 0; i < 4; i++) yv.v[i] = f2b(mul(b2f(wv.v[i]), rbf(mul(s[4 * j + i], r))));
    *reinterpret_cast<V4*>(y + base + 128 * j) = yv;
  }
  if (lane == 0) rstd_out[row] = r;
}

// RMSNorm backward (same layout).  dx = bf16(bf16(dnorm) + dres); dwpart[row] = bf16(dy * n) products.
extern "C" __global__ void __launch_bounds__(256) rms_bwd(
    const bf16* __restrict__ dy, const bf16* __restrict__ s, const float* __restrict__ rstd,
    const bf16* __restrict__ w, const bf16* __restrict__ dres, bf16* __restrict__ dx,
    float* __restrict__ dwpart, int T) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= T) return;
  const long long base = (long long)row * 2048 + lane * 4;
  const float r = rstd[row];
  float g[64], sf[64], pr[64];
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const V4 dyv = *reinterpret_cast<const V4*>(dy + base + 128 * j);
    const V4 sv = *reinterpret_cast<const V4*>(s + base + 128 * j);
    const V4 wv = *reinterpret_cast<const V4*>(w + lane * 4 + 128 * j);
    float4 dw;
    float* dwp = reinterpret_cast<float*>(&dw);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int k = 4 * j + i;
      const float d = b2f(dyv.v[i]);
      sf[k] = b2f(sv.v[i]);
      g[k] = rbf(mul(d, b2f(wv.v[i])));
      pr[k] = mul(g[k], sf[k]);
      dwp[i] = rbf(mul(d, rbf(mul(sf[k], r))));
    }
    *reinterpret_cast<float4*>(dwpart + (long long)row * 2048 + lane * 4 + 128 * j) = dw;
  }
  const float c = ref_rowsum2048(pr);
  const float ga = mul(mul(-0.5f, c), mul(mul(r, r), r));
  const float gp = mul(ga, 1.0f / 2048.f);
#pragma unroll
  for (int j = 0; j < 16; j++) {
    V4 out;
    if (dres != nullptr) {
      const V4 dr = *reinterpret_cast<const V4*>(dres + base + 128 * j);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int k = 4 * j + i;
        out.v[i] = f2b(add(rbf(add(mul(g[k], r), mul(gp, mul(2.f, sf[k])))), b2f(dr.v[i])));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int k = 4 * j + i;
        out.v[i] = f2b(add(mul(g[k], r), mul(gp, mul(2.f, sf[k]))));
      }
    }
    *reinterpret_cast<V4*>(dx + base + 128 * j) = out;
  }
}

// grad[col] = bf16((accumulate ? grad[col] : 0) + bf16(sum_n dy[n, col]))  (bias gradients)
extern "C" __global__ void bias_grad(const bf16* __restrict__ dy, int N, int C, bf16* __restrict__ grad, int accumulate) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= C) return;
  float a = 0.f;
  for (int n = 0; n < N; n++) a += b2f(dy[(long long)n * C + col]);
  grad[col] = accumulate ? f2b(add(b2f(grad[col]), rbf(a))) : f2b(a);
}

// ---------------------------------------------------------------- q/k RMSNorm + rotary (head_dim 128)
// qkv [T, 4096]: q heads 0..15, k heads 16..23 (cols h*128).  One warp per (t, head); lane l holds
// elements l, l+32, l+64, l+96 (PyTorch's reduce layout for a 128-wide row), so the rotate-half
// partner of element l+32i is element l+32(i^2) in the same lane.
DEV float ref_rowsum128(float a0, float a1, float a2, float a3) {
  float r = add(add(add(a0, a1), a2), a3);
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) r = add(r, __shfl_down_sync(FULL, r, o));
  return __shfl_sync(FULL, r, 0);
}
extern "C" __global__ void __launch_bounds__(256) qk_fwd(
    const bf16* __restrict__ qkv, const bf16* __restrict__ cosb, const bf16* __restrict__ sinb,
    const bf16* __restrict__ wq, const bf16* __restrict__ wk, bf16* __restrict__ qr, bf16* __restrict__ kr,
    float* __restrict__ rq, float* __restrict__ rk, int T, float eps) {
  const int gw = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (gw >= T * 24) return;
  const int t = gw / 24, h = gw - t * 24;
  const bool isq = h < 16;
  const bf16* src = qkv + (long long)t * 4096 + h * 128 + lane;
  const bf16* w = (isq ? wq : wk) + lane;
  const bf16* cs = cosb + (long long)t * 128 + lane;
  const bf16* sn = sinb + (long long)t * 128 + lane;
  float x[4], y[4];
#pragma unroll
  for (int i = 0; i < 4; i++) x[i] = b2f(src[32 * i]);
  const float ss = ref_rowsum128(mul(x[0], x[0]), mul(x[1], x[1]), mul(x[2], x[2]), mul(x[3], x[3]));
  const float r = rsqrtf(add(mul(ss, 1.0f / 128.f), eps));
#pragma unroll
  for (int i = 0; i < 4; i++) y[i] = rbf(mul(b2f(w[32 * i]), rbf(mul(x[i], r))));
  bf16* dst = (isq ? (qr + ((long long)t * 16 + h) * 128) : (kr + ((long long)t * 8 + (h - 16)) * 128)) + lane;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float rh = (i < 2) ? -y[i + 2] : y[i - 2];
    dst[32 * i] = f2b(add(rbf(mul(y[i], b2f(cs[32 * i]))), rbf(mul(rh, b2f(sn[32 * i])))));
  }
  if (lane == 0) { if (isq) rq[t * 16 + h] = r; else rk[t * 8 + h - 16] = r; }
}

// Backward of qk_fwd: writes dq/dk (pre-norm) into dqkv[:, 0:3072] (row stride 4096) and per-block
// partial weight-gradient sums (q: 2 slots per token, k: 1 slot per token).
extern "C" __global__ void __launch_bounds__(256) qk_bwd(
    const bf16* __restrict__ dqr, const bf16* __restrict__ dkr, const bf16* __restrict__ qkv,
    const bf16* __restrict__ cosb, const bf16* __restrict__ sinb, const bf16* __restrict__ wq,
    const bf16* __restrict__ wk, const float* __restrict__ rq, const float* __restrict__ rk,
    bf16* __restrict__ dqkv, float* __restrict__ qpart, float* __restrict__ kpart) {
  __shared__ float shp[8][128];
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int gw = blockIdx.x * 8 + wid;
  const int t = gw / 24, h = gw - t * 24;
  const bool isq = h < 16;
  const bf16* gsrc = (isq ? (dqr + ((long long)t * 16 + h) * 128) : (dkr + ((long long)t * 8 + (h - 16)) * 128)) + lane;
  const bf16* cs = cosb + (long long)t * 128 + lane;
  const bf16* sn = sinb + (long long)t * 128 + lane;
  const bf16* xs = qkv + (long long)t * 4096 + h * 128 + lane;
  const bf16* w = (isq ? wq : wk) + lane;
  const float r = isq ? rq[t * 16 + h] : rk[t * 8 + h - 16];
  float gA[4], gR[4], gy[4], xf[4], g[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float go = b2f(gsrc[32 * i]);
    gA[i] = rbf(mul(go, b2f(cs[32 * i])));
    gR[i] = rbf(mul(go, b2f(sn[32 * i])));
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float gB = (i < 2) ? gR[i + 2] : -gR[i - 2];
    gy[i] = rbf(add(gA[i], gB));
    xf[i] = b2f(xs[32 * i]);
    g[i] = rbf(mul(gy[i], b2f(w[32 * i])));
    shp[wid][lane + 32 * i] = rbf(mul(gy[i], rbf(mul(xf[i], r))));
  }
  const float c = ref_rowsum128(mul(g[0], xf[0]), mul(g[1], xf[1]), mul(g[2], xf[2]), mul(g[3], xf[3]));
  const float ga = mul(mul(-0.5f, c), mul(mul(r, r), r));
  const float gp = mul(ga, 1.0f / 128.f);
  bf16* out = dqkv + (long long)t * 4096 + h * 128 + lane;
#pragma unroll
  for (int i = 0; i < 4; i++) out[32 * i] = f2b(add(mul(g[i], r), mul(gp, mul(2.f, xf[i]))));
  __syncthreads();
  if (threadIdx.x < 128) {
    float a = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) a += shp[k][threadIdx.x];
    const int b = blockIdx.x, tt = b / 3, sub = b - tt * 3;
    if (sub < 2) qpart[((long long)tt * 2 + sub) * 128 + threadIdx.x] = a;
    else kpart[(long long)tt * 128 + threadIdx.x] = a;
  }
}

// ---------------------------------------------------------------- SwiGLU
DEV float silu_f(float x) { return x / (1.0f + expf(-x)); }
// gu [T, 2F] (gate | up) -> m [T, F] = bf16(bf16(silu(g)) * u)
extern "C" __global__ void swiglu_fwd(const bf16* __restrict__ gu, bf16* __restrict__ m, int T, int F) {
  const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (i >= (long long)T * F) return;
  const long long t = i / F;
  const long long j = i - t * F;
  const V8 gv = *reinterpret_cast<const V8*>(gu + t * 2 * F + j);
  const V8 uv = *reinterpret_cast<const V8*>(gu + t * 2 * F + F + j);
  V8 o;
#pragma unroll
  for (int k = 0; k < 8; k++) o.v[k] = f2b(mul(rbf(silu_f(b2f(gv.v[k]))), b2f(uv.v[k])));
  *reinterpret_cast<V8*>(m + i) = o;
}
extern "C" __global__ void swiglu_bwd(const bf16* __restrict__ dm, const bf16* __restrict__ gu, bf16* __restrict__ dgu, int T, int F) {
  const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (i >= (long long)T * F) return;
  const long long t = i / F;
  const long long j = i - t * F;
  const V8 gv = *reinterpret_cast<const V8*>(gu + t * 2 * F + j);
  const V8 uv = *reinterpret_cast<const V8*>(gu + t * 2 * F + F + j);
  const V8 dv = *reinterpret_cast<const V8*>(dm + i);
  V8 og, ou;
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const float g = b2f(gv.v[k]), u = b2f(uv.v[k]), d = b2f(dv.v[k]);
    const float a = rbf(silu_f(g));
    const float ga = rbf(mul(d, u));
    ou.v[k] = f2b(mul(d, a));
    const float sig = 1.0f / (1.0f + expf(-g));
    og.v[k] = f2b(ga * sig * (1.0f + g * (1.0f - sig)));
  }
  *reinterpret_cast<V8*>(dgu + t * 2 * F + j) = og;
  *reinterpret_cast<V8*>(dgu + t * 2 * F + F + j) = ou;
}

// ---------------------------------------------------------------- fused cross entropy (fwd + bwd)
// logits [R, V] bf16 (overwritten by dlogits), tgt [R] int32, loss_out [R] fp32.  c = 0.125 / n_valid.
extern "C" __global__ void __launch_bounds__(1024) ce_fwd_bwd(
    bf16* __restrict__ logits, const int* __restrict__ tgt, float* __restrict__ loss_out, int V, const float* __restrict__ cptr) {
  __shared__ float sh[33];
  bf16* L = logits + (long long)blockIdx.x * V;
  const int n8 = V >> 3;
  float mx = -INFINITY;
  for (int k = threadIdx.x; k < n8; k += 1024) {
    const V8 v = *reinterpret_cast<const V8*>(L + k * 8);
#pragma unroll
    for (int i = 0; i < 8; i++) mx = fmaxf(mx, b2f(v.v[i]));
  }
  mx = block_max<1024>(mx, sh);
  float s = 0.f;
  for (int k = threadIdx.x; k < n8; k += 1024) {
    const V8 v = *reinterpret_cast<const V8*>(L + k * 8);
#pragma unroll
    for (int i = 0; i < 8; i++) s += expf(sub(b2f(v.v[i]), mx));
  }
  s = block_sum<1024>(s, sh);
  const float logsum = logf(s);
  const int tg = tgt[blockIdx.x];
  const float xt = b2f(L[tg]);
  __syncthreads();
  const float c = *cptr;
  for (int k = threadIdx.x; k < n8; k += 1024) {
    V8 v = *reinterpret_cast<const V8*>(L + k * 8);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float o = sub(sub(b2f(v.v[i]), mx), logsum);
      float gr = mul(expf(o), c);
      if (k * 8 + i == tg) gr = sub(gr, c);
      v.v[i] = f2b(gr);
    }
    *reinterpret_cast<V8*>(L + k * 8) = v;
  }
  if (threadIdx.x == 0) loss_out[blockIdx.x] = -sub(sub(xt, mx), logsum);
}

// ---------------------------------------------------------------- embeddings (D = 2048)
// out[t] = rank[t] >= 0 ? img[rank[t]] : E[ids[t]]
extern "C" __global__ void __launch_bounds__(256) embed_fwd(
    const int* __restrict__ ids, const int* __restrict__ rank, const bf16* __restrict__ E,
    const bf16* __restrict__ img, bf16* __restrict__ out) {
  const int t = blockIdx.x;
  const int r = rank[t];
  const bf16* src = (r >= 0) ? (img + (long long)r * 2048) : (E + (long long)ids[t] * 2048);
  *reinterpret_cast<V8*>(out + (long long)t * 2048 + threadIdx.x * 8) = *reinterpret_cast<const V8*>(src + threadIdx.x * 8);
}
// grad[uniq[u]] += sum_{k in seg u} dh[pos[k]]  (fp32 accumulation, one rounding)
extern "C" __global__ void __launch_bounds__(256) embed_bwd(
    const bf16* __restrict__ dh, const int* __restrict__ uniq, const int* __restrict__ segptr,
    const int* __restrict__ pos, bf16* __restrict__ grad) {
  const int u = blockIdx.x;
  const int s0 = segptr[u], s1 = segptr[u + 1];
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; i++) acc[i] = 0.f;
  for (int k = s0; k < s1; k++) {
    const V8 v = *reinterpret_cast<const V8*>(dh + (long long)pos[k] * 2048 + threadIdx.x * 8);
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] += b2f(v.v[i]);
  }
  bf16* gp = grad + (long long)uniq[u] * 2048 + threadIdx.x * 8;
  V8 g = *reinterpret_cast<V8*>(gp);
#pragma unroll
  for (int i = 0; i < 8; i++) g.v[i] = f2b(add(b2f(g.v[i]), acc[i]));
  *reinterpret_cast<V8*>(gp) = g;
}

// ---------------------------------------------------------------- vision position embedding (D = 1024)
// out[p] = bf16(pe[p] + ((bf16(w0 E[i0]) + bf16(w1 E[i1])) + bf16(w2 E[i2])) + bf16(w3 E[i3]))  (bf16 sums)
extern "C" __global__ void __launch_bounds__(128) posemb_fwd(
    const bf16* __restrict__ pe, const bf16* __restrict__ E, const int* __restrict__ idx,
    const float* __restrict__ wts, bf16* __restrict__ out, int P) {
  const int p = blockIdx.x;
  const int d = threadIdx.x * 8;
  float prod[4][8];
#pragma unroll
  for (int c = 0; c < 4; c++) {
    const float w = wts[c * P + p];
    const V8 e = *reinterpret_cast<const V8*>(E + (long long)idx[c * P + p] * 1024 + d);
#pragma unroll
    for (int i = 0; i < 8; i++) prod[c][i] = rbf(mul(w, b2f(e.v[i])));
  }
  const V8 pv = *reinterpret_cast<const V8*>(pe + (long long)p * 1024 + d);
  V8 o;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const float s = rbf(add(rbf(add(rbf(add(prod[0][i], prod[1][i])), prod[2][i])), prod[3][i]));
    o.v[i] = f2b(add(b2f(pv.v[i]), s));
  }
  *reinterpret_cast<V8*>(out + (long long)p * 1024 + d) = o;
}
// grad[row u] += bf16(sum_k bf16(dout[ent_p[k]] * ent_w[k]))
extern "C" __global__ void __launch_bounds__(128) posemb_bwd(
    const bf16* __restrict__ dout, const int* __restrict__ uniq, const int* __restrict__ segptr,
    const int* __restrict__ ent_p, const float* __restrict__ ent_w, bf16* __restrict__ grad) {
  const int u = blockIdx.x;
  const int d = threadIdx.x * 8;
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; i++) acc[i] = 0.f;
  for (int k = segptr[u]; k < segptr[u + 1]; k++) {
    const float w = ent_w[k];
    const V8 v = *reinterpret_cast<const V8*>(dout + (long long)ent_p[k] * 1024 + d);
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] += rbf(mul(b2f(v.v[i]), w));
  }
  bf16* gp = grad + (long long)uniq[u] * 1024 + d;
  V8 g = *reinterpret_cast<V8*>(gp);
#pragma unroll
  for (int i = 0; i < 8; i++) g.v[i] = f2b(add(b2f(g.v[i]), rbf(acc[i])));
  *reinterpret_cast<V8*>(gp) = g;
}

// ---------------------------------------------------------------- vision rotary (head_dim 64, fp32 math)
// qkv [P, 3072]: q cols 0..1023, k cols 1024..2047 (16 heads x 64).  One warp per (p, head of 32).
extern "C" __global__ void __launch_bounds__(256) vrope_fwd(
    const bf16* __restrict__ qkv, const float* __restrict__ cosv, const float* __restrict__ sinv,
    bf16* __restrict__ qr, bf16* __restrict__ kr, int P) {
  const int gw = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (gw >= P * 32) return;
  const int p = gw >> 5, hh = gw & 31;
  const V2 xv = *reinterpret_cast<const V2*>(qkv + (long long)p * 3072 + hh * 64 + lane * 2);
  const float2 cv = *reinterpret_cast<const float2*>(cosv + (long long)p * 64 + lane * 2);
  const float2 sv = *reinterpret_cast<const float2*>(sinv + (long long)p * 64 + lane * 2);
  const float x0 = b2f(xv.v[0]), x1 = b2f(xv.v[1]);
  const float p0 = __shfl_xor_sync(FULL, x0, 16), p1 = __shfl_xor_sync(FULL, x1, 16);
  const float r0 = (lane < 16) ? -p0 : p0, r1 = (lane < 16) ? -p1 : p1;
  V2 o;
  o.v[0] = f2b(add(mul(x0, cv.x), mul(r0, sv.x)));
  o.v[1] = f2b(add(mul(x1, cv.y), mul(r1, sv.y)));
  bf16* dst = (hh < 16) ? (qr + ((long long)p * 16 + hh) * 64) : (kr + ((long long)p * 16 + hh - 16) * 64);
  *reinterpret_cast<V2*>(dst + lane * 2) = o;
}
extern "C" __global__ void __launch_bounds__(256) vrope_bwd(
    const bf16* __restrict__ dqr, const bf16* __restrict__ dkr, const float* __restrict__ cosv,
    const float* __restrict__ sinv, bf16* __restrict__ dqkv, int P) {
  const int gw = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (gw >= P * 32) return;
  const int p = gw >> 5, hh = gw & 31;
  const bf16* src = (hh < 16) ? (dqr + ((long long)p * 16 + hh) * 64) : (dkr + ((long long)p * 16 + hh - 16) * 64);
  const V2 gv = *reinterpret_cast<const V2*>(src + lane * 2);
  const float2 cv = *reinterpret_cast<const float2*>(cosv + (long long)p * 64 + lane * 2);
  const float2 sv = *reinterpret_cast<const float2*>(sinv + (long long)p * 64 + lane * 2);
  const float g0 = b2f(gv.v[0]), g1 = b2f(gv.v[1]);
  const float R0 = mul(g0, sv.x), R1 = mul(g1, sv.y);
  const float q0 = __shfl_xor_sync(FULL, R0, 16), q1 = __shfl_xor_sync(FULL, R1, 16);
  const float b0 = (lane < 16) ? q0 : -q0, b1 = (lane < 16) ? q1 : -q1;
  V2 o;
  o.v[0] = f2b(add(mul(g0, cv.x), b0));
  o.v[1] = f2b(add(mul(g1, cv.y), b1));
  *reinterpret_cast<V2*>(dqkv + (long long)p * 3072 + hh * 64 + lane * 2) = o;
}

// ---------------------------------------------------------------- rotary tables
// text (interleaved mRoPE, mrope_section [24, 20, 20]): cos/sin [T, 128] bf16
extern "C" __global__ void rope_tab(const long long* __restrict__ pos, const float* __restrict__ inv_freq,
                                     bf16* __restrict__ cosb, bf16* __restrict__ sinb, int T, long long pos_stride) {
  const int t = blockIdx.x, j = threadIdx.x;  // 64 threads
  int sec = 0;
  if (j < 60) { const int m3 = j % 3; sec = (m3 == 1) ? 1 : ((m3 == 2) ? 2 : 0); }
  const float f = mul((float)pos[sec * pos_stride + t], inv_freq[j]);
  const bf16 c = f2b(cosf(f)), s = f2b(sinf(f));
  cosb[(long long)t * 128 + j] = c; cosb[(long long)t * 128 + 64 + j] = c;
  sinb[(long long)t * 128 + j] = s; sinb[(long long)t * 128 + 64 + j] = s;
}
// vision: rc [P, 2] (row, col) -> cos/sin [P, 64] fp32
extern "C" __global__ void vrope_tab(const int* __restrict__ rc, const float* __restrict__ inv_freq,
                                      float* __restrict__ cosv, float* __restrict__ sinv) {
  const int p = blockIdx.x, j = threadIdx.x;  // 64 threads
  const int k = j & 31;
  const float f = mul((float)rc[p * 2 + (k >> 4)], inv_freq[k & 15]);
  cosv[(long long)p * 64 + j] = cosf(f);
  sinv[(long long)p * 64 + j] = sinf(f);
}

// ---------------------------------------------------------------- optimizer
// partial sums of squares over a flat bf16 buffer (one partial per block, fixed order)
extern "C" __global__ void __launch_bounds__(512) sumsq_part(const bf16* __restrict__ g, long long n8, float* __restrict__ part) {
  __shared__ float sh[33];
  float a = 0.f;
  for (long long k = (long long)blockIdx.x * 512 + threadIdx.x; k < n8; k += (long long)gridDim.x * 512) {
    const V8 v = *reinterpret_cast<const V8*>(g + k * 8);
#pragma unroll
    for (int i = 0; i < 8; i++) { const float x = b2f(v.v[i]); a += x * x; }
  }
  a = block_sum<512>(a, sh);
  if (threadIdx.x == 0) part[blockIdx.x] = a;
}
// out[0] = total norm, out[1] = clip coefficient min(max_norm / (norm + 1e-6), 1)
extern "C" __global__ void __launch_bounds__(1024) norm_final(const float* __restrict__ part, int n, float max_norm, float* __restrict__ out) {
  __shared__ float sh[33];
  float a = 0.f;
  for (int i = threadIdx.x; i < n; i += 1024) a += part[i];
  a = block_sum<1024>(a, sh);
  if (threadIdx.x == 0) {
    const float nrm = sqrtf(a);
    out[0] = nrm;
    out[1] = fminf(max_norm / (nrm + 1e-6f), 1.0f);
  }
}
// AdamW on flat bf16 buffers with FP32 math (same formula as torch's fused AdamW), gradient
// clipping coefficient applied to the gradient in FP32.
extern "C" __global__ void __launch_bounds__(256) adamw_flat(
    bf16* __restrict__ p, const bf16* __restrict__ g, bf16* __restrict__ m, bf16* __restrict__ v, long long n8,
    const float* __restrict__ coef, float lr, float beta1, float beta2, float eps, float wd,
    float step_size, float bc2_sqrt) {
  const float cc = coef[1];
  for (long long k = (long long)blockIdx.x * 256 + threadIdx.x; k < n8; k += (long long)gridDim.x * 256) {
    V8 pv = *reinterpret_cast<V8*>(p + k * 8);
    const V8 gv = *reinterpret_cast<const V8*>(g + k * 8);
    V8 mv = *reinterpret_cast<V8*>(m + k * 8);
    V8 vv = *reinterpret_cast<V8*>(v + k * 8);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float pf = b2f(pv.v[i]);
      const float gf = b2f(gv.v[i]) * cc;
      if (wd != 0.f) pf -= lr * wd * pf;
      const float mf = beta1 * b2f(mv.v[i]) + (1.f - beta1) * gf;
      const float vf = beta2 * b2f(vv.v[i]) + (1.f - beta2) * gf * gf;
      const float denom = (sqrtf(vf) / bc2_sqrt) + eps;
      pf -= step_size * mf / denom;
      pv.v[i] = f2b(pf); mv.v[i] = f2b(mf); vv.v[i] = f2b(vf);
    }
    *reinterpret_cast<V8*>(p + k * 8) = pv;
    *reinterpret_cast<V8*>(m + k * 8) = mv;
    *reinterpret_cast<V8*>(v + k * 8) = vv;
  }
}
// ---------------------------------------------------------------- row helpers (D = 2048)
// out[rows[r]] = src[r]   (out pre-zeroed; rows unique)
extern "C" __global__ void __launch_bounds__(256) rows_scatter(const bf16* __restrict__ src, const int* __restrict__ rows, bf16* __restrict__ out) {
  const int r = blockIdx.x;
  *reinterpret_cast<V8*>(out + (long long)rows[r] * 2048 + threadIdx.x * 8) =
      *reinterpret_cast<const V8*>(src + (long long)r * 2048 + threadIdx.x * 8);
}
// x[rows[r]] = bf16(x[rows[r]] + src[r])
extern "C" __global__ void __launch_bounds__(256) rows_add(bf16* __restrict__ x, const int* __restrict__ rows, const bf16* __restrict__ src) {
  const int r = blockIdx.x;
  bf16* xp = x + (long long)rows[r] * 2048 + threadIdx.x * 8;
  V8 a = *reinterpret_cast<V8*>(xp);
  const V8 b = *reinterpret_cast<const V8*>(src + (long long)r * 2048 + threadIdx.x * 8);
#pragma unroll
  for (int i = 0; i < 8; i++) a.v[i] = f2b(add(b2f(a.v[i]), b2f(b.v[i])));
  *reinterpret_cast<V8*>(xp) = a;
}
// ---------------------------------------------------------------- LayerNorm (vision), block (32, 4)
// Forward replicates PyTorch's vectorized_layer_norm_kernel (Welford, vec 4, warp shuffle then shared
// memory combine) on the FP32 values of the BF16 input, so outputs/mean/rstd are bitwise identical to
// autocast's FP32 layer_norm.  Optional fused residual: s = bf16(x + res) (written to sum_out).
struct WD { float mean, sigma2, count; };
DEV WD welford_online(float val, WD c) {
  const float delta = val - c.mean;
  const float new_count = c.count + 1.f;
  const float new_mean = c.mean + delta * (1.f / new_count);
  WD r; r.mean = new_mean; r.sigma2 = c.sigma2 + delta * (val - new_mean); r.count = new_count; return r;
}
DEV WD welford_combine(WD dataB, WD dataA) {
  const float delta = dataB.mean - dataA.mean;
  const float count = dataA.count + dataB.count;
  WD r;
  if (count > 0.f) {
    const float coef = 1.f / count;
    const float nA = dataA.count * coef;
    const float nB = dataB.count * coef;
    r.mean = nA * dataA.mean + nB * dataB.mean;
    r.sigma2 = dataA.sigma2 + dataB.sigma2 + delta * delta * dataA.count * nB;
  } else { r.mean = 0.f; r.sigma2 = 0.f; }
  r.count = count;
  return r;
}
template <int D>
DEV void ln_row_stats(const float* x, float* buf, float& mean_out, float& var_out) {
  WD wd; wd.mean = 0.f; wd.sigma2 = 0.f; wd.count = 0.f;
#pragma unroll
  for (int j = 0; j < D / 512; j++)
#pragma unroll
    for (int ii = 0; ii < 4; ii++) wd = welford_online(x[4 * j + ii], wd);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    WD b; b.mean = __shfl_down_sync(FULL, wd.mean, offset); b.sigma2 = __shfl_down_sync(FULL, wd.sigma2, offset);
    b.count = __shfl_down_sync(FULL, wd.count, offset);
    wd = welford_combine(wd, b);
  }
  float* meansig = buf; float* cnt = buf + 8;
  for (int offset = 2; offset > 0; offset /= 2) {
    if (threadIdx.x == 0 && threadIdx.y >= offset && threadIdx.y < 2 * offset) {
      const int y = threadIdx.y - offset; meansig[2 * y] = wd.mean; meansig[2 * y + 1] = wd.sigma2; cnt[y] = wd.count;
    }
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y < offset) {
      WD b; b.mean = meansig[2 * threadIdx.y]; b.sigma2 = meansig[2 * threadIdx.y + 1]; b.count = cnt[threadIdx.y];
      wd = welford_combine(wd, b);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 && threadIdx.y == 0) { meansig[0] = wd.mean; meansig[1] = wd.sigma2 / float(D); }
  __syncthreads();
  mean_out = meansig[0]; var_out = meansig[1];
}
template <int D>
DEV void ln_fwd_impl(const bf16* __restrict__ x, const bf16* __restrict__ res, bf16* __restrict__ sum_out,
                     const bf16* __restrict__ w, const bf16* __restrict__ b, bf16* __restrict__ y,
                     float* __restrict__ mean, float* __restrict__ rstd, float eps) {
  __shared__ float buf[16];
  constexpr int NV = D / 512;
  const long long rb = (long long)blockIdx.x * D;
  const int thrx = threadIdx.x + threadIdx.y * 32;
  float s[4 * NV];
#pragma unroll
  for (int j = 0; j < NV; j++) {
    const int base = (thrx + 128 * j) * 4;
    const V4 xv = *reinterpret_cast<const V4*>(x + rb + base);
    if (res != nullptr) {
      const V4 rv = *reinterpret_cast<const V4*>(res + rb + base);
      V4 sv;
#pragma unroll
      for (int i = 0; i < 4; i++) { sv.v[i] = f2b(add(b2f(xv.v[i]), b2f(rv.v[i]))); s[4 * j + i] = b2f(sv.v[i]); }
      if (sum_out != nullptr) *reinterpret_cast<V4*>(sum_out + rb + base) = sv;
    } else {
#pragma unroll
      for (int i = 0; i < 4; i++) s[4 * j + i] = b2f(xv.v[i]);
    }
  }
  float mu, var;
  ln_row_stats<D>(s, buf, mu, var);
  const float rs = rsqrtf(var + eps);
#pragma unroll
  for (int j = 0; j < NV; j++) {
    const int base = (thrx + 128 * j) * 4;
    const V4 gv = *reinterpret_cast<const V4*>(w + base);
    const V4 bv = *reinterpret_cast<const V4*>(b + base);
    V4 o;
#pragma unroll
    for (int i = 0; i < 4; i++) o.v[i] = f2b(b2f(gv.v[i]) * (rs * (s[4 * j + i] - mu)) + b2f(bv.v[i]));
    *reinterpret_cast<V4*>(y + rb + base) = o;
  }
  if (thrx == 0) { mean[blockIdx.x] = mu; rstd[blockIdx.x] = rs; }
}
extern "C" __global__ void __launch_bounds__(128) ln_fwd_1024(const bf16* x, const bf16* res, bf16* sum_out, const bf16* w,
    const bf16* b, bf16* y, float* mean, float* rstd, float eps) { ln_fwd_impl<1024>(x, res, sum_out, w, b, y, mean, rstd, eps); }
extern "C" __global__ void __launch_bounds__(128) ln_fwd_4096(const bf16* x, const bf16* res, bf16* sum_out, const bf16* w,
    const bf16* b, bf16* y, float* mean, float* rstd, float eps) { ln_fwd_impl<4096>(x, res, sum_out, w, b, y, mean, rstd, eps); }

// LayerNorm backward (FP32 math).  dx = bf16(bf16(dnorm) + dres) (or bf16(dnorm)); per-row partials for the
// weight (dy * xhat) and bias (dy) gradients, reduced once per update.
template <int D>
DEV void ln_bwd_impl(const bf16* __restrict__ dy, const bf16* __restrict__ s, const float* __restrict__ mean,
                     const float* __restrict__ rstd, const bf16* __restrict__ w, const bf16* __restrict__ dres,
                     bf16* __restrict__ dx, float* __restrict__ dwpart, float* __restrict__ dbpart) {
  __shared__ float red[2][4];
  constexpr int NV = D / 512;
  const long long rb = (long long)blockIdx.x * D;
  const int thrx = threadIdx.x + threadIdx.y * 32;
  const float mu = mean[blockIdx.x], rs = rstd[blockIdx.x];
  float g[4 * NV], xh[4 * NV];
  float s1 = 0.f, s2 = 0.f;
#pragma unroll
  for (int j = 0; j < NV; j++) {
    const int base = (thrx + 128 * j) * 4;
    const V4 dv = *reinterpret_cast<const V4*>(dy + rb + base);
    const V4 sv = *reinterpret_cast<const V4*>(s + rb + base);
    const V4 wv = *reinterpret_cast<const V4*>(w + base);
    float4 pw, pb;
    float* pwp = reinterpret_cast<float*>(&pw);
    float* pbp = reinterpret_cast<float*>(&pb);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int k = 4 * j + i;
      const float d = b2f(dv.v[i]);
      xh[k] = (b2f(sv.v[i]) - mu) * rs;
      g[k] = d * b2f(wv.v[i]);
      s1 += g[k];
      s2 += g[k] * xh[k];
      pwp[i] = d * xh[k];
      pbp[i] = d;
    }
    *reinterpret_cast<float4*>(dwpart + rb + base) = pw;
    *reinterpret_cast<float4*>(dbpart + rb + base) = pb;
  }
  s1 = warp_sum(s1);
  s2 = warp_sum(s2);
  if (threadIdx.x == 0) { red[0][threadIdx.y] = s1; red[1][threadIdx.y] = s2; }
  __syncthreads();
  s1 = (red[0][0] + red[0][1]) + (red[0][2] + red[0][3]);
  s2 = (red[1][0] + red[1][1]) + (red[1][2] + red[1][3]);
  const float m1 = s1 * (1.0f / D), m2 = s2 * (1.0f / D);
#pragma unroll
  for (int j = 0; j < NV; j++) {
    const int base = (thrx + 128 * j) * 4;
    V4 o;
    if (dres != nullptr) {
      const V4 rv = *reinterpret_cast<const V4*>(dres + rb + base);
#pragma unroll
      for (int i = 0; i < 4; i++) { const int k = 4 * j + i; o.v[i] = f2b(add(rbf(rs * (g[k] - m1 - xh[k] * m2)), b2f(rv.v[i]))); }
    } else {
#pragma unroll
      for (int i = 0; i < 4; i++) { const int k = 4 * j + i; o.v[i] = f2b(rs * (g[k] - m1 - xh[k] * m2)); }
    }
    *reinterpret_cast<V4*>(dx + rb + base) = o;
  }
}
extern "C" __global__ void __launch_bounds__(128) ln_bwd_1024(const bf16* dy, const bf16* s, const float* mean, const float* rstd,
    const bf16* w, const bf16* dres, bf16* dx, float* dwpart, float* dbpart) { ln_bwd_impl<1024>(dy, s, mean, rstd, w, dres, dx, dwpart, dbpart); }
extern "C" __global__ void __launch_bounds__(128) ln_bwd_4096(const bf16* dy, const bf16* s, const float* mean, const float* rstd,
    const bf16* w, const bf16* dres, bf16* dx, float* dwpart, float* dbpart) { ln_bwd_impl<4096>(dy, s, mean, rstd, w, dres, dx, dwpart, dbpart); }

// Patch-embedding operand packing: rows [C][S] (channel-major, S spatial positions) -> rows [S][8] (channel-last,
// channels zero-padded to 8).  With this layout a plain GEMM reproduces the convolution's reduction order.
extern "C" __global__ void __launch_bounds__(256) pe_pack(const bf16* __restrict__ src, bf16* __restrict__ dst, int nrows, int C, int S) {
  const long long idx = (long long)blockIdx.x * 256 + threadIdx.x;
  if (idx >= (long long)nrows * S) return;
  const long long row = idx / S;
  const int s = (int)(idx - row * S);
  V8 o;
#pragma unroll
  for (int c = 0; c < 8; c++) o.v[c] = c < C ? src[(row * C + c) * S + s] : f2b(0.f);
  *reinterpret_cast<V8*>(dst + idx * 8) = o;
}

// grad[col] = bf16((accumulate ? grad[col] : 0) + bf16(sum_i part[i, col])).  Block = 8 warps over 32
// columns; warp w sums rows w, w+8, ... sequentially, then the 8 partials are combined in fixed order.
extern "C" __global__ void __launch_bounds__(256) colsum_set(const float* __restrict__ part, int nparts, int D,
                                                            bf16* __restrict__ grad, int accumulate) {
  __shared__ float sh[8][33];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int col = blockIdx.x * 32 + lane;
  float a = 0.f;
  if (col < D)
    for (int i = wid; i < nparts; i += 8) a += part[(long long)i * D + col];
  sh[wid][lane] = a;
  __syncthreads();
  if (wid == 0 && col < D) {
    float t = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) t += sh[k][lane];
    grad[col] = accumulate ? f2b(add(b2f(grad[col]), rbf(t))) : f2b(t);
  }
}
'''

# kernel name -> argument type codes (p = pointer, i = int32, l = int64, f = float32)
_SIGS = {
    "rms_fwd": "ppppppfi",
    "rms_bwd": "pppppppi",
    "bias_grad": "piipi",
    "qk_fwd": "pppppppppif",
    "qk_bwd": "ppppppppppp" "p",
    "swiglu_fwd": "ppii",
    "swiglu_bwd": "pppii",
    "ce_fwd_bwd": "pppip",
    "embed_fwd": "ppppp",
    "embed_bwd": "ppppp",
    "posemb_fwd": "pppppi",
    "posemb_bwd": "pppppp",
    "vrope_fwd": "pppppi",
    "vrope_bwd": "pppppi",
    "rope_tab": "ppppil",
    "vrope_tab": "pppp",
    "sumsq_part": "plp",
    "norm_final": "pifp",
    "adamw_flat": "pppplpfffffff",
    "rows_scatter": "ppp",
    "ln_fwd_1024": "ppppppppf",
    "ln_fwd_4096": "ppppppppf",
    "ln_bwd_1024": "ppppppppp",
    "ln_bwd_4096": "ppppppppp",
    "colsum_set": "piipi",
    "pe_pack": "ppiii",
    "rows_add": "ppp",
}



def _find_lib(rel):
    for base in sys.path:
        cand = os.path.join(base, rel)
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(rel)


_FMT = {"p": "Q", "i": "i4x", "l": "q", "f": "f4x"}


_U = {}
_S = {}


def _u(v):
    c = _U.get(v)
    if c is None:
        c = _U[v] = ctypes.c_uint(v)
    return c


def _s(v):
    c = _S.get(v)
    if c is None:
        c = _S[v] = ctypes.c_void_p(v)
    return c


class _Kernel:
    """A loaded kernel.  Arguments are packed with one struct.pack_into call into a preallocated buffer
    (one 8-byte slot per argument) whose slot addresses form the cuLaunchKernel parameter array; launch
    dimensions are passed as cached ctypes objects (no per-call argument conversion)."""
    __slots__ = ("fn", "fmt", "buf", "argv", "launch")

    def __init__(self, fn, sig, launch):
        self.fn = fn
        self.fmt = "=" + "".join(_FMT[c] for c in sig)
        self.buf = ctypes.create_string_buffer(8 * len(sig))
        base = ctypes.addressof(self.buf)
        self.argv = (ctypes.c_void_p * len(sig))(*[base + 8 * i for i in range(len(sig))])
        self.launch = launch

    def __call__(self, grid, block, stream, *args, smem=0):
        struct.pack_into(self.fmt, self.buf, 0, *args)
        if type(grid) is tuple:
            gx, gy, gz = grid
        else:
            gx, gy, gz = grid, 1, 1
        if gx <= 0 or gy <= 0 or gz <= 0:  # empty problem (e.g. no supervised tokens): nothing to launch
            return
        if type(block) is tuple:
            bx, by = block
        else:
            bx, by = block, 1
        u = _u
        rc = self.launch(self.fn, u(gx), u(gy), u(gz), u(bx), u(by), u(1), u(smem), _s(stream), self.argv, None)
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed with code {rc}")


class Kernels:
    """Holds the compiled module; attribute access returns launchable kernels."""

    _lock = threading.Lock()
    _instance = None

    @classmethod
    def get(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self):
        torch.cuda.current_device()
        torch.empty(1, device="cuda")  # make sure the primary context is current
        nvrtc = ctypes.CDLL(_find_lib("nvidia/cuda_nvrtc/lib/libnvrtc.so.12"))
        cuda = ctypes.CDLL("libcuda.so.1")
        include = os.path.dirname(_find_lib("nvidia/cuda_runtime/include/cuda_bf16.h"))
        major, minor = torch.cuda.get_device_capability()
        prog = ctypes.c_void_p()
        src = _SRC.encode()
        if nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"fast_kernels.cu", 0, None, None) != 0:
            raise RuntimeError("nvrtcCreateProgram failed")
        opts = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"-default-device", b"--std=c++17",
                b"-I" + include.encode()]
        arr = (ctypes.c_char_p * len(opts))(*opts)
        rc = nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
        if rc != 0:
            size = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("NVRTC compilation failed:\n" + log.value.decode(errors="replace"))
        size = ctypes.c_size_t()
        if nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(size)) != 0:
            raise RuntimeError("nvrtcGetCUBINSize failed")
        cubin = ctypes.create_string_buffer(size.value)
        if nvrtc.nvrtcGetCUBIN(prog, cubin) != 0:
            raise RuntimeError("nvrtcGetCUBIN failed")
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        self._cubin = cubin  # keep alive
        mod = ctypes.c_void_p()
        rc = cuda.cuModuleLoadData(ctypes.byref(mod), cubin)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed with code {rc}")
        self._mod = mod
        launch = cuda.cuLaunchKernel
        launch.restype = ctypes.c_int
        for name, sig in _SIGS.items():
            fn = ctypes.c_void_p()
            rc = cuda.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode())
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed with code {rc}")
            setattr(self, name, _Kernel(fn, sig, launch))
