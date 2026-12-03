"""Bit-exact fused BF16 AdamW for the pinned single-GPU training recipe."""
import ctypes
from ctypes import POINTER, byref, c_char_p, c_float, c_int, c_int64, c_size_t, c_uint64, c_void_p
from types import MethodType

import torch


_NVRTC = "/opt/qwen-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12"
_CUDA = "/driver/libcuda.so.1"
_GROUP = 640


def _compile(source, name):
    nv = ctypes.CDLL(_NVRTC)
    cu = ctypes.CDLL(_CUDA)
    nv.nvrtcCreateProgram.argtypes = [POINTER(c_void_p), c_char_p, c_char_p, c_int, POINTER(c_char_p), POINTER(c_char_p)]
    nv.nvrtcCreateProgram.restype = c_int
    nv.nvrtcCompileProgram.argtypes = [c_void_p, c_int, POINTER(c_char_p)]
    nv.nvrtcCompileProgram.restype = c_int
    nv.nvrtcGetPTXSize.argtypes = [c_void_p, POINTER(c_size_t)]
    nv.nvrtcGetPTXSize.restype = c_int
    nv.nvrtcGetPTX.argtypes = [c_void_p, c_char_p]
    nv.nvrtcGetPTX.restype = c_int
    nv.nvrtcGetProgramLogSize.argtypes = [c_void_p, POINTER(c_size_t)]
    nv.nvrtcGetProgramLogSize.restype = c_int
    nv.nvrtcGetProgramLog.argtypes = [c_void_p, c_char_p]
    nv.nvrtcGetProgramLog.restype = c_int
    nv.nvrtcDestroyProgram.argtypes = [POINTER(c_void_p)]
    nv.nvrtcDestroyProgram.restype = c_int
    cu.cuModuleLoadDataEx.argtypes = [POINTER(c_void_p), c_void_p, c_int, POINTER(c_int), POINTER(c_void_p)]
    cu.cuModuleLoadDataEx.restype = c_int
    cu.cuModuleGetFunction.argtypes = [POINTER(c_void_p), c_void_p, c_char_p]
    cu.cuModuleGetFunction.restype = c_int
    cu.cuLaunchKernel.argtypes = [c_void_p, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_void_p, POINTER(c_void_p), POINTER(c_void_p)]
    cu.cuLaunchKernel.restype = c_int

    program = c_void_p()
    source_bytes = source.encode()
    if nv.nvrtcCreateProgram(byref(program), source_bytes, b"fused.cu", 0, None, None):
        raise RuntimeError("NVRTC program creation failed")
    options = [
        b"-arch=compute_89",
        b"-I/opt/qwen-packages/nvidia/cuda_runtime/include",
        b"--std=c++17",
        b"--fmad=false",
    ]
    option_array = (c_char_p * len(options))(*options)
    status = nv.nvrtcCompileProgram(program, len(options), option_array)
    if status:
        size = c_size_t()
        nv.nvrtcGetProgramLogSize(program, byref(size))
        log = ctypes.create_string_buffer(size.value)
        nv.nvrtcGetProgramLog(program, log)
        raise RuntimeError(log.value.decode())
    size = c_size_t()
    nv.nvrtcGetPTXSize(program, byref(size))
    ptx = ctypes.create_string_buffer(size.value)
    nv.nvrtcGetPTX(program, ptx)
    module = c_void_p()
    image = ctypes.create_string_buffer(ptx.raw)
    status = cu.cuModuleLoadDataEx(byref(module), ctypes.cast(image, c_void_p), 0, None, None)
    if status:
        raise RuntimeError(f"CUDA module load failed: {status}")
    function = c_void_p()
    status = cu.cuModuleGetFunction(byref(function), module, name.encode())
    if status:
        raise RuntimeError(f"CUDA function lookup failed: {status}")
    nv.nvrtcDestroyProgram(byref(program))
    return cu, function, module


_SOURCE = f"""
#include <cuda_bf16.h>
struct OptArgs {{
  unsigned long long p[{_GROUP}], g[{_GROUP}], m[{_GROUP}], v[{_GROUP}];
  long long off[{_GROUP + 1}];
  int nt;
}};

union BF16x8 {{
  uint4 u;
  __nv_bfloat16 h[8];
}};

__device__ __forceinline__ void adam_one(
    float gf, float mf, float vf, float pf, float beta2, float w1, float w2,
    float bc2sqrt, float eps, float step_size,
    __nv_bfloat16 &mnb, __nv_bfloat16 &vnb, __nv_bfloat16 &pnb) {{
  float mn = __fmaf_rn(gf - mf, w1, mf);
  mnb = __float2bfloat16_rn(mn);
  mf = __bfloat162float(mnb);
  float vn = __fmul_rn(vf, beta2);
  __nv_bfloat16 vnb0 = __float2bfloat16_rn(vn);
  vf = __bfloat162float(vnb0);
  float gg = __fmul_rn(gf, gf);
  vn = __fmaf_rn(gg, w2, vf);
  vnb = __float2bfloat16_rn(vn);
  vf = __bfloat162float(vnb);
  float den = __fsqrt_rn(vf);
  __nv_bfloat16 db = __float2bfloat16_rn(den);
  den = __bfloat162float(db);
  den = __fdiv_rn(den, bc2sqrt);
  db = __float2bfloat16_rn(den);
  den = __bfloat162float(db);
  den = __fadd_rn(den, eps);
  db = __float2bfloat16_rn(den);
  den = __bfloat162float(db);
  float pn = __fmaf_rn(__fdiv_rn(mf, den), step_size, pf);
  pnb = __float2bfloat16_rn(pn);
}}

extern "C" __global__ void fused_opt(
    const OptArgs *__restrict__ ap, const float *__restrict__ clip_ptr,
    float beta2, float w1, float w2, float bc2sqrt, float eps, float step_size) {{
  const OptArgs &a = *ap;
  const float clip = __bfloat162float(__float2bfloat16_rn(*clip_ptr));
  long long start = (long long)blockIdx.x * 65536;
  long long end = a.off[a.nt];
  if (start >= end) return;
  end = start + 65536 < end ? start + 65536 : end;
  while (start < end) {{
    int lo = 0, hi = a.nt;
    while (lo + 1 < hi) {{
      int mid = (lo + hi) >> 1;
      if (a.off[mid] <= start) lo = mid; else hi = mid;
    }}
    long long tend = a.off[lo + 1] < end ? a.off[lo + 1] : end;
    long long local = start - a.off[lo], n = tend - start;
    __nv_bfloat16 *pp = (__nv_bfloat16*)a.p[lo] + local;
    __nv_bfloat16 *mp = (__nv_bfloat16*)a.m[lo] + local;
    __nv_bfloat16 *vp = (__nv_bfloat16*)a.v[lo] + local;
    const __nv_bfloat16 *gp = (const __nv_bfloat16*)a.g[lo] + local;
    long long vec_end = (local & 7LL) == 0 ? (n & ~7LL) : 0;
    for (long long j = (long long)threadIdx.x * 8; j < vec_end; j += (long long)blockDim.x * 8) {{
      BF16x8 pv, mv, vv, gv;
      pv.u = *reinterpret_cast<const uint4*>(pp + j);
      mv.u = *reinterpret_cast<const uint4*>(mp + j);
      vv.u = *reinterpret_cast<const uint4*>(vp + j);
      gv.u = *reinterpret_cast<const uint4*>(gp + j);
      BF16x8 mn, vn, pn;
#pragma unroll
      for (int i = 0; i < 8; ++i) {{
        float gf = __bfloat162float(gv.h[i]);
        gf = __bfloat162float(__float2bfloat16_rn(__fmul_rn(gf, clip)));
        adam_one(gf, __bfloat162float(mv.h[i]), __bfloat162float(vv.h[i]),
                 __bfloat162float(pv.h[i]), beta2, w1, w2, bc2sqrt, eps, step_size,
                 mn.h[i], vn.h[i], pn.h[i]);
      }}
      *reinterpret_cast<uint4*>(mp + j) = mn.u;
      *reinterpret_cast<uint4*>(vp + j) = vn.u;
      *reinterpret_cast<uint4*>(pp + j) = pn.u;
    }}
    for (long long j = vec_end + threadIdx.x; j < n; j += blockDim.x) {{
      float gf = __bfloat162float(gp[j]);
      gf = __bfloat162float(__float2bfloat16_rn(__fmul_rn(gf, clip)));
      __nv_bfloat16 mn, vn, pn;
      adam_one(gf, __bfloat162float(mp[j]), __bfloat162float(vp[j]),
               __bfloat162float(pp[j]), beta2, w1, w2, bc2sqrt, eps, step_size,
               mn, vn, pn);
      mp[j] = mn;
      vp[j] = vn;
      pp[j] = pn;
    }}
    start = tend;
  }}
}}
"""


class _Args(ctypes.Structure):
    _fields_ = [
        ("p", c_uint64 * _GROUP),
        ("g", c_uint64 * _GROUP),
        ("m", c_uint64 * _GROUP),
        ("v", c_uint64 * _GROUP),
        ("off", c_int64 * (_GROUP + 1)),
        ("nt", c_int),
    ]


class _FusedAdamW:
    def __init__(self):
        self.cu, self.function, self.module = _compile(_SOURCE, "fused_opt")

    def make_args(self, records):
        if len(records) > _GROUP:
            raise RuntimeError("Fused AdamW plan is too large")
        args = _Args()
        total = 0
        for i, tensors in enumerate(records):
            p, g, m, v = tensors
            if not (p.is_contiguous() and g.is_contiguous() and m.is_contiguous() and v.is_contiguous()):
                raise RuntimeError("Fused AdamW requires contiguous BF16 tensors")
            args.p[i] = p.data_ptr()
            args.g[i] = g.data_ptr()
            args.m[i] = m.data_ptr()
            args.v[i] = v.data_ptr()
            total += p.numel()
            args.off[i + 1] = total
        args.nt = len(records)
        raw = bytes(args)
        host = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        return host.cuda(), total

    def launch(self, args, total, values, clip):
        grid = (total + 65535) // 65536
        storage = [c_void_p(args.data_ptr()), c_void_p(clip.data_ptr())]
        storage.extend(c_float(value) for value in values)
        pointers = (c_void_p * len(storage))(
            *(c_void_p(ctypes.addressof(value)) for value in storage)
        )
        stream = c_void_p(torch.cuda.current_stream().cuda_stream)
        status = self.cu.cuLaunchKernel(
            self.function, grid, 1, 1, 512, 1, 1, 0, stream, pointers, None
        )
        if status:
            raise RuntimeError(f"Fused AdamW launch failed: {status}")


_KERNEL = None


def _make_plan(optimizer, kernel):
    groups = []
    hyper = None
    step_tensors = []
    for group in optimizer.param_groups:
        params, grads, moments, variances, max_vars, steps = [], [], [], [], [], []
        has_complex = optimizer._init_group(
            group, params, grads, group["amsgrad"], moments, variances, max_vars, steps
        )
        if has_complex or not all(
            p.dtype == torch.bfloat16 and g.dtype == torch.bfloat16
            for p, g in zip(params, grads)
        ):
            raise RuntimeError("Fused AdamW expects real BF16 parameters and gradients")
        current = (group["betas"], group["lr"], group["eps"], group["weight_decay"])
        if hyper is None:
            hyper = current
        elif current != hyper:
            raise RuntimeError("Fused AdamW expects one shared hyperparameter set")
        groups.append((group, params, grads, moments, variances, steps))
        step_tensors.extend(steps)
    if not step_tensors:
        return None
    if any(step.is_cuda for step in step_tensors):
        raise RuntimeError("Fused AdamW expects host step counters")
    records = []
    for _, params, _, moments, variances, _ in groups:
        records.extend(zip(params, moments, variances))
    total = sum(param.numel() for param, _, _ in records)
    return {
        "records": records,
        "steps": step_tensors,
        "hyper": hyper,
        "total": total,
    }


def _fused_adamw_step(self, closure=None):
    global _KERNEL
    if closure is not None:
        raise RuntimeError("Closure is not supported for fused AdamW")
    supported = all(
        not group["amsgrad"]
        and not group["maximize"]
        and not group["capturable"]
        and not group["differentiable"]
        and group["weight_decay"] == 0.0
        and group["foreach"] in (None, True)
        and not group["fused"]
        for group in self.param_groups
    )
    if not supported:
        return self._standard_step(closure)
    if _KERNEL is None:
        _KERNEL = _FusedAdamW()
    plan = self._fast_plan
    if plan is None:
        plan = _make_plan(self, _KERNEL)
        self._fast_plan = plan
    if plan is not None:
        records = plan["records"]
        grads = [param.grad for param, _, _ in records]
        if any(grad is None for grad in grads):
            raise RuntimeError("Fused AdamW requires gradients for every planned parameter")
        hyper = None
        for group in self.param_groups:
            current = (group["betas"], group["lr"], group["eps"], group["weight_decay"])
            if hyper is None:
                hyper = current
            elif current != hyper:
                raise RuntimeError("Fused AdamW expects one shared hyperparameter set")
        torch._foreach_add_(plan["steps"], 1)
        step_value = plan["steps"][0].item()
        beta1, beta2 = hyper[0]
        bias_correction1 = 1 - beta1 ** step_value
        bias_correction2 = 1 - beta2 ** step_value
        values = (
            beta2,
            1 - beta1,
            1 - beta2,
            bias_correction2 ** 0.5,
            hyper[2],
            (hyper[1] / bias_correction1) * -1,
        )
        args, total = _KERNEL.make_args([
            (param, grad, moment, variance)
            for (param, moment, variance), grad in zip(records, grads)
        ])
        if total != plan["total"]:
            raise RuntimeError("Fused AdamW plan size changed")
        clip = getattr(self, "_fast_clip", None)
        if clip is None:
            clip = torch.ones((), dtype=torch.float32, device="cuda")
            self._fast_clip = clip
        _KERNEL.launch(args, total, values, clip)


def enable_fused_adamw(optimizer):
    from torch.optim import AdamW

    while hasattr(optimizer, "optimizer") and optimizer.optimizer is not optimizer:
        optimizer = optimizer.optimizer
    if not isinstance(optimizer, AdamW) or hasattr(optimizer, "_standard_step"):
        return optimizer
    optimizer._standard_step = optimizer.step
    optimizer._fast_plan = None
    optimizer._fast_clip = None
    optimizer.step = MethodType(_fused_adamw_step, optimizer)
    return optimizer


def enable_fused_clip(optimizer, accelerator):
    from torch.nn.utils.clip_grad import _get_total_norm

    @torch.no_grad()
    def clip_norm_only(parameters, max_norm, norm_type=2):
        grads = [parameter.grad for parameter in parameters if parameter.grad is not None]
        total_norm = _get_total_norm(grads, norm_type)
        optimizer._fast_clip = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0).float()
        return total_norm

    accelerator.clip_grad_norm_ = clip_norm_only
