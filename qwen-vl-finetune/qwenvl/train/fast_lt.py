"""cuBLASLt GEMMs with fixed, pre-tuned configurations for the language-model input-gradient GEMMs.

out[T, N] = A[T, K] @ W[K, N] for the four decoder-layer weight shapes, where T (tokens of the
micro-batch) is small and the default heuristics leave many SMs idle.  The configuration (algorithm 21,
64x64 tiles, 32x6 stages, split-K count from a table indexed by T in 16-row buckets) was measured
offline on the target GPU (NVIDIA L20).  Split-K partial sums are reduced in FP32 workspace (one
rounding, deterministic).  Anything not covered - other GPUs, other shapes, T outside the table, or a
configuration rejected by cublasLtMatmulAlgoCheck - goes through torch.mm.
"""
import ctypes
import os
import sys

import torch

# (N, K) -> per 16-row bucket of T starting at T = 96: (split_k, cta_swizzle) or None (= torch.mm)
_TABLE = {
    (6144, 2048): [(3, 0), (3, 0), (2, 0), (3, 0), (3, 0), None, (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0)],  # down
    (2048, 12288): [(4, 0), (4, 0), (8, 0), (8, 0), (8, 0), (8, 0), (2, 0), (2, 0), (2, 0), (2, 0), (4, 0), (4, 0), (4, 0), (4, 0), (8, 0), (8, 0), (8, 0), None, (2, 0), (2, 0), (2, 0), (2, 0), None, None, None, None],  # gu
    (2048, 2048): [None, None, (4, 0), (4, 0), (4, 1), (4, 0), (2, 0), (2, 0), (2, 0), (2, 0), None, None, None, None, (3, 0), (3, 0), (3, 0), (3, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0)],  # o
    (2048, 4096): [(4, 0), (4, 0), (8, 0), (8, 0), (8, 0), (4, 0), (2, 0), (2, 0), (2, 0), (2, 0), None, None, None, None, (3, 0), (3, 0), (3, 0), (3, 0), (2, 0), (2, 0), (2, 0), (2, 0), (1, 0), (1, 0), (1, 0), (1, 0)],  # qkv
}
# Output-embedding (logits) GEMM of the forward pass, logits[R, V] = h[R, 2048] @ E[V, 2048]^T: per R = 2..512
# the index of a configuration (algorithm 21, no split-K) whose result was verified bitwise identical to
# torch.mm for that R on the target GPU (it uses the same MMA instruction and the same order of the
# reduction over the 2048-wide dimension) and at least 3% faster, or '.' for torch.mm.
_HEAD_CFGS = ((21, 15, 12, 0), (21, 15, 12, 1), (21, 15, 12, 2), (21, 17, 12, 1), (21, 18, 12, 1))  # (algo, tile, stages, swizzle)
_HEAD_TABLE = (
    '...............0202210222303333333333333333333333333333333333330'
    '0011122101002210111111000221201100022001121002111100101212122220'
    '2122111122112111222121221212111111000110211111111012221100211111'
    '1101.11001.01101.011201.1111011011.20111011.22111001110211110011'
    '0110011100011000111000011000011111000001111110000000001111111111'
    '0000000101010100010000000010100000000000000000000000000000000001'
    '0000000000000000000000000000000000000000000000000000000000000000'
    '..00..00.00.00.00..0..0.00..0.00.0000.00.0.00000000.0.00000000.'
)
_HEAD_R0, _HEAD_K, _HEAD_V = 2, 2048, 151936

# Patch embedding as a GEMM: out[P, 1024] = Xp[P, 4096] @ Wp[1024, 4096]^T on channel-last, channel-padded
# operands (see FastQwen3VL._patch_embed).  This configuration (algorithm 21, 64x64 tiles, 32x6 stages, no
# split-K) was verified bitwise identical to the cuDNN convolution (plus the separate bias add) for every
# P = 16..2048 in steps of 4, with and without deterministic algorithms.
_PE_CFG = (21, 15, 12, 0)
_PE_NK = (1024, 4096)
_PE_P_RANGE = (16, 2048)

# Forward GEMMs out[M, N] = X[M, K] @ W[N, K]^T of the language model, per (N, K): (first M, per-M configuration
# index or '.', configurations (algo, tile, stages, split-K, reduction scheme, swizzle)).  Every entry was
# verified bitwise identical to torch.mm for that M on the target GPU (same split of the reduction dimension and
# the same reduction of the partial sums as the kernel torch.mm selects) and at least 3% faster.
_FWD_TABLES = {
    (2048, 6144): (64, (  # down projection
        '.fffffeffeefefffeeffffeeefefefefffefffefffefefefffffeeeffefeffff'
        'efefefffffefefeeefefffefefeefffffffeefeeeeffeffffeefefeffffefffe'
        'fffeffffefefeeffefeefeeffeefefeffeffeffeeffefeefffffefefffefffff'
        'e...............................................................'
        '................................................................'
        '................................................................'
        '................................................................'
        '.'
    ), {"e": (21, 15, 12, 5, 4, 0), "f": (21, 15, 12, 5, 4, 1)}),
    (6144, 2048): (64, (  # gate and up projections (outputs are the two halves of the fused [M, 12288] buffer)
        'a111110101001110111111111101101110100100011100000111010000101001'
        '0...............................................................'
        '...................01001011101110010101011110111101110100.......'
        '.101111100101111101100100111110110100000001100000111011110010000'
        '1101100011111000111011100100110110100111011101001011001101111111'
        '1...............................................................'
        '................................................................'
        '.'
    ), {'0': (21, 15, 12, 1, 0, 0), '1': (21, 15, 12, 1, 0, 1), 'a': (21, 18, 15, 1, 0, 0)}),
}

# Vision-tower forward GEMMs with the bias added in the epilogue, out[M, N] = X[M, K] @ W[N, K]^T + b (what
# torch.addmm does for these shapes): per (N, K): (first M, step, per-M configuration key or '.').  Every entry
# was verified bitwise identical to torch.addmm for that M on the target GPU, with and without the
# CUBLAS_WORKSPACE_CONFIG used for deterministic runs, and is at least 3% faster.  (In-place split-K
# reductions are not used: their results were not reproducible.)
_VIS_TABLES = {
    (3072, 1024): (16, 4, '8888899888888.........5....................2.1010000111010001'),  # v_qkv
    (1024, 1024): (16, 4, '9888888888888898010000111011101011108898888899889888898889888'),  # v_proj
    (4096, 1024): (16, 4, '8888988888998..4...4.4.......10010001001110111111001101011101'),  # v_fc1
    (4096, 4096): (4, 1, '.............................8898888889898899888888888981....'),  # m_fc1
}
_VIS_CFGS = {  # key -> (algo, tile, stages, split-K, reduction scheme, swizzle)
    '0': (21, 15, 12, 1, 0, 0),
    '1': (21, 15, 12, 1, 0, 1),
    '2': (21, 18, 12, 1, 0, 0),
    '4': (21, 18, 15, 1, 0, 0),
    '5': (21, 18, 15, 1, 0, 1),
    '8': (6, 15, 17, 1, 0, 0),
    '9': (6, 15, 17, 1, 0, 1),
}

# Weight-gradient GEMMs G[N, K] (+)= dY[T, N]^T @ X[T, K] over all tokens of the window: (N, K) ->
# (algorithm, tile, stages).  No split-K: one FP32 accumulation over T and one rounding, like torch.mm.
_WG_TABLE = {
    (2048, 6144): (5, 20, 7),      # down projection: 128x128 tiles (the default heuristic picks a slower kernel)
}
_WG_T_RANGE = (256, 4096)

_T0, _TB = 96, 16
_TILE_64x64, _STAGES_32x6, _ALGO = 15, 12, 21
_BF16, _F32, _COMPUTE_32F = 14, 0, 68


class _Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _Heur(ctypes.Structure):
    _fields_ = [("algo", _Algo), ("workspaceSize", ctypes.c_size_t), ("state", ctypes.c_int),
                ("wavesCount", ctypes.c_float), ("reserved", ctypes.c_int * 4)]


def _find_lib(rel):
    for base in sys.path:
        cand = os.path.join(base, rel)
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(rel)


class LtGemm:
    def __init__(self, device):
        self.enabled = False
        self.cache = {}
        self.ws = {}
        try:
            if torch.cuda.get_device_name(device) != "NVIDIA L20":
                return
            lib = ctypes.CDLL(_find_lib("nvidia/cublas/lib/libcublasLt.so.12"))
            h = ctypes.c_void_p()
            if lib.cublasLtCreate(ctypes.byref(h)) != 0:
                return
            desc = ctypes.c_void_p()
            if lib.cublasLtMatmulDescCreate(ctypes.byref(desc), _COMPUTE_32F, _F32) != 0:
                return
            base = _Algo()
            if lib.cublasLtMatmulAlgoInit(h, _COMPUTE_32F, _F32, _BF16, _BF16, _BF16, _BF16, _ALGO, ctypes.byref(base)) != 0:
                return
        except Exception:
            return
        self.lib, self.h, self.desc, self.base = lib, h, desc, base
        self._bdesc = {}
        self.alpha, self.beta = ctypes.c_float(1.0), ctypes.c_float(0.0)
        desc_wg = ctypes.c_void_p()
        op_tb = ctypes.c_int(1)
        if (lib.cublasLtMatmulDescCreate(ctypes.byref(desc_wg), _COMPUTE_32F, _F32) != 0 or
                lib.cublasLtMatmulDescSetAttribute(desc_wg, 4, ctypes.byref(op_tb), ctypes.sizeof(op_tb)) != 0):
            desc_wg = None
        self.desc_wg = desc_wg
        desc_ta = ctypes.c_void_p()
        op_t = ctypes.c_int(1)
        if (lib.cublasLtMatmulDescCreate(ctypes.byref(desc_ta), _COMPUTE_32F, _F32) != 0 or
                lib.cublasLtMatmulDescSetAttribute(desc_ta, 3, ctypes.byref(op_t), ctypes.sizeof(op_t)) != 0):
            desc_ta = None
        self.desc_ta = desc_ta
        self.enabled = True

    def _layout(self, rows, cols, ld):
        l = ctypes.c_void_p()
        if self.lib.cublasLtMatrixLayoutCreate(ctypes.byref(l), _BF16, ctypes.c_uint64(rows), ctypes.c_uint64(cols),
                                               ctypes.c_int64(ld)) != 0:
            raise RuntimeError("cublasLtMatrixLayoutCreate failed")
        return l

    def _build(self, N, K, T, lda, ldo):
        row = _TABLE.get((N, K))
        b = (T - _T0) // _TB
        if row is None or T < _T0 or b >= len(row) or row[b] is None:
            return None
        sk, swz = row[b]
        lib = self.lib
        algo = _Algo()
        ctypes.memmove(ctypes.byref(algo), ctypes.byref(self.base), ctypes.sizeof(_Algo))
        for attr, val, ct in ((1, _TILE_64x64, ctypes.c_uint32), (6, _STAGES_32x6, ctypes.c_uint32), (2, sk, ctypes.c_int),
                              (3, 2 if sk > 1 else 0, ctypes.c_uint32), (4, swz, ctypes.c_uint32), (5, 0, ctypes.c_int)):
            v = ct(val)
            if lib.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(algo), attr, ctypes.byref(v), ctypes.sizeof(v)) != 0:
                return None
        # column-major view: out^T (N x T, ld ldo) = W^T (N x K, ld N) @ A^T (K x T, ld lda)
        La, Lb, Lc = self._layout(N, K, N), self._layout(K, T, lda), self._layout(N, T, ldo)
        res = _Heur()
        if lib.cublasLtMatmulAlgoCheck(self.h, self.desc, La, Lb, Lc, Lc, ctypes.byref(algo), ctypes.byref(res)) != 0:
            return None
        return (algo, La, Lb, Lc, int(res.workspaceSize))

    def _build_head(self, R, ldx, ldo):
        k = R - _HEAD_R0
        if self.desc_ta is None or not (0 <= k < len(_HEAD_TABLE)) or _HEAD_TABLE[k] == ".":
            return None
        algo_id, tile, stages, swz = _HEAD_CFGS[int(_HEAD_TABLE[k])]
        lib = self.lib
        algo = _Algo()
        if lib.cublasLtMatmulAlgoInit(self.h, _COMPUTE_32F, _F32, _BF16, _BF16, _BF16, _BF16, algo_id, ctypes.byref(algo)) != 0:
            return None
        for attr, val, ct in ((1, tile, ctypes.c_uint32), (6, stages, ctypes.c_uint32), (2, 1, ctypes.c_int),
                              (3, 0, ctypes.c_uint32), (4, swz, ctypes.c_uint32), (5, 0, ctypes.c_int)):
            v = ct(val)
            if lib.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(algo), attr, ctypes.byref(v), ctypes.sizeof(v)) != 0:
                return None
        # column-major: logits^T (V x R, ld ldo) = op_T(E^T view: K x V, ld K) @ h^T (K x R, ld ldx)
        La, Lb, Lc = self._layout(_HEAD_K, _HEAD_V, _HEAD_K), self._layout(_HEAD_K, R, ldx), self._layout(_HEAD_V, R, ldo)
        res = _Heur()
        if lib.cublasLtMatmulAlgoCheck(self.h, self.desc_ta, La, Lb, Lc, Lc, ctypes.byref(algo), ctypes.byref(res)) != 0:
            return None
        return (algo, La, Lb, Lc, int(res.workspaceSize))

    def _build_pe(self, P):
        N, Kp = _PE_NK
        if self.desc_ta is None or not (_PE_P_RANGE[0] <= P <= _PE_P_RANGE[1]) or P % 4:
            return None
        algo_id, tile, stages, swz = _PE_CFG
        lib = self.lib
        algo = _Algo()
        if lib.cublasLtMatmulAlgoInit(self.h, _COMPUTE_32F, _F32, _BF16, _BF16, _BF16, _BF16, algo_id, ctypes.byref(algo)) != 0:
            return None
        for attr, val, ct in ((1, tile, ctypes.c_uint32), (6, stages, ctypes.c_uint32), (2, 1, ctypes.c_int),
                              (3, 0, ctypes.c_uint32), (4, swz, ctypes.c_uint32), (5, 0, ctypes.c_int)):
            v = ct(val)
            if lib.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(algo), attr, ctypes.byref(v), ctypes.sizeof(v)) != 0:
                return None
        La, Lb, Lc = self._layout(Kp, N, Kp), self._layout(Kp, P, Kp), self._layout(N, P, N)
        res = _Heur()
        if lib.cublasLtMatmulAlgoCheck(self.h, self.desc_ta, La, Lb, Lc, Lc, ctypes.byref(algo), ctypes.byref(res)) != 0:
            return None
        return (algo, La, Lb, Lc, int(res.workspaceSize))

    def pe_gemm(self, Xp, Wp, out, stream):
        """out = Xp @ Wp^T with the verified configuration; returns False (nothing launched) if not applicable."""
        P = Xp.shape[0]
        if not (self.enabled and tuple(Wp.shape) == _PE_NK and Wp.is_contiguous() and Xp.is_contiguous()
                and Xp.shape[1] == _PE_NK[1] and out.is_contiguous() and tuple(out.shape) == (P, _PE_NK[0])):
            return False
        key = ("pe", P)
        ent = self.cache.get(key, 0)
        if ent == 0:
            ent = self.cache[key] = self._build_pe(P)
        if ent is None:
            return False
        algo, La, Lb, Lc, wsz = ent
        ws = self._workspace(stream, wsz)
        rc = self.lib.cublasLtMatmul(self.h, self.desc_ta, ctypes.byref(self.alpha), ctypes.c_void_p(Wp.data_ptr()), La,
                                     ctypes.c_void_p(Xp.data_ptr()), Lb, ctypes.byref(self.beta),
                                     ctypes.c_void_p(out.data_ptr()), Lc, ctypes.c_void_p(out.data_ptr()), Lc,
                                     ctypes.byref(algo), ctypes.c_void_p(ws.data_ptr()), ctypes.c_size_t(wsz),
                                     ctypes.c_void_p(stream))
        if rc != 0:
            self.cache[key] = None
            return False
        return True

    def _build_fwd(self, N, K, M, ldx, ldo):
        tab = _FWD_TABLES.get((N, K))
        if tab is None or self.desc_ta is None:
            return None
        m0, row, cfgs = tab
        k = M - m0
        if not (0 <= k < len(row)) or row[k] == ".":
            return None
        algo_id, tile, stages, sk, red, swz = cfgs[row[k]]
        lib = self.lib
        algo = _Algo()
        if lib.cublasLtMatmulAlgoInit(self.h, _COMPUTE_32F, _F32, _BF16, _BF16, _BF16, _BF16, algo_id, ctypes.byref(algo)) != 0:
            return None
        for attr, val, ct in ((1, tile, ctypes.c_uint32), (6, stages, ctypes.c_uint32), (2, sk, ctypes.c_int),
                              (3, red, ctypes.c_uint32), (4, swz, ctypes.c_uint32), (5, 0, ctypes.c_int)):
            v = ct(val)
            if lib.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(algo), attr, ctypes.byref(v), ctypes.sizeof(v)) != 0:
                return None
        # column-major: out^T (N x M, ld ldo) = op_T(W^T view: K x N, ld K) @ X^T (K x M, ld ldx)
        La, Lb, Lc = self._layout(K, N, K), self._layout(K, M, ldx), self._layout(N, M, ldo)
        res = _Heur()
        if lib.cublasLtMatmulAlgoCheck(self.h, self.desc_ta, La, Lb, Lc, Lc, ctypes.byref(algo), ctypes.byref(res)) != 0:
            return None
        return (algo, La, Lb, Lc, int(res.workspaceSize))

    def fwd(self, X, W, out, stream):
        """out = X @ W^T, bitwise identical to torch.mm(X, W.t(), out=out) (table entries verified per M)."""
        M, K = X.shape
        N = W.shape[0]
        if (self.enabled and (N, K) in _FWD_TABLES and W.is_contiguous() and tuple(W.shape) == (N, K)
                and X.stride(1) == 1 and out.stride(1) == 1 and tuple(out.shape) == (M, N)):
            key = ("fwd", N, K, M, X.stride(0), out.stride(0))
            ent = self.cache.get(key, 0)
            if ent == 0:
                ent = self.cache[key] = self._build_fwd(N, K, M, X.stride(0), out.stride(0))
            if ent is not None:
                algo, La, Lb, Lc, wsz = ent
                ws = self._workspace(stream, wsz)
                rc = self.lib.cublasLtMatmul(self.h, self.desc_ta, ctypes.byref(self.alpha), ctypes.c_void_p(W.data_ptr()), La,
                                             ctypes.c_void_p(X.data_ptr()), Lb, ctypes.byref(self.beta),
                                             ctypes.c_void_p(out.data_ptr()), Lc, ctypes.c_void_p(out.data_ptr()), Lc,
                                             ctypes.byref(algo), ctypes.c_void_p(ws.data_ptr()), ctypes.c_size_t(wsz),
                                             ctypes.c_void_p(stream))
                if rc == 0:
                    return
                self.cache[key] = None
        torch.mm(X, W.t(), out=out)

    def _bias_desc(self, bias_ptr):
        d = self._bdesc.get(bias_ptr)
        if d is None:
            d = ctypes.c_void_p()
            lib = self.lib
            ok = lib.cublasLtMatmulDescCreate(ctypes.byref(d), _COMPUTE_32F, _F32) == 0
            for attr, val in ((3, ctypes.c_int(1)), (7, ctypes.c_uint32(4)), (8, ctypes.c_void_p(bias_ptr)), (26, ctypes.c_int(_BF16))):
                ok = ok and lib.cublasLtMatmulDescSetAttribute(d, attr, ctypes.byref(val), ctypes.sizeof(val)) == 0
            d = d if ok else None      # attributes: transa = T, epilogue = bias, bias pointer, bias type bf16
            self._bdesc[bias_ptr] = d
        return d

    def _build_fb(self, N, K, M, ldx, ldo, bias_ptr):
        tab = _VIS_TABLES.get((N, K))
        if tab is None:
            return None
        m0, step, row = tab
        if M < m0 or (M - m0) % step or (M - m0) // step >= len(row) or row[(M - m0) // step] == ".":
            return None
        desc = self._bias_desc(bias_ptr)
        if desc is None:
            return None
        algo_id, tile, stages, sk, red, swz = _VIS_CFGS[row[(M - m0) // step]]
        lib = self.lib
        algo = _Algo()
        if lib.cublasLtMatmulAlgoInit(self.h, _COMPUTE_32F, _F32, _BF16, _BF16, _BF16, _BF16, algo_id, ctypes.byref(algo)) != 0:
            return None
        for attr, val, ct in ((1, tile, ctypes.c_uint32), (6, stages, ctypes.c_uint32), (2, sk, ctypes.c_int),
                              (3, red, ctypes.c_uint32), (4, swz, ctypes.c_uint32), (5, 0, ctypes.c_int)):
            v = ct(val)
            if lib.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(algo), attr, ctypes.byref(v), ctypes.sizeof(v)) != 0:
                return None
        La, Lb, Lc = self._layout(K, N, K), self._layout(K, M, ldx), self._layout(N, M, ldo)
        res = _Heur()
        if lib.cublasLtMatmulAlgoCheck(self.h, desc, La, Lb, Lc, Lc, ctypes.byref(algo), ctypes.byref(res)) != 0:
            return None
        return (desc, algo, La, Lb, Lc, int(res.workspaceSize))

    def fwd_bias(self, X, W, b, out, stream):
        """out = X @ W^T + b, bitwise identical to torch.addmm(b, X, W.t(), out=out) (table entries verified per M)."""
        M, K = X.shape
        N = W.shape[0]
        if (self.enabled and (N, K) in _VIS_TABLES and W.is_contiguous() and tuple(W.shape) == (N, K) and b.is_contiguous()
                and tuple(b.shape) == (N,) and X.stride(1) == 1 and out.stride(1) == 1 and tuple(out.shape) == (M, N)):
            key = ("fb", N, K, M, X.stride(0), out.stride(0), b.data_ptr())
            ent = self.cache.get(key, 0)
            if ent == 0:
                ent = self.cache[key] = self._build_fb(N, K, M, X.stride(0), out.stride(0), b.data_ptr())
            if ent is not None:
                desc, algo, La, Lb, Lc, wsz = ent
                ws = self._workspace(stream, wsz)
                rc = self.lib.cublasLtMatmul(self.h, desc, ctypes.byref(self.alpha), ctypes.c_void_p(W.data_ptr()), La,
                                             ctypes.c_void_p(X.data_ptr()), Lb, ctypes.byref(self.beta),
                                             ctypes.c_void_p(out.data_ptr()), Lc, ctypes.c_void_p(out.data_ptr()), Lc,
                                             ctypes.byref(algo), ctypes.c_void_p(ws.data_ptr()), ctypes.c_size_t(wsz),
                                             ctypes.c_void_p(stream))
                if rc == 0:
                    return
                self.cache[key] = None
        torch.addmm(b, X, W.t(), out=out)

    _JOINT_CFG = (21, 15, 12, 1, 0, 0)      # non-split-K, 64x64 tiles: rows independent of M

    def fwd_bias_joint(self, X, W, b, out, stream):
        """out = X @ W^T + b for rows of several images at once, with every row bitwise identical to what
        fwd_bias gives for that image alone: verified table entries (non-split-K) up to their range, a fixed
        non-split-K configuration beyond it."""
        M, K = X.shape
        N = W.shape[0]
        tab = _VIS_TABLES.get((N, K))
        if tab is not None:
            m0, step, row = tab
            k = (M - m0) // step if M >= m0 and (M - m0) % step == 0 else -1
            if 0 <= k < len(row) and row[k] != "." and _VIS_CFGS[row[k]][3] == 1:
                self.fwd_bias(X, W, b, out, stream)
                return True
        if not (self.enabled and W.is_contiguous() and tuple(W.shape) == (N, K) and b.is_contiguous() and tuple(b.shape) == (N,)
                and X.stride(1) == 1 and out.stride(1) == 1 and tuple(out.shape) == (M, N)):
            return False
        key = ("fbj", N, K, M, X.stride(0), out.stride(0), b.data_ptr())
        ent = self.cache.get(key, 0)
        if ent == 0:
            ent = self.cache[key] = self._build_cfg(self._bias_desc(b.data_ptr()), N, K, M, X.stride(0), out.stride(0), self._JOINT_CFG)
        if ent is None:
            return False
        desc, algo, La, Lb, Lc, wsz = ent
        ws = self._workspace(stream, wsz)
        rc = self.lib.cublasLtMatmul(self.h, desc, ctypes.byref(self.alpha), ctypes.c_void_p(W.data_ptr()), La,
                                     ctypes.c_void_p(X.data_ptr()), Lb, ctypes.byref(self.beta),
                                     ctypes.c_void_p(out.data_ptr()), Lc, ctypes.c_void_p(out.data_ptr()), Lc,
                                     ctypes.byref(algo), ctypes.c_void_p(ws.data_ptr()), ctypes.c_size_t(wsz),
                                     ctypes.c_void_p(stream))
        if rc != 0:
            self.cache[key] = None
            return False
        return True

    def _build_cfg(self, desc, N, K, M, ldx, ldo, cfg):
        if desc is None:
            return None
        algo_id, tile, stages, sk, red, swz = cfg
        lib = self.lib
        algo = _Algo()
        if lib.cublasLtMatmulAlgoInit(self.h, _COMPUTE_32F, _F32, _BF16, _BF16, _BF16, _BF16, algo_id, ctypes.byref(algo)) != 0:
            return None
        for attr, val, ct in ((1, tile, ctypes.c_uint32), (6, stages, ctypes.c_uint32), (2, sk, ctypes.c_int),
                              (3, red, ctypes.c_uint32), (4, swz, ctypes.c_uint32), (5, 0, ctypes.c_int)):
            v = ct(val)
            if lib.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(algo), attr, ctypes.byref(v), ctypes.sizeof(v)) != 0:
                return None
        La, Lb, Lc = self._layout(K, N, K), self._layout(K, M, ldx), self._layout(N, M, ldo)
        res = _Heur()
        if lib.cublasLtMatmulAlgoCheck(self.h, desc, La, Lb, Lc, Lc, ctypes.byref(algo), ctypes.byref(res)) != 0:
            return None
        return (desc, algo, La, Lb, Lc, int(res.workspaceSize))

    def fwd_cfg(self, X, W, out, stream, cfg):
        """out = X @ W^T with a given configuration (algo, tile, stages, split-K, reduction, swizzle); returns False
        (nothing launched) if it is not applicable."""
        M, K = X.shape
        N = W.shape[0]
        if not (self.enabled and W.is_contiguous() and tuple(W.shape) == (N, K) and X.stride(1) == 1 and out.stride(1) == 1
                and tuple(out.shape) == (M, N)):
            return False
        key = ("cfg", N, K, M, X.stride(0), out.stride(0), cfg)
        ent = self.cache.get(key, 0)
        if ent == 0:
            ent = self.cache[key] = self._build_cfg(self.desc_ta, N, K, M, X.stride(0), out.stride(0), cfg)
        if ent is None:
            return False
        desc, algo, La, Lb, Lc, wsz = ent
        ws = self._workspace(stream, wsz)
        rc = self.lib.cublasLtMatmul(self.h, desc, ctypes.byref(self.alpha), ctypes.c_void_p(W.data_ptr()), La,
                                     ctypes.c_void_p(X.data_ptr()), Lb, ctypes.byref(self.beta),
                                     ctypes.c_void_p(out.data_ptr()), Lc, ctypes.c_void_p(out.data_ptr()), Lc,
                                     ctypes.byref(algo), ctypes.c_void_p(ws.data_ptr()), ctypes.c_size_t(wsz),
                                     ctypes.c_void_p(stream))
        if rc != 0:
            self.cache[key] = None
            return False
        return True

    def head_fwd(self, X, E, out, stream):
        """out = X @ E^T (logits of the target rows), bitwise identical to torch.mm(X, E.t(), out=out)."""
        R, Kd = X.shape
        if (self.enabled and Kd == _HEAD_K and tuple(E.shape) == (_HEAD_V, _HEAD_K) and E.is_contiguous()
                and X.stride(1) == 1 and out.stride(1) == 1 and tuple(out.shape) == (R, _HEAD_V)):
            key = ("head", R, X.stride(0), out.stride(0))
            ent = self.cache.get(key, 0)
            if ent == 0:
                ent = self.cache[key] = self._build_head(R, X.stride(0), out.stride(0))
            if ent is not None:
                algo, La, Lb, Lc, wsz = ent
                ws = self._workspace(stream, wsz)
                rc = self.lib.cublasLtMatmul(self.h, self.desc_ta, ctypes.byref(self.alpha), ctypes.c_void_p(E.data_ptr()), La,
                                             ctypes.c_void_p(X.data_ptr()), Lb, ctypes.byref(self.beta),
                                             ctypes.c_void_p(out.data_ptr()), Lc, ctypes.c_void_p(out.data_ptr()), Lc,
                                             ctypes.byref(algo), ctypes.c_void_p(ws.data_ptr()), ctypes.c_size_t(wsz),
                                             ctypes.c_void_p(stream))
                if rc == 0:
                    return
                self.cache[key] = None
        torch.mm(X, E.t(), out=out)

    def _build_wg(self, N, K, T, ldy, ldx):
        cfg = _WG_TABLE.get((N, K))
        if cfg is None or self.desc_wg is None or not (_WG_T_RANGE[0] <= T <= _WG_T_RANGE[1]):
            return None
        algo_id, tile, stages = cfg
        lib = self.lib
        algo = _Algo()
        if lib.cublasLtMatmulAlgoInit(self.h, _COMPUTE_32F, _F32, _BF16, _BF16, _BF16, _BF16, algo_id, ctypes.byref(algo)) != 0:
            return None
        for attr, val, ct in ((1, tile, ctypes.c_uint32), (6, stages, ctypes.c_uint32), (2, 1, ctypes.c_int),
                              (3, 0, ctypes.c_uint32), (4, 1, ctypes.c_uint32), (5, 0, ctypes.c_int)):
            v = ct(val)
            if lib.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(algo), attr, ctypes.byref(v), ctypes.sizeof(v)) != 0:
                return None
        # column-major: G^T (K x N, ld K) = X^T (K x T, ld ldx) @ dY (op T of the N x T view, ld ldy)
        La, Lb, Lc = self._layout(K, T, ldx), self._layout(N, T, ldy), self._layout(K, N, K)
        res = _Heur()
        if lib.cublasLtMatmulAlgoCheck(self.h, self.desc_wg, La, Lb, Lc, Lc, ctypes.byref(algo), ctypes.byref(res)) != 0:
            return None
        return (algo, La, Lb, Lc, int(res.workspaceSize))

    def wg(self, dY, X, G, first, stream):
        """G = dY^T @ X (first) or G += dY^T @ X, on raw stream handle `stream` (the caller's current stream)."""
        T, N = dY.shape
        K = X.shape[1]
        if (self.enabled and dY.stride(1) == 1 and X.stride(1) == 1 and G.is_contiguous() and X.shape[0] == T
                and tuple(G.shape) == (N, K)):
            key = ("wg", N, K, T, dY.stride(0), X.stride(0))
            ent = self.cache.get(key, 0)
            if ent == 0:
                ent = self.cache[key] = self._build_wg(N, K, T, dY.stride(0), X.stride(0))
            if ent is not None:
                algo, La, Lb, Lc, wsz = ent
                ws = self._workspace(stream, wsz)
                rc = self.lib.cublasLtMatmul(self.h, self.desc_wg, ctypes.byref(self.alpha), ctypes.c_void_p(X.data_ptr()), La,
                                             ctypes.c_void_p(dY.data_ptr()), Lb, ctypes.byref(self.beta if first else self.alpha),
                                             ctypes.c_void_p(G.data_ptr()), Lc, ctypes.c_void_p(G.data_ptr()), Lc,
                                             ctypes.byref(algo), ctypes.c_void_p(ws.data_ptr()), ctypes.c_size_t(wsz),
                                             ctypes.c_void_p(stream))
                if rc == 0:
                    return
                self.cache[key] = None
        if first:
            torch.mm(dY.t(), X, out=G)
        else:
            G.addmm_(dY.t(), X)

    def _workspace(self, stream, size):
        w = self.ws.get(stream)
        if w is None or w.numel() < size:
            w = self.ws[stream] = torch.empty(max(size, 1 << 20), dtype=torch.uint8, device="cuda")
        return w

    def mm(self, A, W, out, stream):
        """out = A @ W on raw stream handle `stream` (the caller's current stream)."""
        T, K = A.shape
        N = W.shape[1]
        if self.enabled and A.stride(1) == 1 and out.stride(1) == 1 and W.is_contiguous():
            key = (N, K, T, A.stride(0), out.stride(0))
            ent = self.cache.get(key, 0)
            if ent == 0:
                ent = self.cache[key] = self._build(N, K, T, A.stride(0), out.stride(0))
            if ent is not None:
                algo, La, Lb, Lc, wsz = ent
                ws = self._workspace(stream, wsz)
                rc = self.lib.cublasLtMatmul(self.h, self.desc, ctypes.byref(self.alpha), ctypes.c_void_p(W.data_ptr()), La,
                                             ctypes.c_void_p(A.data_ptr()), Lb, ctypes.byref(self.beta),
                                             ctypes.c_void_p(out.data_ptr()), Lc, ctypes.c_void_p(out.data_ptr()), Lc,
                                             ctypes.byref(algo), ctypes.c_void_p(ws.data_ptr()), ctypes.c_size_t(wsz),
                                             ctypes.c_void_p(stream))
                if rc == 0:
                    return
                self.cache[key] = None
        torch.mm(A, W, out=out)
