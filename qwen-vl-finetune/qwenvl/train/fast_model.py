"""Hand-scheduled forward/backward for Qwen3-VL full fine-tuning (vision tower, mergers and LLM).

The computation is the one performed by the reference HF graph under BF16 autocast with
flash-attention-2 varlen attention. Grouped FP32 weight-gradient sums change BF16 rounding
relative to per-microbatch accumulation (N2).
  * no autograd / no recomputation: activations are kept and the backward pass is written out;
  * fused elementwise kernels (residual + RMSNorm, q/k-norm + mRoPE, SwiGLU, cross entropy, ...);
  * q/k/v and gate/up weights are views of one contiguous buffer: the forward keeps the reference's
    per-projection GEMMs (bitwise-identical forward), the backward uses single fused GEMMs;
  * weight gradients are deferred: each micro-batch runs its own forward and activation-gradient
    backward pass, keeping the GEMM operands (inputs X and output gradients dY) of every weight; at the
    end of each window group each weight gradient sum_i dY_i^T X_i is formed by one GEMM over the
    tokens of the group (FP32 accumulation, one rounding) and written once into flat storage;
  * logits are only formed for positions whose shifted label is not ignored (others have zero
    loss weight and therefore zero gradient);
  * no host synchronisation inside a micro-batch.
"""
import math

import numpy as np
import torch

import flash_attn_2_cuda as _fa

from fast_cuda import Kernels
from fast_lt import LtGemm

BF16 = torch.bfloat16
F32 = torch.float32
IGNORE = -100


def _align(n, a):
    return (n + a - 1) // a * a


class _NS:
    pass


class FastQwen3VL:
    def __init__(self, model):
        self.model = model
        self.K = Kernels.get()
        self.dev = next(model.parameters()).device
        cfg = model.config
        tc, vc = cfg.text_config, cfg.vision_config
        self.image_token_id = cfg.image_token_id
        self.D = tc.hidden_size
        self.F = tc.intermediate_size
        self.V = tc.vocab_size
        self.nh, self.nkv, self.hd = tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim
        self.eps = float(tc.rms_norm_eps)
        assert (self.D, self.nh, self.nkv, self.hd) == (2048, 16, 8, 128), "kernels are specialised"
        assert tc.rope_scaling.get("mrope_section", [24, 20, 20]) == [24, 20, 20]
        assert tc.rope_scaling.get("mrope_interleaved", True)
        self.vD = vc.hidden_size
        assert (self.vD, vc.num_heads, vc.spatial_merge_size, vc.patch_size, vc.temporal_patch_size) == (1024, 16, 2, 16, 2)
        self.merge = vc.spatial_merge_size
        self.ds_idx = list(vc.deepstack_visual_indexes)
        self.n_grid = int(vc.num_position_embeddings ** 0.5)
        lm = model.model.language_model
        vis = model.model.visual
        self.lm, self.vis = lm, vis
        assert model.lm_head.weight is lm.embed_tokens.weight, "expects tied embeddings"
        assert lm.embed_tokens.padding_idx is None
        assert lm.rotary_emb.attention_scaling == 1.0
        self.text_inv_freq = lm.rotary_emb.inv_freq.detach().to(self.dev, F32).contiguous()
        self.vis_inv_freq = vis.rotary_pos_emb.inv_freq.detach().to(self.dev, F32).contiguous()
        self.vis_ln_eps = vis.blocks[0].norm1.eps
        self._build_flat()
        self.lt = LtGemm(self.dev)
        self._vcache = {}
        self.fp_det = None

    # ------------------------------------------------------------------ parameters
    def _build_flat(self):
        model = self.model
        params = []
        seen = set()
        for _, p in model.named_parameters():
            if id(p) not in seen:
                seen.add(id(p))
                params.append(p)
        # Region A: parameters whose gradients are accumulated per micro-batch by small kernels
        # (norm weights/biases, position table); zeroed when an update starts.  Region B: GEMM weights
        # and biases, written once per update by the deferred weight-gradient pass.
        lm, vis = self.lm, self.vis
        acc_ids = {id(vis.pos_embed.weight), id(lm.norm.weight)}
        for layer in lm.layers:
            for mod in (layer.input_layernorm, layer.post_attention_layernorm, layer.self_attn.q_norm, layer.self_attn.k_norm):
                acc_ids.add(id(mod.weight))
        for blk in vis.blocks:
            for mod in (blk.norm1, blk.norm2):
                acc_ids.update((id(mod.weight), id(mod.bias)))
        for mm_ in [vis.merger] + list(vis.deepstack_merger_list):
            acc_ids.update((id(mm_.norm.weight), id(mm_.norm.bias)))
        vis_ids = {id(p) for p in vis.parameters()}
        params = ([p for p in params if id(p) in acc_ids] + [p for p in params if id(p) not in acc_ids and id(p) in vis_ids]
                  + [p for p in params if id(p) not in acc_ids and id(p) not in vis_ids])
        offs = []
        off = 0
        for p in params:
            off = _align(off, 64)
            offs.append(off)
            off += p.numel()
        total = _align(off, 4096)
        flat_p = torch.zeros(total, dtype=BF16, device=self.dev)
        flat_g = torch.zeros(total, dtype=BF16, device=self.dev)
        for p, o in zip(params, offs):
            assert p.dtype == BF16 and p.is_contiguous()
            n = p.numel()
            flat_p[o:o + n].copy_(p.data.view(-1))
            p.data = flat_p[o:o + n].view(p.shape)
            p.grad = flat_g[o:o + n].view(p.shape)
        self.params, self.offsets, self.flat_p, self.flat_g = params, offs, flat_p, flat_g
        self._off = {id(p): o for p, o in zip(params, offs)}
        n_acc = sum(1 for p in params if id(p) in acc_ids)
        self.region_a = (0, offs[n_acc] if n_acc < len(params) else total)
        vis_b = [i for i, p in enumerate(params) if id(p) not in acc_ids and id(p) in vis_ids]
        self.region_vis_b = (offs[vis_b[0]], offs[vis_b[-1]] + params[vis_b[-1]].numel()) if vis_b else (0, 0)
        torch.cuda.empty_cache()

        def fused(*ps):
            o0 = self._off[id(ps[0])]
            o = o0
            for q in ps:
                assert self._off[id(q)] == o, "fused parameters must be adjacent"
                o += q.numel()
            rows = sum(q.shape[0] for q in ps)
            return (flat_p[o0:o].view(rows, ps[0].shape[1]), flat_g[o0:o].view(rows, ps[0].shape[1]))

        lm, vis = self.lm, self.vis
        self.E = lm.embed_tokens.weight
        self.Et = self.E.t()
        self.gE = self.E.grad
        self.w_final, self.g_final = lm.norm.weight, lm.norm.weight.grad
        self.layers = []
        for layer in lm.layers:
            a, mlp = layer.self_attn, layer.mlp
            L = _NS()
            L.Wqkv, L.gWqkv = fused(a.q_proj.weight, a.k_proj.weight, a.v_proj.weight)
            L.Wqkv_t = L.Wqkv.t()
            L.Wq_t, L.Wk_t, L.Wv_t = L.Wqkv[:2048].t(), L.Wqkv[2048:3072].t(), L.Wqkv[3072:].t()
            L.Wq = L.Wqkv[:2048]
            L.Wo, L.gWo = a.o_proj.weight, a.o_proj.weight.grad
            L.Wo_t = L.Wo.t()
            L.Wgu, L.gWgu = fused(mlp.gate_proj.weight, mlp.up_proj.weight)
            L.Wgu_t = L.Wgu.t()
            L.Wg_t, L.Wu_t = L.Wgu[:6144].t(), L.Wgu[6144:].t()
            L.Wg, L.Wu = L.Wgu[:6144], L.Wgu[6144:]
            L.Wd, L.gWd = mlp.down_proj.weight, mlp.down_proj.weight.grad
            L.Wd_t = L.Wd.t()
            L.w_in, L.g_in = layer.input_layernorm.weight, layer.input_layernorm.weight.grad
            L.w_post, L.g_post = layer.post_attention_layernorm.weight, layer.post_attention_layernorm.weight.grad
            L.wqn, L.gqn = a.q_norm.weight, a.q_norm.weight.grad
            L.wkn, L.gkn = a.k_norm.weight, a.k_norm.weight.grad
            # parameter storage never moves (optimizer updates in place), so raw pointers can be cached
            L.w_in_p, L.w_post_p = L.w_in.data_ptr(), L.w_post.data_ptr()
            L.wqn_p, L.wkn_p = L.wqn.data_ptr(), L.wkn.data_ptr()
            self.layers.append(L)

        def lin(mod):
            return (mod.weight, mod.weight.t(), mod.bias, mod.weight.grad, mod.bias.grad)

        self.vblocks = []
        for blk in vis.blocks:
            B = _NS()
            B.n1 = (blk.norm1.weight, blk.norm1.bias, blk.norm1.weight.grad, blk.norm1.bias.grad)
            B.n2 = (blk.norm2.weight, blk.norm2.bias, blk.norm2.weight.grad, blk.norm2.bias.grad)
            B.n1_p = (blk.norm1.weight.data_ptr(), blk.norm1.bias.data_ptr())
            B.n2_p = (blk.norm2.weight.data_ptr(), blk.norm2.bias.data_ptr())
            B.qkv = lin(blk.attn.qkv)
            B.proj = lin(blk.attn.proj)
            B.fc1 = lin(blk.mlp.linear_fc1)
            B.fc2 = lin(blk.mlp.linear_fc2)
            assert blk.attn.scaling == 0.125
            self.vblocks.append(B)

        def merger(mm, post):
            M = _NS()
            M.post = post
            M.norm = (mm.norm.weight, mm.norm.bias, mm.norm.weight.grad, mm.norm.bias.grad)
            M.fc1 = lin(mm.linear_fc1)
            M.fc2 = lin(mm.linear_fc2)
            assert mm.use_postshuffle_norm == post
            return M

        self.merger = merger(vis.merger, False)
        self.ds_mergers = [merger(m, True) for m in vis.deepstack_merger_list]
        pe = vis.patch_embed.proj
        self.pe_conv_w = pe.weight
        self.pe_conv_g = pe.weight.grad
        self.pe_stride = tuple(pe.stride)
        assert tuple(pe.kernel_size) == tuple(pe.stride) and pe.padding == (0, 0, 0)
        self.pe_W = pe.weight.view(pe.weight.shape[0], -1)
        self.pe_Wt = self.pe_W.t()
        self.pe_b = pe.bias
        self.pe_gW = pe.weight.grad.view(pe.weight.shape[0], -1)
        self.pe_gb = pe.bias.grad
        self.pos_E = vis.pos_embed.weight
        self.pos_gE = vis.pos_embed.weight.grad
        # patch embedding as a GEMM over channel-last, channel-padded operands (bitwise identical to the cuDNN
        # convolution, see fast_lt._PE_CFG); the packed weight is refreshed at the start of every window
        self.pe_C = pe.weight.shape[1]
        self.pe_S = pe.weight[0, 0].numel()
        self.pe_N = pe.weight.shape[0]
        self.pe_fast = self.pe_C <= 8 and (self.pe_N, self.pe_S * 8) == (1024, 4096)
        self.pe_Wp = torch.zeros(self.pe_N, self.pe_S * 8, dtype=BF16, device=self.dev) if self.pe_fast else None
        # Fixed partition of the flat gradient buffer for the clipping norm: [norms + vision], [embedding],
        # one range per decoder layer.  Partial sums of squares of a range are computed as soon as its
        # gradients are final (overlapping the weight-gradient pass); the partition (and so the result) is
        # the same whichever stream computes them.
        e0 = self._off[id(self.E)]
        lstart = [self._off[id(layer.self_attn.q_proj.weight)] for layer in lm.layers]
        # per-layer optimizer chunks in flat order: q/k/v, o, gate/up, down (the next window's first forward
        # pass waits for each chunk right before the GEMM that reads it, while the weights are still in L2)
        # vision-tower optimizer chunks: [start .. block 1), one per further block, then the mergers; the next
        # window's first vision forward pass waits for each block's chunk right before using it
        vb0, vb1 = self.region_vis_b
        if vb1 > vb0:
            starts = [self._off[id(blk.attn.qkv.weight)] for blk in vis.blocks]
            mparams = [p for m_ in [vis.merger] + list(vis.deepstack_merger_list) for p in m_.parameters()]
            mstart = min(self._off[id(p)] for p in mparams if vb0 <= self._off[id(p)] < vb1)
            cs = starts[1:] + [mstart]
            assert cs == sorted(cs) and starts[0] < cs[0] and all(c % 8 == 0 for c in cs) and mstart > starts[-1]
            ends = starts[1:] + [mstart]
            for b_, blk in enumerate(vis.blocks):       # every block's vision-B parameters lie inside its chunk
                for q in blk.parameters():
                    o = self._off[id(q)]
                    assert not (vb0 <= o < vb1) or starts[b_] <= o < ends[b_]
            for q in vis.patch_embed.parameters():
                assert self._off[id(q)] < starts[0]
            for q in mparams:
                o = self._off[id(q)]
                assert not (vb0 <= o < vb1) or o >= mstart
            self.vis_chunk_starts = cs
        else:
            self.vis_chunk_starts = None
        self.llm_wchunks = []
        for layer in lm.layers:
            at, mlp = layer.self_attn, layer.mlp
            cs = [self._off[id(at.q_proj.weight)], self._off[id(at.o_proj.weight)], self._off[id(mlp.gate_proj.weight)],
                  self._off[id(mlp.down_proj.weight)]]
            assert cs == sorted(cs) and all(c % 8 == 0 for c in cs)
            assert self._off[id(at.k_proj.weight)] < cs[1] and self._off[id(at.v_proj.weight)] < cs[1]
            assert self._off[id(mlp.up_proj.weight)] < cs[3]
            self.llm_wchunks.extend(cs)
        assert self.llm_wchunks == sorted(self.llm_wchunks)
        bounds = [0, e0] + lstart + [self.flat_g.numel()]
        assert all(b % 8 == 0 for b in bounds) and bounds == sorted(bounds)
        self.norm_ranges = []
        slot = 0
        for a, b in zip(bounds[:-1], bounds[1:]):
            n8 = (b - a) // 8
            nb = max(1, min(368, n8 // 65536))
            self.norm_ranges.append((a, n8, slot, nb))
            slot += nb
        self.norm_parts = torch.zeros(slot, dtype=F32, device=self.dev)
        self.norm_done = [False] * len(self.norm_ranges)   # range 0: norms+vision, 1: embedding, 2+l: layer l

    def norm_range(self, k, st):
        a, n8, slot, nb = self.norm_ranges[k]
        self.K.sumsq_part(nb, 512, st, self.flat_g.data_ptr() + 2 * a, n8, self.norm_parts.data_ptr() + 4 * slot)
        self.norm_done[k] = True

    def finish_norm_parts(self, st):
        """Partial sums of squares for every range not already computed during the weight-gradient pass."""
        for k, done in enumerate(self.norm_done):
            if not done:
                self.norm_range(k, st)
        self.norm_done = [False] * len(self.norm_ranges)
        return self.norm_parts

    def invalidate_norm_parts(self):
        self.norm_done = [False] * len(self.norm_ranges)

    def reattach_grads(self):
        for p, o in zip(self.params, self.offsets):
            n = p.numel()
            if p.grad is None or p.grad.data_ptr() != self.flat_g[o:o + n].data_ptr():
                p.grad = self.flat_g[o:o + n].view(p.shape)

    def zero_grad(self):
        self.flat_g.zero_()

    # ------------------------------------------------------------------ host-side metadata
    def _vision_meta(self, grids):
        key = tuple(grids)
        hit = self._vcache.get(key)
        if hit is not None:
            return hit
        ms = self.merge
        n = self.n_grid
        idx_all, w_all, rc_all, cu = [], [], [], [0]
        poff = 0
        for (t, h, w) in grids:
            h_idxs = torch.linspace(0, n - 1, h)
            w_idxs = torch.linspace(0, n - 1, w)
            h_floor, w_floor = h_idxs.int(), w_idxs.int()
            h_ceil = (h_idxs.int() + 1).clip(max=n - 1)
            w_ceil = (w_idxs.int() + 1).clip(max=n - 1)
            dh, dw = h_idxs - h_floor, w_idxs - w_floor
            base_h, base_h_ceil = h_floor * n, h_ceil * n
            indices = [(base_h[None].T + w_floor[None]).flatten(), (base_h[None].T + w_ceil[None]).flatten(),
                       (base_h_ceil[None].T + w_floor[None]).flatten(), (base_h_ceil[None].T + w_ceil[None]).flatten()]
            weights = [((1 - dh)[None].T * (1 - dw)[None]).flatten(), ((1 - dh)[None].T * dw[None]).flatten(),
                       (dh[None].T * (1 - dw)[None]).flatten(), (dh[None].T * dw[None]).flatten()]
            idx = torch.stack(indices).to(torch.int64)  # [4, h*w] raster order
            wts = torch.stack(weights).to(BF16).to(F32)
            # merge-block order, repeated over frames
            perm = torch.arange(h * w).view(h // ms, ms, w // ms, ms).permute(0, 2, 1, 3).reshape(-1)
            idx = idx[:, perm].repeat(1, t)
            wts = wts[:, perm].repeat(1, t)
            br = torch.arange(h // ms)[:, None, None, None] * ms + torch.arange(ms)[None, None, :, None]
            bc = torch.arange(w // ms)[None, :, None, None] * ms + torch.arange(ms)[None, None, None, :]
            rows = br.expand(h // ms, w // ms, ms, ms).reshape(-1)
            cols = bc.expand(h // ms, w // ms, ms, ms).reshape(-1)
            rc = torch.stack((rows, cols), -1).repeat(t, 1)
            idx_all.append(idx)
            w_all.append(wts)
            rc_all.append(rc)
            for _ in range(t):
                cu.append(cu[-1] + h * w)
            poff += t * h * w
        P = poff
        idx = torch.cat(idx_all, 1)
        wts = torch.cat(w_all, 1)
        rc = torch.cat(rc_all, 0)
        # CSR (target row -> entries) for the deterministic scatter in the backward
        flat_rows = idx.reshape(-1).numpy()
        flat_p = np.tile(np.arange(P), 4)
        flat_w = wts.reshape(-1).numpy()
        order = np.argsort(flat_rows, kind="stable")
        srows = flat_rows[order]
        uniq, starts = np.unique(srows, return_index=True)
        segptr = np.append(starts, len(srows)).astype(np.int32)
        dev = self.dev
        meta = _NS()
        meta.P = P
        meta.idx = idx.to(torch.int32).contiguous().to(dev)
        meta.wts = wts.contiguous().to(dev)
        meta.uniq = torch.from_numpy(uniq.astype(np.int32)).to(dev)
        meta.segptr = torch.from_numpy(segptr).to(dev)
        meta.ent_p = torch.from_numpy(flat_p[order].astype(np.int32)).to(dev)
        meta.ent_w = torch.from_numpy(flat_w[order].astype(np.float32)).to(dev)
        meta.nuniq = len(uniq)
        rc_dev = rc.to(torch.int32).contiguous().to(dev)
        meta.cos = torch.empty(P, 64, dtype=F32, device=dev)
        meta.sin = torch.empty(P, 64, dtype=F32, device=dev)
        self.K.vrope_tab(P, 64, torch.cuda.current_stream().cuda_stream, rc_dev.data_ptr(),
                         self.vis_inv_freq.data_ptr(), meta.cos.data_ptr(), meta.sin.data_ptr())
        meta.rc = rc_dev
        meta.cu = torch.tensor(cu, dtype=torch.int32).to(dev)
        meta.maxs = int(max(b - a for a, b in zip(cu, cu[1:])))
        meta.n_merged = P // (ms * ms)
        self._vcache[key] = meta
        return meta

    @staticmethod
    def _sizes(inputs, image_token_id):
        ids = inputs["input_ids"].reshape(-1)
        lab = inputs["labels"].reshape(-1)
        T = ids.shape[0]
        R = int((lab[1:] != IGNORE).sum())
        grid = inputs.get("image_grid_thw")
        P = int(grid.prod(-1).sum()) if (inputs.get("pixel_values") is not None and grid is not None) else 0
        return T, P, R

    def _text_meta(self, inputs, t_off):
        ids = inputs["input_ids"].reshape(-1).numpy()
        lab = inputs["labels"].reshape(-1).numpy()
        T = ids.shape[0]
        cu = inputs["attention_mask"].reshape(-1).numpy().astype(np.int64)
        img = ids == self.image_token_id
        img_pos = np.nonzero(img)[0]
        rank = np.full(T, -1, dtype=np.int64)
        rank[img_pos] = np.arange(len(img_pos))
        shift = np.full(T, IGNORE, dtype=np.int64)
        shift[:-1] = lab[1:]
        rows = np.nonzero(shift != IGNORE)[0]
        tgts = shift[rows]
        parts = [ids, rank, rows, tgts, img_pos, cu]
        sizes = [len(x) for x in parts]
        buf = torch.empty(sum(sizes), dtype=torch.int32, pin_memory=True)
        bn = buf.numpy()
        o = 0
        for x, n in zip(parts, sizes):
            bn[o:o + n] = x
            o += n
        dbuf = buf.to(self.dev, non_blocking=True)
        out = []
        o = 0
        for n in sizes:
            out.append(dbuf[o:o + n])
            o += n
        meta = _NS()
        meta.T = T
        (meta.ids, meta.rank, meta.rows, meta.tgts, meta.img_pos, meta.cu) = out
        meta.R = len(rows)
        meta.n_img = len(img_pos)
        meta.maxs = int(np.max(cu[1:] - cu[:-1]))
        return meta

    # ------------------------------------------------------------------ update-level buffers
    def _ensure_capacity(self, T, P, R):
        cap = getattr(self, "_cap", (0, 0, 0))
        if T <= cap[0] and P <= cap[1] and R <= cap[2]:
            return
        # allocate at the group limits up front so the buffers never need to grow during training
        T = max(T, cap[0], self.MAX_T)
        P = max(P, cap[1], self.MAX_P)
        R = max(R, cap[2], self.MAX_R)
        T, P, R = _align(T, 256), _align(P, 64), _align(R, 256)
        for name in list(vars(self)):
            if name.startswith("wb_"):
                delattr(self, name)
        torch.cuda.empty_cache()
        dev = self.dev
        L, nb, nm = len(self.layers), len(self.vblocks), 1 + len(self.ds_mergers)

        def e(*shape):
            return torch.empty(*shape, dtype=BF16, device=dev)
        self.wb_Y1, self.wb_A, self.wb_Y2 = e(L, T, 2048), e(L, T, 2048), e(L, T, 2048)
        self.wb_M = e(L, T, 6144)
        self.wb_DQKV, self.wb_DH, self.wb_DGU, self.wb_DS = e(L, T, 4096), e(L, T, 2048), e(L, T, 12288), e(L, T, 2048)
        self.wb_DH0 = e(T, 2048)
        self.wb_VX1, self.wb_VA, self.wb_VX2, self.wb_VG = e(nb, P, 1024), e(nb, P, 1024), e(nb, P, 1024), e(nb, P, 4096)
        self.wb_VDQKV, self.wb_VDH, self.wb_VDF1, self.wb_VDF2 = e(nb, P, 3072), e(nb, P, 1024), e(nb, P, 4096), e(nb, P, 1024)
        self.wb_PV, self.wb_DPE = e(P, 1536), e(P, 1024)
        Q = P // 4
        self.wb_MXN, self.wb_MA, self.wb_MDF1, self.wb_MDOUT = e(nm, Q, 4096), e(nm, Q, 4096), e(nm, Q, 4096), e(nm, Q, 2048)
        self.wb_HFR, self.wb_DLOG = e(R, 2048), e(R, self.V)

        def f(*shape):
            return torch.empty(*shape, dtype=F32, device=dev)
        # per-row FP32 partial products of the norm weight gradients, reduced once per update
        self.wb_RP = f(L, 2, T, 2048)        # RMSNorm: 0 = post-attention, 1 = input
        self.wb_RPF = f(T, 2048)             # final RMSNorm
        self.wb_QP, self.wb_KP = f(L, 2 * T, 128), f(L, T, 128)
        self.wb_VLP = f(nb, 2, 2, P, 1024)   # vision LayerNorm: [norm1/norm2][weight/bias]
        self.wb_MLP = f(nm, 2, P * 1024)     # merger LayerNorm: [weight/bias]
        self._cap = (T, P, R)

    # group limits (tokens / patches / loss rows) for one deferred weight-gradient pass
    MAX_T, MAX_P, MAX_R = 3072, 2048, 2048

    def begin_update(self, batches, accumulate=False):
        """Start an accumulation window over `batches` (the micro-batches of one optimizer update).
        accumulate=False: gradients of this window overwrite p.grad (no zeroing pass needed).
        accumulate=True: gradients are added to the existing p.grad."""
        ok = [self.supports(b) for b in batches]
        # micro-batches handled by the reference path occupy no rows of the window buffers
        sizes = [self._sizes(b, self.image_token_id) if o else (0, 0, 0) for b, o in zip(batches, ok)]
        fast = all(ok)
        vp_ev = self.__dict__.pop("vision_params_ready", None)
        vis_evs = self.__dict__.pop("vision_chunks_ready", None)
        pending = self.__dict__.pop("pending_llm_update", None)
        if pending is not None and not (fast and not accumulate and vp_ev is not None):
            pending()                    # cannot be overlapped with this window: issue it now
            pending = None
        layer_evs = self.__dict__.pop("llm_params_ready", None)
        overlap_update = fast and not accumulate and vp_ev is not None and (layer_evs is not None or pending is not None)
        if not accumulate:
            if fast:
                if not overlap_update:
                    a0, a1 = self.region_a
                    self.flat_g[a0:a1].zero_()
            else:
                self.flat_g.zero_()
                accumulate = True
        groups, cur, sT, sP, sR = [], [], 0, 0, 0
        for i, (T, P, R) in enumerate(sizes):
            if cur and (sT + T > self.MAX_T or sP + P > self.MAX_P or sR + R > self.MAX_R):
                groups.append(cur)
                cur, sT, sP, sR = [], 0, 0, 0
            cur.append(i)
            sT, sP, sR = sT + T, sP + P, sR + R
        groups.append(cur)
        offs = [None] * len(batches)
        gsz = []
        for g in groups:
            t = p = r = 0
            for i in g:
                offs[i] = (t, p, r)
                t, p, r = t + sizes[i][0], p + sizes[i][1], r + sizes[i][2]
            gsz.append((t, p, r))
        self._ensure_capacity(max(x[0] for x in gsz), max(x[1] for x in gsz), max(x[2] for x in gsz))
        # embedding-gradient CSR per group (text positions, sorted by token id; rows index wb_DH0)
        csr = []
        for g in groups:
            rows, ids = [], []
            for i in g:
                if not ok[i]:
                    continue
                x = batches[i]["input_ids"].reshape(-1).numpy()
                pos = np.nonzero(x != self.image_token_id)[0]
                rows.append(pos + offs[i][0])
                ids.append(x[pos])
            rows = np.concatenate(rows) if rows else np.zeros(0, np.int64)
            ids = np.concatenate(ids) if ids else np.zeros(0, np.int64)
            order = np.argsort(ids, kind="stable")
            sids = ids[order]
            uniq, starts = np.unique(sids, return_index=True)
            segptr = np.append(starts, len(sids))
            buf = torch.empty(len(uniq) + len(segptr) + len(order), dtype=torch.int32, pin_memory=True)
            bn = buf.numpy()
            bn[:len(uniq)] = uniq
            bn[len(uniq):len(uniq) + len(segptr)] = segptr
            bn[len(uniq) + len(segptr):] = rows[order]
            csr.append((buf, len(uniq), len(segptr)))
        ctx = _NS()
        ctx.n = len(batches)
        ctx.next = 0
        ctx.offs = offs
        ctx.groups = groups
        ctx.group_of = {i: gi for gi, g in enumerate(groups) for i in g}
        ctx.gsz = gsz
        ctx.csr = csr
        ctx.first = not accumulate
        ctx.has_img = [any(sizes[i][1] > 0 for i in g) for g in groups]
        ctx.batches = list(batches)
        ctx.ok = ok
        ctx.vis_fwd = {}
        ctx.pending_vb = None
        ctx.sizes = sizes
        ctx.pairing = self.pair_backward and fast
        ctx.pair = None
        ctx.side_ev = None
        ctx.llm_flushed = False
        ctx.vb_ev = None
        # norm partials computed during the pass are only final when nothing is added afterwards
        ctx.final_flush = fast and not accumulate
        self.invalidate_norm_parts()
        # side-stream work of this window must follow everything already issued on the main stream
        # (previous window's weight-gradient pass and optimizer update, gradient zeroing above)
        caller = torch.cuda.current_stream()
        hp, side = self._hp_stream(), self._side_stream()
        ctx.layer_evs = None
        early = False
        if overlap_update:
            # The caller's stream is still applying the optimizer update to the language-model parameters
            # (one event per chunk).  This window may start once the norm / vision parameters are updated:
            # the side stream (vision tower) and the compute stream wait for that event, the compute stream
            # zeroes the norm-gradient region itself, and the first micro-batch's forward pass waits for each
            # decoder layer's chunk before using its weights.
            hp.wait_event(vp_ev)
            # the first vision forward pass (issued below, before anything else on the side stream) follows the
            # vision update block by block; everything after it on the side stream is ordered after its end
            early = pending is not None and vis_evs is not None
            side.wait_event(vis_evs[0] if early else vp_ev)
            with torch.cuda.stream(side):
                self._pack_pe_weight(side.cuda_stream)
            a0, a1 = self.region_a
            with torch.cuda.stream(hp):
                self.flat_g[a0:a1].zero_()
            ctx.layer_evs = layer_evs
        else:
            ev_all = torch.cuda.Event()
            ev_all.record(caller)
            hp.wait_event(ev_all)
            side.wait_event(vp_ev if (vp_ev is not None and not accumulate) else ev_all)
            with torch.cuda.stream(side):
                self._pack_pe_weight(side.cuda_stream)
        self._ctx = ctx
        if pending is not None:
            # The language-model part of the previous update was deferred to here: the first micro-batch's
            # vision forward pass is queued first and the memory-bound update sweep follows it on the
            # caller's stream (running both at once starves the vision tower's small GEMMs of bandwidth,
            # and the language model cannot start before the image features exist).
            i0 = groups[0][0]
            first = groups[0][0:2] if ctx.pairing else [i0]
            rec = None
            if all(ok[j] for j in first) and any(batches[j].get("pixel_values") is not None for j in first):
                with torch.no_grad():
                    self.fp_det = torch.are_deterministic_algorithms_enabled()
                    rec = self._vis_fwd_phase([batches[j] for j in first] if ctx.pairing else batches[i0], offs[i0],
                                              vis_evs if early else None)
            if rec is not None:
                ctx.vis_fwd[("pair", i0) if ctx.pairing else i0] = rec
                caller.wait_event(rec.ev)
            elif early:
                side.wait_event(vp_ev)
            pending()
            ctx.layer_evs = self.__dict__.pop("llm_params_ready")

    def flush_pending_update(self):
        """Issue a deferred language-model optimizer update that no window has picked up."""
        pending = self.__dict__.pop("pending_llm_update", None)
        if pending is not None:
            pending()

    @staticmethod
    def _wg(first, G, dY, X):
        if first:
            torch.mm(dY.t(), X, out=G)
        else:
            G.addmm_(dY.t(), X)

    def _flush_llm_layer(self, gi, first, l, st):
        Tg = self._ctx.gsz[gi][0]
        L = self.layers[l]
        K = self.K
        acc = 0 if first else 1
        wg = self._wg
        wg(first, L.gWqkv, self.wb_DQKV[l, :Tg], self.wb_Y1[l, :Tg])
        wg(first, L.gWo, self.wb_DH[l, :Tg], self.wb_A[l, :Tg])
        wg(first, L.gWgu, self.wb_DGU[l, :Tg], self.wb_Y2[l, :Tg])
        self.lt.wg(self.wb_DS[l, :Tg], self.wb_M[l, :Tg], L.gWd, first, st)
        for part, n, D, g in ((self.wb_RP[l, 0], Tg, 2048, L.g_post), (self.wb_RP[l, 1], Tg, 2048, L.g_in),
                              (self.wb_QP[l], 2 * Tg, 128, L.gqn), (self.wb_KP[l], Tg, 128, L.gkn)):
            K.colsum_set((D + 31) // 32, 256, st, part.data_ptr(), n, D, g.data_ptr(), acc)

    def _flush_llm_head(self, gi, first, st):
        Tg, Pg, Rg = self._ctx.gsz[gi]
        K = self.K
        K.colsum_set(64, 256, st, self.wb_RPF.data_ptr(), Tg, 2048, self.g_final.data_ptr(), 0 if first else 1)
        if Rg > 0:
            self._wg(first, self.gE, self.wb_DLOG[:Rg], self.wb_HFR[:Rg])
        elif first:
            self.gE.zero_()

    def _flush_llm_embed(self, gi, st):
        buf, nu, ns = self._ctx.csr[gi]
        if nu > 0:
            dbuf = buf.to(self.dev, non_blocking=True)
            self.K.embed_bwd(nu, 256, st, self.wb_DH0.data_ptr(), dbuf.data_ptr(), dbuf[nu:].data_ptr(),
                             dbuf[nu + ns:].data_ptr(), self.gE.data_ptr())

    def _flush_llm(self, gi, first):
        st = torch.cuda.current_stream().cuda_stream
        for l in range(len(self.layers)):
            self._flush_llm_layer(gi, first, l, st)
        self._flush_llm_head(gi, first, st)
        self._flush_llm_embed(gi, st)

    def _flush_vision(self, gi, first):
        ctx = self._ctx
        Tg, Pg, Rg = ctx.gsz[gi]
        st = torch.cuda.current_stream().cuda_stream
        K = self.K
        acc = 0 if first else 1

        def wg(G, dY, X):
            self._wg(first, G, dY, X)

        def cs(part, n, D, g):
            K.colsum_set((D + 31) // 32, 256, st, part.data_ptr(), n, D, g.data_ptr(), acc)
        if ctx.has_img[gi]:

            def wgb(lin, dY, X):
                W, _, _, gW, gb = lin
                wg(gW, dY, X)
                C = dY.shape[1]
                K.bias_grad((C + 255) // 256, 256, st, dY.data_ptr(), dY.shape[0], C, gb.data_ptr(), acc)
            for b, B in enumerate(self.vblocks):
                wgb(B.qkv, self.wb_VDQKV[b, :Pg], self.wb_VX1[b, :Pg])
                wgb(B.proj, self.wb_VDH[b, :Pg], self.wb_VA[b, :Pg])
                wgb(B.fc1, self.wb_VDF1[b, :Pg], self.wb_VX2[b, :Pg])
                wgb(B.fc2, self.wb_VDF2[b, :Pg], self.wb_VG[b, :Pg])
            for b, B in enumerate(self.vblocks):
                for k, (_, _, gw, gb) in enumerate((B.n1, B.n2)):
                    cs(self.wb_VLP[b, k, 0], Pg, 1024, gw)
                    cs(self.wb_VLP[b, k, 1], Pg, 1024, gb)
            Q = Pg // 4
            for m, M in enumerate([self.merger] + self.ds_mergers):
                wgb(M.fc1, self.wb_MDF1[m, :Q], self.wb_MXN[m, :Q])
                wgb(M.fc2, self.wb_MDOUT[m, :Q], self.wb_MA[m, :Q])
                D = 4096 if M.post else 1024
                n = Pg * 1024 // D
                cs(self.wb_MLP[m, 0], n, D, M.norm[2])
                cs(self.wb_MLP[m, 1], n, D, M.norm[3])
            _, gw, gb = torch.ops.aten.convolution_backward(
                self.wb_DPE[:Pg].view(Pg, -1, 1, 1, 1), self.wb_PV[:Pg].view(Pg, *self.pe_conv_w.shape[1:]),
                self.pe_conv_w, [self.pe_conv_w.shape[0]], list(self.pe_stride), [0, 0, 0], [1, 1, 1], False,
                [0, 0, 0], 1, [False, True, True])
            if first:
                self.pe_conv_g.copy_(gw)
                self.pe_gb.copy_(gb)
            else:
                self.pe_conv_g.add_(gw)
                self.pe_gb.add_(gb)
        elif first:
            v0, v1 = self.region_vis_b
            self.flat_g[v0:v1].zero_()

    # ------------------------------------------------------------------ vision
    def _vision_fwd(self, h0, vm, po, qo, st, chunk_evs=None, splits=None):
        """Vision blocks + mergers.  Returns (image embeddings, deepstack features, saved state).  chunk_evs:
        optimizer events of the vision blocks (block b waits for chunk_evs[b]) and the mergers (last)."""
        K = self.K
        ln_fwd, vrope_fwd = K.ln_fwd_1024, K.vrope_fwd
        varlen_fwd = _fa.varlen_fwd
        addmm, gelu = torch.addmm, torch._C._nn.gelu
        fb1 = self.lt.fwd_bias
        fbj = self.lt.fwd_bias_joint

        # rows of several micro-batches' images: GEMMs whose rows are verified independent of the row count run
        # once over all rows (fwd_bias_joint), the others once per micro-batch on its rows (as when run alone)
        def fb(x, W, b, out, st_, joint=True):
            if splits is None:
                fb1(x, W, b, out, st_)
            elif not (joint and fbj(x, W, b, out, st_)):
                for r0_, r1_ in splits:
                    fb1(x[r0_:r1_], W, b, out[r0_:r1_], st_)
        dev = self.dev
        P = vm.P
        nb = len(self.vblocks)
        eps = self.vis_ln_eps
        S = _NS()
        S.h = torch.empty(nb, P, 1024, dtype=BF16, device=dev)       # block inputs (block 0: h0)
        S.hmid = torch.empty(nb, P, 1024, dtype=BF16, device=dev)
        S.stats = torch.empty(nb, 4, P, dtype=F32, device=dev)
        S.qkv = torch.empty(nb, P, 3072, dtype=BF16, device=dev)
        S.qkr = torch.empty(nb, 2, P, 16, 64, dtype=BF16, device=dev)
        S.f1 = torch.empty(nb, P, 4096, dtype=BF16, device=dev)
        S.lse = [None] * nb
        S.rng = [None] * nb
        qkv_l, f1_l, h_l = S.qkv.unbind(0), S.f1.unbind(0), S.h.unbind(0)
        qkr_l = S.qkr.unbind(0)
        S.v3 = S.qkv[:, :, 2048:].view(nb, P, 16, 64).unbind(0)
        S.q3 = S.qkr[:, 0].unbind(0)
        S.k3 = S.qkr[:, 1].unbind(0)
        x1_l = self.wb_VX1[:, po:po + P].unbind(0)
        x2_l = self.wb_VX2[:, po:po + P].unbind(0)
        g_l = self.wb_VG[:, po:po + P].unbind(0)
        a_l = self.wb_VA[:, po:po + P].unbind(0)
        S.a3 = self.wb_VA[:, po:po + P].view(nb, P, 16, 64).unbind(0)
        o = torch.empty(P, 1024, dtype=BF16, device=dev)
        f2 = torch.empty(P, 1024, dtype=BF16, device=dev)
        o_p, f2_p = o.data_ptr(), f2.data_ptr()
        h_base, hmid_base, st_base = S.h.data_ptr(), S.hmid.data_ptr(), S.stats.data_ptr()
        qkv_base, qkr_base = S.qkv.data_ptr(), S.qkr.data_ptr()
        cos_p, sin_p = vm.cos.data_ptr(), vm.sin.data_ptr()
        rowb = P * 1024 * 2
        S.h0 = h0
        x_p, r_p = h0.data_ptr(), 0
        ds_in = {}
        cur = torch.cuda.current_stream() if chunk_evs is not None else None
        for b, B in enumerate(self.vblocks):
            if chunk_evs is not None and b > 0:
                cur.wait_event(chunk_evs[b])
            h_p = h_base + b * rowb if r_p else x_p
            sp = st_base + b * 16 * P
            x1 = x1_l[b]
            ln_fwd(P, (32, 4), st, x_p, r_p, h_p if r_p else 0, B.n1_p[0], B.n1_p[1], x1.data_ptr(), sp, sp + 4 * P, eps)
            if b - 1 in self.ds_idx:
                ds_in[b - 1] = h_l[b]
            qkv = qkv_l[b]
            fb(x1, B.qkv[0], B.qkv[2], qkv, st)
            qk_p = qkr_base + b * 4 * P * 1024
            vrope_fwd(4 * P, 256, st, qkv_base + b * P * 6144, cos_p, sin_p, qk_p, qk_p + 2 * P * 1024, P)
            _, S.lse[b], _, S.rng[b] = varlen_fwd(S.q3[b], S.k3[b], S.v3[b], S.a3[b], vm.cu, vm.cu, None, None, None, None,
                                                  vm.maxs, vm.maxs, 0.0, 0.125, False, False, -1, -1, 0.0, False, None)
            fb(a_l[b], B.proj[0], B.proj[2], o, st)
            hm_p = hmid_base + b * rowb
            x2 = x2_l[b]
            ln_fwd(P, (32, 4), st, h_p, o_p, hm_p, B.n2_p[0], B.n2_p[1], x2.data_ptr(), sp + 8 * P, sp + 12 * P, eps)
            f1 = f1_l[b]
            fb(x2, B.fc1[0], B.fc1[2], f1, st)
            g = g_l[b]
            gelu(f1, approximate="tanh", out=g)
            fb(g, B.fc2[0], B.fc2[2], f2, st, joint=False)
            x_p, r_p = hm_p, f2_p
        S.h_in_p = [h0.data_ptr()] + [h_base + b * rowb for b in range(1, nb)]
        if chunk_evs is not None:
            cur.wait_event(chunk_evs[-1])
        # main merger on the last block output bf16(h_mid + f2)
        sq = None if splits is None else [(a // 4, b_ // 4) for a, b_ in splits]
        img, S.msaved, h_last = self._merger_fwd(x_p, r_p, P, 0, self.merger, qo, st, splits_q=sq)
        if nb - 1 in self.ds_idx:
            ds_in[nb - 1] = h_last
        ds, S.dsaved = [], []
        for j, li in enumerate(self.ds_idx):
            o_j, sv, _ = self._merger_fwd(ds_in[li].data_ptr(), 0, P, 1 + j, self.ds_mergers[j], qo, st, keep=ds_in[li], splits_q=sq)
            ds.append(o_j)
            S.dsaved.append(sv)
        return img, ds, S

    def _vision_bwd(self, S, vm, po, qo, st):
        K = self.K
        ln_bwd, vrope_bwd = K.ln_bwd_1024, K.vrope_bwd
        varlen_bwd = _fa.varlen_bwd
        mm = torch.mm
        gelu_bwd = torch.ops.aten.gelu_backward.grad_input
        dev = self.dev
        P = vm.P
        nb = len(self.vblocks)
        det = self.fp_det
        dH_l = self.wb_VDF2[:, po:po + P].unbind(0)
        df1_l = self.wb_VDF1[:, po:po + P].unbind(0)
        dhm_l = self.wb_VDH[:, po:po + P].unbind(0)
        dqkv_l = self.wb_VDQKV[:, po:po + P].unbind(0)
        dv_l = self.wb_VDQKV[:, po:po + P, 2048:].view(nb, P, 16, 64).unbind(0)
        lp_base = self.wb_VLP[:, :, :, po:].data_ptr()
        lp_b, lp_k, lp_wb = (self.wb_VLP.stride(0) * 4, self.wb_VLP.stride(1) * 4, self.wb_VLP.stride(2) * 4)
        dg = torch.empty(P, 4096, dtype=BF16, device=dev)
        dx = torch.empty(P, 1024, dtype=BF16, device=dev)
        dattn = torch.empty(P, 16, 64, dtype=BF16, device=dev)
        dattn2 = dattn.view(P, 1024)
        dqkr = torch.empty(2, P, 16, 64, dtype=BF16, device=dev)
        dqr, dkr = dqkr[0], dqkr[1]
        dx_p, dq_p = dx.data_ptr(), dqkr.data_ptr()
        rowb = P * 1024 * 2
        hmid_base, st_base = S.hmid.data_ptr(), S.stats.data_ptr()
        cos_p, sin_p = vm.cos.data_ptr(), vm.sin.data_ptr()
        f1_l = S.f1.unbind(0)
        dpe = self.wb_DPE[po:po + P]
        # gradient of the last block output: main merger (+ deepstack merger if the last block feeds one)
        self._merger_bwd(0, S.msaved, self.merger, qo, po, dH_l[nb - 1], st)
        if (nb - 1) in self.ds_idx:
            j = self.ds_idx.index(nb - 1)
            self._merger_bwd(1 + j, S.dsaved[j], self.ds_mergers[j], qo, po, dH_l[nb - 1], st)
        for b in range(nb - 1, -1, -1):
            B = self.vblocks[b]
            dH = dH_l[b]
            mm(dH, B.fc2[0], out=dg)
            df1 = df1_l[b]
            gelu_bwd(dg, f1_l[b], approximate="tanh", grad_input=df1)
            mm(df1, B.fc1[0], out=dx)
            dh_mid = dhm_l[b]
            sp = st_base + b * 16 * P
            lpb = lp_base + b * lp_b
            ln_bwd(P, (32, 4), st, dx_p, hmid_base + b * rowb, sp + 8 * P, sp + 12 * P, B.n2_p[0], dH.data_ptr(), dh_mid.data_ptr(),
                   lpb + lp_k, lpb + lp_k + lp_wb)
            mm(dh_mid, B.proj[0], out=dattn2)
            dqkv = dqkv_l[b]
            varlen_bwd(dattn, S.q3[b], S.k3[b], S.v3[b], S.a3[b], S.lse[b], dqr, dkr, dv_l[b], vm.cu, vm.cu, None, vm.maxs, vm.maxs,
                       0.0, 0.125, False, False, -1, -1, 0.0, det, None, S.rng[b])
            vrope_bwd(4 * P, 256, st, dq_p, dq_p + 2 * P * 1024, cos_p, sin_p, dqkv.data_ptr(), P)
            mm(dqkv, B.qkv[0], out=dx)
            out = dH_l[b - 1] if b > 0 else dpe
            ln_bwd(P, (32, 4), st, dx_p, S.h_in_p[b], sp, sp + 4 * P, B.n1_p[0], dh_mid.data_ptr(), out.data_ptr(),
                   lpb, lpb + lp_wb)
            S.lse[b] = S.rng[b] = None
            if b > 0 and (b - 1) in self.ds_idx:
                j = self.ds_idx.index(b - 1)
                self._merger_bwd(1 + j, S.dsaved[j], self.ds_mergers[j], qo, po, out, st)
        return dpe

    def _merger_fwd(self, x_p, r_p, P, m, M, qo, st, keep=None, splits_q=None):
        """Merger m on the P vision tokens bf16(x + r) (r_p may be 0).  Returns (output, saved, h) where h
        is the materialised merger input."""
        K = self.K
        dev = self.dev
        nw, nb, _, _ = M.norm
        Q = P // 4
        xn = self.wb_MXN[m, qo:qo + Q]
        stats = torch.empty(2, P, dtype=F32, device=dev)
        sp = stats.data_ptr()
        if r_p:
            h = torch.empty(P, 1024, dtype=BF16, device=dev)
            h_p = h.data_ptr()
        else:
            h = keep
            h_p = x_p
        if M.post:
            assert not r_p
            K.ln_fwd_4096(Q, (32, 4), st, x_p, 0, 0, nw.data_ptr(), nb.data_ptr(), xn.data_ptr(), sp, sp + 4 * Q, self.vis_ln_eps)
        else:
            K.ln_fwd_1024(P, (32, 4), st, x_p, r_p, h_p if r_p else 0, nw.data_ptr(), nb.data_ptr(), xn.data_ptr(), sp, sp + 4 * P,
                          self.vis_ln_eps)
        f1 = torch.empty(Q, M.fc1[0].shape[0], dtype=BF16, device=dev)
        if splits_q is None:
            self.lt.fwd_bias(xn, M.fc1[0], M.fc1[2], f1, st)
        elif not self.lt.fwd_bias_joint(xn, M.fc1[0], M.fc1[2], f1, st):
            for q0, q1 in splits_q:
                self.lt.fwd_bias(xn[q0:q1], M.fc1[0], M.fc1[2], f1[q0:q1], st)
        a = self.wb_MA[m, qo:qo + Q]
        torch._C._nn.gelu(f1, out=a)
        if splits_q is None:
            out = torch.addmm(M.fc2[2], a, M.fc2[1])
        else:
            out = torch.empty(Q, M.fc2[0].shape[0], dtype=BF16, device=dev)
            for q0, q1 in splits_q:
                torch.addmm(M.fc2[2], a[q0:q1], M.fc2[1], out=out[q0:q1])
        return out, (h_p, h, stats, f1), h

    def _merger_bwd(self, m, S, M, qo, po, out, st):
        """Backward of merger m (output gradient in wb_MDOUT[m]).  The input gradient is written to `out`
        (main merger) or added to it in place (deepstack mergers)."""
        K = self.K
        (h_p, h, stats, f1) = S
        sp = stats.data_ptr()
        Q = f1.shape[0]
        P = 4 * Q
        dout = self.wb_MDOUT[m, qo:qo + Q]
        da = torch.mm(dout, M.fc2[0])
        df1 = self.wb_MDF1[m, qo:qo + Q]
        torch.ops.aten.gelu_backward.grad_input(da, f1, grad_input=df1)
        dxn = torch.mm(df1, M.fc1[0])
        lp = self.wb_MLP[m]
        wp, bp = lp[0, po * 1024:].data_ptr(), lp[1, po * 1024:].data_ptr()
        if M.post:
            K.ln_bwd_4096(Q, (32, 4), st, dxn.data_ptr(), h_p, sp, sp + 4 * Q, M.norm[0].data_ptr(), out.data_ptr(),
                          out.data_ptr(), wp, bp)
        else:
            K.ln_bwd_1024(P, (32, 4), st, dxn.data_ptr(), h_p, sp, sp + 4 * P, M.norm[0].data_ptr(), 0,
                          out.data_ptr(), wp, bp)

    # ------------------------------------------------------------------ LLM
    def _llm_views(self, T, to):
        """Per-micro-batch tensors for all decoder layers, allocated in bulk and split with unbind (much
        cheaper on the host than per-layer allocation / slicing)."""
        dev = self.dev
        L = len(self.layers)
        V = _NS()
        V.T = T
        V.s = torch.empty(L, T, 2048, dtype=BF16, device=dev)          # layer inputs (layers >= 1)
        V.hmid = torch.empty(L, T, 2048, dtype=BF16, device=dev)
        V.r = torch.empty(L, 2, T, dtype=F32, device=dev)              # rstd of the two RMSNorms
        V.rqk = torch.empty(L, T, 24, dtype=F32, device=dev)           # rstd of q/k norms ([T,16] then [T,8])
        V.qkv = torch.empty(L, T, 4096, dtype=BF16, device=dev)
        V.qr = torch.empty(L, T, 16, 128, dtype=BF16, device=dev)
        V.kr = torch.empty(L, T, 8, 128, dtype=BF16, device=dev)
        V.gu = torch.empty(L, T, 12288, dtype=BF16, device=dev)
        V.q_out = V.qkv[:, :, :2048].unbind(0)
        V.k_out = V.qkv[:, :, 2048:3072].unbind(0)
        V.v_out = V.qkv[:, :, 3072:].unbind(0)
        V.v3 = V.qkv[:, :, 3072:].view(L, T, 8, 128).unbind(0)
        V.qr_l = V.qr.unbind(0)
        V.kr_l = V.kr.unbind(0)
        V.g_out = V.gu[:, :, :6144].unbind(0)
        V.u_out = V.gu[:, :, 6144:].unbind(0)
        V.y1 = self.wb_Y1[:, to:to + T].unbind(0)
        V.attn = self.wb_A[:, to:to + T].unbind(0)
        V.attn3 = self.wb_A[:, to:to + T].view(L, T, 16, 128).unbind(0)
        V.y2 = self.wb_Y2[:, to:to + T].unbind(0)
        V.m = self.wb_M[:, to:to + T].unbind(0)
        V.o = torch.empty(T, 2048, dtype=BF16, device=dev)
        V.d = torch.empty(T, 2048, dtype=BF16, device=dev)
        V.lse = [None] * L
        V.rng = [None] * L
        return V

    def _llm_fwd(self, h0, tm, V, cosb, sinb, ds, st, layer_evs=None, r0=0, TV=None, P=None):
        """Forward of one micro-batch (tm.T rows) stored at rows r0.. of the TV-row buffers V / cosb / sinb (h0 is
        a pointer to the micro-batch's first input row).  With P (pair state) the final-norm state goes to P."""
        K = self.K
        rms_fwd, qk_fwd, swiglu_fwd, rows_add = K.rms_fwd, K.qk_fwd, K.swiglu_fwd, K.rows_add
        varlen_fwd = _fa.varlen_fwd
        mm = torch.mm
        lt_fwd = self.lt.fwd
        T = tm.T
        TV = T if TV is None else TV
        cu, maxs = tm.cu, tm.maxs
        scale = self.hd ** -0.5
        eps = self.eps
        g8 = (T + 7) // 8
        gsw = (T * 6144 // 8 + 255) // 256
        rowb = TV * 2048 * 2                     # bytes per layer of a [TV, 2048] bf16 buffer
        s_base, hmid_base = V.s.data_ptr() + r0 * 4096, V.hmid.data_ptr() + r0 * 4096
        r_base, rqk_base = V.r.data_ptr(), V.rqk.data_ptr()
        qkv_base, qr_base, kr_base, gu_base = V.qkv.data_ptr(), V.qr.data_ptr(), V.kr.data_ptr(), V.gu.data_ptr()
        cos_p, sin_p = cosb.data_ptr() + r0 * 256, sinb.data_ptr() + r0 * 256
        o = torch.empty(T, 2048, dtype=BF16, device=self.dev)
        d = torch.empty(T, 2048, dtype=BF16, device=self.dev)
        o_p, d_p = o.data_ptr(), d.data_ptr()
        n_ds = len(ds)
        x_p, res_p = (h0 if isinstance(h0, int) else h0.data_ptr()), 0
        h0_p = x_p
        rs = slice(r0, r0 + T)
        cur = torch.cuda.current_stream() if layer_evs is not None else None
        per_w = layer_evs is not None and len(layer_evs) == 1 + 4 * len(self.layers)
        for i, L in enumerate(self.layers):
            if layer_evs is not None:
                cur.wait_event(layer_evs[1 + 4 * i] if per_w else layer_evs[1 + i])
            s_p = s_base + i * rowb if i > 0 else x_p
            r1_p = r_base + (i * 2 * TV + r0) * 4
            y1 = V.y1[i][rs]
            rms_fwd(g8, 256, st, x_p, res_p, s_p if res_p else 0, L.w_in_p, y1.data_ptr(), r1_p, eps, T)
            if i == 0:
                s_p = x_p
            mm(y1, L.Wq_t, out=V.q_out[i][rs])
            mm(y1, L.Wk_t, out=V.k_out[i][rs])
            mm(y1, L.Wv_t, out=V.v_out[i][rs])
            rq_p = rqk_base + i * 96 * TV + r0 * 64
            rk_p = rqk_base + i * 96 * TV + 64 * TV + r0 * 32
            qk_fwd(3 * T, 256, st, qkv_base + (i * TV + r0) * 8192, cos_p, sin_p, L.wqn_p, L.wkn_p, qr_base + (i * TV + r0) * 4096,
                   kr_base + (i * TV + r0) * 2048, rq_p, rk_p, T, eps)
            _, lse_i, _, V.rng[i] = varlen_fwd(V.qr_l[i][rs], V.kr_l[i][rs], V.v3[i][rs], V.attn3[i][rs], cu, cu, None, None, None,
                                               None, maxs, maxs, 0.0, scale, False, True, -1, -1, 0.0, False, None)
            if P is None:
                V.lse[i] = lse_i
            else:
                V.lse_buf[i][:, rs].copy_(lse_i)
            if per_w:
                cur.wait_event(layer_evs[2 + 4 * i])
            mm(V.attn[i][rs], L.Wo_t, out=o)
            hm_p = hmid_base + i * rowb
            y2 = V.y2[i][rs]
            rms_fwd(g8, 256, st, s_p, o_p, hm_p, L.w_post_p, y2.data_ptr(), r1_p + 4 * TV, eps, T)
            if per_w:
                cur.wait_event(layer_evs[3 + 4 * i])
            lt_fwd(y2, L.Wg, V.g_out[i][rs], st)
            lt_fwd(y2, L.Wu, V.u_out[i][rs], st)
            m = V.m[i][rs]
            swiglu_fwd(gsw, 256, st, gu_base + (i * TV + r0) * 24576, m.data_ptr(), T, 6144)
            if per_w:
                cur.wait_event(layer_evs[4 + 4 * i])
            lt_fwd(m, L.Wd, d, st)
            if i < n_ds:
                s_next_p = s_base + (i + 1) * rowb
                torch.add(V.hmid[i][rs], d, out=V.s[i + 1][rs])
                rows_add(tm.n_img, 256, st, s_next_p, tm.img_pos.data_ptr(), ds[i].data_ptr())
                x_p, res_p = s_next_p, 0
                # the next layer's input is already materialised in V.s[i + 1]
            else:
                x_p, res_p = hm_p, d_p
        if P is not None:
            # final norm state into the pair buffers (the last decoder layer never adds deepstack features)
            assert res_p
            rms_fwd(g8, 256, st, x_p, res_p, P.s_f.data_ptr() + r0 * 4096, self.w_final.data_ptr(), P.hf.data_ptr() + r0 * 4096,
                    P.rf.data_ptr() + r0 * 4, eps, T)
            return None
        V.s_in_p = [h0_p] + [s_base + i * rowb for i in range(1, len(self.layers))]
        dev = self.dev
        s_f = torch.empty(T, 2048, dtype=BF16, device=dev)
        hf = torch.empty(T, 2048, dtype=BF16, device=dev)
        rf = torch.empty(T, dtype=F32, device=dev)
        if res_p:
            rms_fwd(g8, 256, st, x_p, res_p, s_f.data_ptr(), self.w_final.data_ptr(), hf.data_ptr(), rf.data_ptr(), eps, T)
        else:
            s_f = None
            rms_fwd(g8, 256, st, x_p, 0, 0, self.w_final.data_ptr(), hf.data_ptr(), rf.data_ptr(), eps, T)
        return (s_f.data_ptr() if s_f is not None else x_p, rf, hf, s_f)

    def _llm_bwd(self, tm, V, to, cosb, sinb, st, after_layer=None):
        """Backward through all decoder layers.  The gradient w.r.t. the last layer's output is in
        wb_DS[L-1]; layer i's input gradient goes to wb_DS[i-1] (wb_DH0 for the first layer)."""
        K = self.K
        rms_bwd, qk_bwd, swiglu_bwd = K.rms_bwd, K.qk_bwd, K.swiglu_bwd
        varlen_bwd = _fa.varlen_bwd
        mm = torch.mm
        dev = self.dev
        T = tm.T
        nL = len(self.layers)
        g8 = (T + 7) // 8
        gsw = (T * 6144 // 8 + 255) // 256
        scale = self.hd ** -0.5
        det = self.fp_det
        cu, maxs = tm.cu, tm.maxs
        cos_p, sin_p = cosb.data_ptr(), sinb.data_ptr()
        dS_l = self.wb_DS[:, to:to + T].unbind(0)
        dgu_l = self.wb_DGU[:, to:to + T].unbind(0)
        dh_l = self.wb_DH[:, to:to + T].unbind(0)
        dqkv_l = self.wb_DQKV[:, to:to + T].unbind(0)
        dv_l = self.wb_DQKV[:, to:to + T, 3072:].view(nL, T, 8, 128).unbind(0)
        rp_post = self.wb_RP[:, 0, to:to + T].data_ptr()
        rp_in = self.wb_RP[:, 1, to:to + T].data_ptr()
        rp_stride = self.wb_RP.stride(0) * 4
        qp_base = self.wb_QP[:, 2 * to:].data_ptr()
        qp_stride = self.wb_QP.stride(0) * 4
        kp_base = self.wb_KP[:, to:].data_ptr()
        kp_stride = self.wb_KP.stride(0) * 4
        dm = torch.empty(T, 6144, dtype=BF16, device=dev)
        dy = torch.empty(T, 2048, dtype=BF16, device=dev)
        dattn = torch.empty(T, 16, 128, dtype=BF16, device=dev)
        dattn2 = dattn.view(T, 2048)
        dqr = torch.empty(T, 16, 128, dtype=BF16, device=dev)
        dkr = torch.empty(T, 8, 128, dtype=BF16, device=dev)
        dm_p, dy_p, dqr_p, dkr_p = dm.data_ptr(), dy.data_ptr(), dqr.data_ptr(), dkr.data_ptr()
        rowb = T * 2048 * 2
        hmid_base, r_base, rqk_base = V.hmid.data_ptr(), V.r.data_ptr(), V.rqk.data_ptr()
        qkv_base, gu_base = V.qkv.data_ptr(), V.gu.data_ptr()
        dh0 = self.wb_DH0[to:to + T]
        lt = self.lt.mm
        for i in range(nL - 1, -1, -1):
            L = self.layers[i]
            dS = dS_l[i]
            lt(dS, L.Wd, dm, st)
            dgu = dgu_l[i]
            swiglu_bwd(gsw, 256, st, dm_p, gu_base + i * T * 24576, dgu.data_ptr(), T, 6144)
            lt(dgu, L.Wgu, dy, st)
            dh_mid = dh_l[i]
            r1_p = r_base + i * 8 * T
            rms_bwd(g8, 256, st, dy_p, hmid_base + i * rowb, r1_p + 4 * T, L.w_post_p, dS.data_ptr(), dh_mid.data_ptr(),
                    rp_post + i * rp_stride, T)
            lt(dh_mid, L.Wo, dattn2, st)
            dqkv = dqkv_l[i]
            varlen_bwd(dattn, V.qr_l[i], V.kr_l[i], V.v3[i], V.attn3[i], V.lse[i], dqr, dkr, dv_l[i], cu, cu, None, maxs, maxs,
                       0.0, scale, False, True, -1, -1, 0.0, det, None, V.rng[i])
            rq_p = rqk_base + i * 96 * T
            qk_bwd(3 * T, 256, st, dqr_p, dkr_p, qkv_base + i * T * 8192, cos_p, sin_p, L.wqn_p, L.wkn_p, rq_p, rq_p + 64 * T,
                   dqkv.data_ptr(), qp_base + i * qp_stride, kp_base + i * kp_stride)
            lt(dqkv, L.Wqkv, dy, st)
            dS_in = dS_l[i - 1] if i > 0 else dh0
            rms_bwd(g8, 256, st, dy_p, V.s_in_p[i], r1_p, L.w_in_p, dh_mid.data_ptr(), dS_in.data_ptr(), rp_in + i * rp_stride, T)
            V.lse[i] = V.rng[i] = None
            if after_layer is not None:
                after_layer(i)

    # ------------------------------------------------------------------ one micro-batch
    def supports(self, inputs):
        return inputs.get("pixel_values_videos") is None and inputs.get("video_grid_thw") is None

    def skip_microbatch(self):
        """Advance the accumulation window past a micro-batch handled elsewhere (reference path)."""
        ctx = self._ctx
        i = ctx.next
        ctx.next += 1
        caller = torch.cuda.current_stream()
        hp = self._hp_stream()
        ev = torch.cuda.Event()
        ev.record(caller)
        hp.wait_event(ev)
        with torch.no_grad(), torch.cuda.stream(hp):
            gi = ctx.group_of[i]
            if i == ctx.groups[gi][-1]:
                self._finish_group(ctx, gi)
        ev = torch.cuda.Event()
        ev.record(hp)
        caller.wait_event(ev)
        if ctx.next == ctx.n:
            self._ctx = None

    # ------------------------------------------------------------------ micro-batch schedule
    # The vision tower of a micro-batch only depends on its own pixels and on the (fixed within the
    # window) weights, so it runs on a side stream: while the main stream computes micro-batch i's
    # language-model forward/backward, the side stream computes the vision backward of micro-batch
    # i-1 and the vision forward of micro-batch i+1.  Each micro-batch's computation is unchanged.
    def _side_stream(self):
        s = getattr(self, "_side", None)
        if s is None:
            lo, hi = torch.cuda.Stream.priority_range()
            # one level above the lowest priority (used by the optimizer kernels on the caller stream) so that
            # the next window's first vision forward pass is not starved by the AdamW sweep
            s = self._side = torch.cuda.Stream(device=self.dev, priority=max(hi, lo - 1))
        return s

    def _hp_stream(self):
        """High-priority stream for the critical path (language-model forward/backward of each micro-batch,
        end-of-window work); off-critical-path work (vision tower of neighbouring micro-batches, the
        weight-gradient GEMMs) runs on the low-priority side stream and fills idle SMs."""
        s = getattr(self, "_hp", None)
        if s is None:
            lo, hi = torch.cuda.Stream.priority_range()
            s = self._hp = torch.cuda.Stream(device=self.dev, priority=hi)
        return s

    def _pack_pe_weight(self, st):
        if self.pe_fast:
            n = self.pe_N * self.pe_S
            self.K.pe_pack((n + 255) // 256, 256, st, self.pe_conv_w.data_ptr(), self.pe_Wp.data_ptr(), self.pe_N, self.pe_C,
                           self.pe_S)

    def _patch_embed(self, pv, P, st):
        """Conv3d patch embedding (kernel = stride) of the P pixel rows in pv [P, C*S] (current stream = st)."""
        if self.pe_fast and self.lt.enabled:
            xp = torch.empty(P, self.pe_S * 8, dtype=BF16, device=self.dev)
            self.K.pe_pack((P * self.pe_S + 255) // 256, 256, st, pv.data_ptr(), xp.data_ptr(), P, self.pe_C, self.pe_S)
            out = torch.empty(P, self.pe_N, dtype=BF16, device=self.dev)
            if self.lt.pe_gemm(xp, self.pe_Wp, out, st):
                return out.add_(self.pe_b)          # bias added after rounding, as in the convolution path
        pv5 = pv.view(P, *self.pe_conv_w.shape[1:])
        return torch.nn.functional.conv3d(pv5, self.pe_conv_w, self.pe_b, stride=self.pe_stride).view(P, -1)

    def _vis_fwd_phase(self, inputs, offs, chunk_evs=None):
        """Vision tower of one micro-batch (dict) or of consecutive micro-batches of a group (list; offs of the
        first one), on the side stream."""
        imgs = [x for x in (inputs if isinstance(inputs, list) else [inputs]) if x.get("pixel_values") is not None]
        if not imgs:
            return None
        to, po, ro = offs
        side = self._side_stream()
        K = self.K
        dev = self.dev
        rec = _NS()
        with torch.cuda.stream(side):
            st = side.cuda_stream
            grids = [tuple(int(v) for v in g) for x in imgs for g in x["image_grid_thw"].tolist()]
            vm = self._vision_meta(grids)
            P = vm.P
            qo = po // 4
            pv = self.wb_PV[po:po + P]
            splits, r = [], 0
            for x in imgs:
                n = x["pixel_values"].shape[0]
                pv[r:r + n].copy_(x["pixel_values"].to(dev, non_blocking=True))
                splits.append((r, r + n))
                r += n
            assert r == P
            splits = splits if len(splits) > 1 else None
            if splits is None or (self.pe_fast and self.lt.enabled):
                pe = self._patch_embed(pv, P, st)          # per-row GEMM (identical rows for any P)
            else:
                pe = torch.cat([self._patch_embed(pv[a:b_], b_ - a, st) for a, b_ in splits])
            h = torch.empty(P, 1024, dtype=BF16, device=dev)
            K.posemb_fwd(P, 128, st, pe.data_ptr(), self.pos_E.data_ptr(), vm.idx.data_ptr(), vm.wts.data_ptr(), h.data_ptr(), P)
            rec.img, rec.ds, rec.vS = self._vision_fwd(h, vm, po, qo, st, chunk_evs, splits)
            del h, pe
            rec.ev = torch.cuda.Event()
            rec.ev.record(side)
        rec.vm, rec.P, rec.po, rec.qo = vm, P, po, qo
        return rec

    def _vis_bwd_phase(self, rec, ev_llm):
        side = self._side_stream()
        K = self.K
        with torch.cuda.stream(side):
            side.wait_event(ev_llm)
            st = side.cuda_stream
            self._vision_bwd(rec.vS, rec.vm, rec.po, rec.qo, st)
            rec.vS = None
            vm, po, P = rec.vm, rec.po, rec.P
            K.posemb_bwd(vm.nuniq, 128, st, self.wb_DPE[po:po + P].data_ptr(), vm.uniq.data_ptr(), vm.segptr.data_ptr(),
                         vm.ent_p.data_ptr(), vm.ent_w.data_ptr(), self.pos_gE.data_ptr())
            ev = torch.cuda.Event()
            ev.record(side)
        return ev

    def _issue_pending_vbwd(self, ctx):
        if ctx.pending_vb:
            pend = ctx.pending_vb
            ctx.pending_vb = None
            for rec, ev_llm in pend:
                ctx.side_ev = ctx.vb_ev = self._vis_bwd_phase(rec, ev_llm)

    def _finish_group(self, ctx, gi):
        first = ctx.first
        main = torch.cuda.current_stream()
        if ctx.llm_flushed:
            # language-model weight gradients were formed on the side stream during the last backward;
            # the last micro-batch's vision backward runs here on the main stream
            # Both streams add to pos_gE. Join prior vision work before the
            # last backward (or the flush if this micro-batch has no image).
            if ctx.vb_ev is not None:
                main.wait_event(ctx.vb_ev)
            if ctx.pending_vb:
                pend = ctx.pending_vb
                ctx.pending_vb = None
                for rec, _ in pend:
                    self._vis_bwd_main(rec)
            ctx.llm_flushed = False
        else:
            self._issue_pending_vbwd(ctx)
            self._flush_llm(gi, first)      # independent of the vision backward still running on the side stream
        final = ctx.final_flush and gi == len(ctx.groups) - 1
        norm_events = getattr(ctx, "norm_events", None) or []
        ctx.norm_events = []
        if final and norm_events:
            # Prior vision work has joined above. LLM weight gradients can still overlap.
            self._flush_vision(gi, first)
            st = main.cuda_stream
            for k, ev in norm_events:
                main.wait_event(ev)
                self.norm_range(k, st)
            if ctx.side_ev is not None:
                main.wait_event(ctx.side_ev)
                ctx.side_ev = None
            self.norm_range(0, st)
            ctx.first = False
            return
        if ctx.side_ev is not None:
            main.wait_event(ctx.side_ev)
            ctx.side_ev = None
        self._flush_vision(gi, first)
        if gi + 1 < len(ctx.groups):
            # The next group's side-stream forward reuses wb_* from offset
            # zero. Its writes must follow every read in this group's flush.
            self._side_stream().wait_event(main.record_event())
        ctx.first = False

    @staticmethod
    def _record_stream(obj, stream, seen=None):
        """Mark every tensor reachable from obj as used on `stream` (caching-allocator safety for tensors
        allocated on the side stream and consumed on another one)."""
        if seen is None:
            seen = set()
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            obj.record_stream(stream)
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                FastQwen3VL._record_stream(x, stream, seen)
        elif isinstance(obj, _NS):
            for x in vars(obj).values():
                FastQwen3VL._record_stream(x, stream, seen)

    def _vis_bwd_main(self, rec):
        main = torch.cuda.current_stream()
        self._record_stream(rec.vS, main)
        st = main.cuda_stream
        self._vision_bwd(rec.vS, rec.vm, rec.po, rec.qo, st)
        rec.vS = None
        vm, po, P = rec.vm, rec.po, rec.P
        self.K.posemb_bwd(vm.nuniq, 128, st, self.wb_DPE[po:po + P].data_ptr(), vm.uniq.data_ptr(), vm.segptr.data_ptr(),
                          vm.ent_p.data_ptr(), vm.ent_w.data_ptr(), self.pos_gE.data_ptr())

    loss_ready = True     # False while the returned loss is a placeholder completed by the next micro-batch

    def train_microbatch(self, inputs, gas):
        """Forward + backward of one micro-batch.  Activation gradients are computed immediately; weight
        gradients are formed when the accumulation window closes (see begin_update).  Returns the
        (detached) loss divided by `gas`, as the reference training_step does."""
        standalone = getattr(self, "_ctx", None) is None
        if standalone:
            self.begin_update([inputs], accumulate=True)
        caller = torch.cuda.current_stream()
        hp = self._hp_stream()
        with torch.cuda.stream(hp):
            loss = self._train_microbatch_hp(inputs, gas)
        ev = torch.cuda.Event()
        ev.record(hp)
        caller.wait_event(ev)
        loss.record_stream(caller)
        return loss

    def _train_microbatch_hp(self, inputs, gas):
        ctx = self._ctx
        i = ctx.next
        ctx.next += 1
        with torch.no_grad():
            self.fp_det = torch.are_deterministic_algorithms_enabled()
            gi = ctx.group_of[i]
            grp = ctx.groups[gi]
            k = grp.index(i)
            if ctx.pairing:
                # pairs of micro-batches: one vision forward / backward pass and one language-model backward
                # pass per pair; the next pair's vision forward is issued one pair ahead on the side stream
                if ctx.pair is None:
                    self._issue_pending_vbwd(ctx)
                    members = grp[k:k + 2]
                    P = ctx.pair = self._pair_begin(ctx, members)
                    if ("pair", members[0]) in ctx.vis_fwd:
                        P.rec = ctx.vis_fwd.pop(("pair", members[0]))
                    else:
                        P.rec = self._vis_fwd_phase([ctx.batches[j] for j in members], ctx.offs[members[0]])
                    nxt = grp[k + 2:k + 4]
                    if nxt:
                        ctx.vis_fwd[("pair", nxt[0])] = self._vis_fwd_phase([ctx.batches[j] for j in nxt], ctx.offs[nxt[0]])
                P = ctx.pair
                if len(P.members) > 1 and self.joint_forward:
                    if i == P.members[0]:
                        self._llm_forward_joint(P, gas, P.rec)
                    loss = P.losses[i]
                else:
                    loss = self._llm_forward(inputs, gas, ctx.offs[i], P.rec, P, i)
                if i == P.members[-1]:
                    hooks = self._flush_hooks(ctx, gi) if (i == grp[-1] and self.overlap_flush) else None
                    ev_llm = self._llm_backward(P, hooks)
                    ctx.pending_vb = [(P.rec, ev_llm)] if P.rec is not None else None
                    ctx.pair = None
            else:
                rec = ctx.vis_fwd.pop(i, None)
                if rec is None:
                    rec = self._vis_fwd_phase(inputs, ctx.offs[i])
                # previous micro-batch's vision backward, and the next micro-batch's vision forward (same
                # window group), are issued on the side stream before this micro-batch's language model
                self._issue_pending_vbwd(ctx)
                if k + 1 < len(grp):
                    j = grp[k + 1]
                    if ctx.ok[j] and ctx.batches[j].get("pixel_values") is not None:
                        ctx.vis_fwd[j] = self._vis_fwd_phase(ctx.batches[j], ctx.offs[j])
                hooks = self._flush_hooks(ctx, gi) if (i == grp[-1] and self.overlap_flush) else None
                loss, ev_llm = self._llm_phase(inputs, gas, ctx.offs[i], rec, hooks)
                if rec is not None:
                    ctx.pending_vb = [(rec, ev_llm)]
            if i == grp[-1]:
                self._finish_group(ctx, gi)
        if ctx.next == ctx.n:
            self._ctx = None
        return loss

    overlap_flush = True

    def _flush_hooks(self, ctx, gi):
        """Callbacks issuing the window's language-model weight-gradient pass on the side stream, layer by
        layer, right after the main stream has issued the corresponding part of the last backward."""
        side = self._side_stream()
        first = ctx.first
        ctx.llm_flushed = True

        def run_after(fn):
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                side.wait_event(ev)
                fn(side.cuda_stream)
                done = torch.cuda.Event()
                done.record(side)
            ctx.side_ev = done

        final = ctx.final_flush and gi == len(ctx.groups) - 1
        ctx.norm_events = []

        def layer(l, st):
            self._flush_llm_layer(gi, first, l, st)

        def embed(st):
            self._flush_llm_embed(gi, st)
        hooks = _NS()
        hooks.after_head = lambda: run_after(lambda st: self._flush_llm_head(gi, first, st))

        def after_layer(l):
            run_after(lambda st: layer(l, st))
            if final:
                ctx.norm_events.append((2 + l, ctx.side_ev))

        def after_embed():
            run_after(embed)
            if final:
                ctx.norm_events.append((1, ctx.side_ev))
        hooks.after_layer = after_layer
        hooks.after_embed = after_embed
        return hooks

    # ------------------------------------------------------------------ pairs of micro-batches
    # The language-model backward of two consecutive micro-batches of a window runs as one pass over their
    # concatenated rows: each micro-batch's forward pass and loss are computed exactly as on its own, the
    # backward GEMMs see twice the rows (better tile occupancy, one read of the output embedding per pair) and
    # attention keeps each sequence separate (cu_seqlens).  The weight gradients are formed over the whole window
    # as before.
    pair_backward = True
    joint_forward = True

    def _pair_begin(self, ctx, members):
        P = _NS()
        P.members = members
        Ts = [ctx.sizes[i][0] for i in members]
        P.TV = TV = sum(Ts)
        P.r0, r = {}, 0
        for i, T in zip(members, Ts):
            P.r0[i] = r
            r += T
        o0 = ctx.offs[members[0]]
        P.to, P.qo, P.ro = o0[0], o0[1] // 4, o0[2]
        for a, b in zip(members, members[1:]):          # consecutive rows of the window buffers
            assert ctx.offs[b][0] == ctx.offs[a][0] + ctx.sizes[a][0] and ctx.offs[b][2] == ctx.offs[a][2] + ctx.sizes[a][2]
            assert ctx.offs[b][1] == ctx.offs[a][1] + ctx.sizes[a][1]
        dev = self.dev
        P.V = self._llm_views(TV, P.to)
        P.V.lse_buf = torch.empty(len(self.layers), self.nh, TV, dtype=F32, device=dev)
        P.cosb = torch.empty(TV, 128, dtype=BF16, device=dev)
        P.sinb = torch.empty(TV, 128, dtype=BF16, device=dev)
        P.h0 = torch.empty(TV, 2048, dtype=BF16, device=dev)
        P.s_f = torch.empty(TV, 2048, dtype=BF16, device=dev)
        P.hf = torch.empty(TV, 2048, dtype=BF16, device=dev)
        P.rf = torch.empty(TV, dtype=F32, device=dev)
        P.tms, P.recs, P.n_ds = [], [], 0
        # the output-embedding GEMM of a pair runs once over both micro-batches' target rows (bitwise the same
        # logits: every row is computed independently with the same reduction order), within the verified sizes
        P.joint_head = len(members) == 2 and sum(ctx.sizes[i][2] for i in members) <= 512
        P.heads = []
        P.loss_ph = None
        return P

    def _llm_forward(self, inputs, gas, offs, rec, P, i):
        """Forward pass and loss of micro-batch i (rows P.r0[i].. of the pair); the CE gradient of its logits is
        left in the window buffer for the pair's backward."""
        to, po, ro = offs
        K = self.K
        dev = self.dev
        main = torch.cuda.current_stream()
        st = main.cuda_stream
        tm = self._text_meta(inputs, to)
        T = tm.T
        r0 = P.r0[i]
        pos = inputs["position_ids"].to(dev, non_blocking=True)
        ds = []
        img = None
        if tm.n_img > 0:
            assert rec is not None, "image tokens without image features"
            q0 = po // 4 - rec.qo                    # this micro-batch's rows of the pair's image features
            assert 0 <= q0 and q0 + tm.n_img <= rec.img.shape[0], "image features and image tokens do not match"
            main.wait_event(rec.ev)
            rec.img.record_stream(main)
            for d_ in rec.ds:
                d_.record_stream(main)
            img = rec.img[q0:q0 + tm.n_img]
            ds = [d_[q0:q0 + tm.n_img] for d_ in rec.ds]
        K.rope_tab(T, 64, st, pos.data_ptr(), self.text_inv_freq.data_ptr(), P.cosb.data_ptr() + r0 * 256,
                   P.sinb.data_ptr() + r0 * 256, T, pos.stride(0))
        h0_p = P.h0.data_ptr() + r0 * 4096
        ctx = self._ctx
        layer_evs = ctx.layer_evs if ctx is not None else None
        if layer_evs is not None:
            ctx.layer_evs = None
            main.wait_event(layer_evs[0])        # embedding rows updated
        K.embed_fwd(T, 256, st, tm.ids.data_ptr(), tm.rank.data_ptr(), self.E.data_ptr(),
                    img.data_ptr() if img is not None else 0, h0_p)
        self._llm_fwd(h0_p, tm, P.V, P.cosb, P.sinb, ds, st, layer_evs, r0=r0, TV=P.TV, P=P)
        # ---------------- loss (only rows with a target)
        R = tm.R
        torch.index_select(P.hf[r0:r0 + T], 0, tm.rows, out=self.wb_HFR[ro:ro + R])
        P.tms.append(tm)
        P.n_ds = max(P.n_ds, len(ds))
        P.heads.append((ro, R, tm, gas))
        if P.joint_head and i != P.members[-1]:
            # logits and loss of this micro-batch are formed together with the next one's (placeholder)
            P.loss_ph = torch.empty((), dtype=F32, device=dev)
            self.loss_ready = False
            return P.loss_ph
        heads = P.heads if P.joint_head else P.heads[-1:]
        r_lo, R_all = heads[0][0], sum(h[1] for h in heads)
        self.lt.head_fwd(self.wb_HFR[r_lo:r_lo + R_all], self.E, self.wb_DLOG[r_lo:r_lo + R_all], st)
        losses = []
        for ro_j, R_j, tm_j, gas_j in heads:
            n_valid = torch.full((1,), float(R_j), dtype=F32, device=dev)
            cval = torch.full((1,), 1.0 / gas_j, dtype=F32, device=dev) / n_valid
            logits = self.wb_DLOG[ro_j:ro_j + R_j]
            loss_rows = torch.empty(R_j, dtype=F32, device=dev)
            K.ce_fwd_bwd(R_j, 1024, st, logits.data_ptr(), tm_j.tgts.data_ptr(), loss_rows.data_ptr(), self.V, cval.data_ptr())
            losses.append(loss_rows.sum() / n_valid[0] / gas_j)
        if len(losses) > 1:
            P.loss_ph.copy_(losses[0])
        self.loss_ready = True
        return losses[-1]

    def _llm_fwd_joint(self, P, mems, st, layer_evs=None):
        """Forward through the decoder layers of all micro-batches of pair P at once (rows 0..TV of the pair
        buffers).  Row-wise kernels and attention (one sequence per micro-batch) run over all rows; the
        projection GEMMs run per micro-batch on its rows, as when it runs alone, so every row is bitwise the
        same.  mems: per member (r0, tm, ds_rows)."""
        K = self.K
        rms_fwd, qk_fwd, swiglu_fwd, rows_add = K.rms_fwd, K.qk_fwd, K.swiglu_fwd, K.rows_add
        varlen_fwd = _fa.varlen_fwd
        mm = torch.mm
        lt_fwd = self.lt.fwd
        V = P.V
        TV = P.TV
        cu, maxs = P.cu, P.maxs
        scale = self.hd ** -0.5
        eps = self.eps
        g8 = (TV + 7) // 8
        gsw = (TV * 6144 // 8 + 255) // 256
        rowb = TV * 2048 * 2
        s_base, hmid_base = V.s.data_ptr(), V.hmid.data_ptr()
        r_base, rqk_base = V.r.data_ptr(), V.rqk.data_ptr()
        qkv_base, qr_base, kr_base, gu_base = V.qkv.data_ptr(), V.qr.data_ptr(), V.kr.data_ptr(), V.gu.data_ptr()
        cos_p, sin_p = P.cosb.data_ptr(), P.sinb.data_ptr()
        o = torch.empty(TV, 2048, dtype=BF16, device=self.dev)
        d = torch.empty(TV, 2048, dtype=BF16, device=self.dev)
        o_p, d_p = o.data_ptr(), d.data_ptr()
        n_ds = P.n_ds
        rss = [slice(r0, r0 + tm.T) for r0, tm, _ in mems]
        Ts = [tm.T for _, tm, _ in mems]
        # projections whose per-micro-batch kernel gives rows independent of the row count (verified on the
        # target GPU for these sizes) run once over the pair: q / o (non-split-K, sizes outside 321..384) and the
        # down projection (5-way split-K with output-type reduction, sizes 65..256)
        qo_joint = all(96 <= T <= 512 and not 321 <= T <= 384 for T in Ts)
        d_joint = all(65 <= T <= 256 for T in Ts)
        fwd_cfg = self.lt.fwd_cfg
        QO_CFG, D_CFG = (21, 15, 12, 1, 0, 0), (21, 15, 12, 5, 4, 1)
        x_p, res_p = P.h0.data_ptr(), 0
        cur = torch.cuda.current_stream() if layer_evs is not None else None
        per_w = layer_evs is not None and len(layer_evs) == 1 + 4 * len(self.layers)
        for i, L in enumerate(self.layers):
            if layer_evs is not None:
                cur.wait_event(layer_evs[1 + 4 * i] if per_w else layer_evs[1 + i])
            s_p = s_base + i * rowb if i > 0 else x_p
            r1_p = r_base + i * 8 * TV
            y1 = V.y1[i]
            rms_fwd(g8, 256, st, x_p, res_p, s_p if res_p else 0, L.w_in_p, y1.data_ptr(), r1_p, eps, TV)
            if i == 0:
                s_p = x_p
            if not (qo_joint and fwd_cfg(y1, L.Wq, V.q_out[i], st, QO_CFG)):
                for rs in rss:
                    mm(y1[rs], L.Wq_t, out=V.q_out[i][rs])
            for rs in rss:
                mm(y1[rs], L.Wk_t, out=V.k_out[i][rs])
            for rs in rss:
                mm(y1[rs], L.Wv_t, out=V.v_out[i][rs])
            rq_p = rqk_base + i * 96 * TV
            qk_fwd(3 * TV, 256, st, qkv_base + i * TV * 8192, cos_p, sin_p, L.wqn_p, L.wkn_p, qr_base + i * TV * 4096,
                   kr_base + i * TV * 2048, rq_p, rq_p + 64 * TV, TV, eps)
            _, V.lse[i], _, V.rng[i] = varlen_fwd(V.qr_l[i], V.kr_l[i], V.v3[i], V.attn3[i], cu, cu, None, None, None, None,
                                                  maxs, maxs, 0.0, scale, False, True, -1, -1, 0.0, False, None)
            if per_w:
                cur.wait_event(layer_evs[2 + 4 * i])
            if not (qo_joint and fwd_cfg(V.attn[i], L.Wo, o, st, QO_CFG)):
                for rs in rss:
                    mm(V.attn[i][rs], L.Wo_t, out=o[rs])
            hm_p = hmid_base + i * rowb
            y2 = V.y2[i]
            rms_fwd(g8, 256, st, s_p, o_p, hm_p, L.w_post_p, y2.data_ptr(), r1_p + 4 * TV, eps, TV)
            if per_w:
                cur.wait_event(layer_evs[3 + 4 * i])
            for rs in rss:
                lt_fwd(y2[rs], L.Wg, V.g_out[i][rs], st)
            for rs in rss:
                lt_fwd(y2[rs], L.Wu, V.u_out[i][rs], st)
            swiglu_fwd(gsw, 256, st, gu_base + i * TV * 24576, V.m[i].data_ptr(), TV, 6144)
            if per_w:
                cur.wait_event(layer_evs[4 + 4 * i])
            if not (d_joint and fwd_cfg(V.m[i], L.Wd, d, st, D_CFG)):
                for rs in rss:
                    lt_fwd(V.m[i][rs], L.Wd, d[rs], st)
            if i < n_ds:
                s_next_p = s_base + (i + 1) * rowb
                torch.add(V.hmid[i], d, out=V.s[i + 1])
                if P.n_img > 0:
                    rows_add(P.n_img, 256, st, s_next_p, P.img_pos.data_ptr(), P.ds_rows[i].data_ptr())
                x_p, res_p = s_next_p, 0
            else:
                x_p, res_p = hm_p, d_p
        assert res_p
        rms_fwd(g8, 256, st, x_p, res_p, P.s_f.data_ptr(), self.w_final.data_ptr(), P.hf.data_ptr(), P.rf.data_ptr(), eps, TV)

    def _llm_forward_joint(self, P, gas, rec):
        """Forward passes and losses of all members of pair P (issued at the first member's call)."""
        K = self.K
        dev = self.dev
        main = torch.cuda.current_stream()
        st = main.cuda_stream
        ctx = self._ctx
        tms, mems = [], []
        for j in P.members:
            to_j, po_j, ro_j = ctx.offs[j]
            tm = self._text_meta(ctx.batches[j], to_j)
            tms.append(tm)
        if any(tm.n_img for tm in tms):
            assert rec is not None, "image tokens without image features"
            main.wait_event(rec.ev)
            rec.img.record_stream(main)
            for d_ in rec.ds:
                d_.record_stream(main)
        layer_evs = ctx.layer_evs if ctx is not None else None
        if layer_evs is not None:
            ctx.layer_evs = None
            main.wait_event(layer_evs[0])        # embedding rows updated
        for j, tm in zip(P.members, tms):
            to_j, po_j, ro_j = ctx.offs[j]
            r0 = P.r0[j]
            T = tm.T
            pos = ctx.batches[j]["position_ids"].to(dev, non_blocking=True)
            K.rope_tab(T, 64, st, pos.data_ptr(), self.text_inv_freq.data_ptr(), P.cosb.data_ptr() + r0 * 256,
                       P.sinb.data_ptr() + r0 * 256, T, pos.stride(0))
            img = None
            if tm.n_img > 0:
                q0 = po_j // 4 - rec.qo
                assert 0 <= q0 and q0 + tm.n_img <= rec.img.shape[0], "image features and image tokens do not match"
                img = rec.img[q0:q0 + tm.n_img]
            K.embed_fwd(T, 256, st, tm.ids.data_ptr(), tm.rank.data_ptr(), self.E.data_ptr(),
                        img.data_ptr() if img is not None else 0, P.h0.data_ptr() + r0 * 4096)
            mems.append((r0, tm, None))
        offs = [P.r0[j] for j in P.members]
        P.cu = torch.cat([tms[0].cu] + [tm.cu[1:] + o for tm, o in zip(tms[1:], offs[1:])])
        P.maxs = max(tm.maxs for tm in tms)
        P.n_img = sum(tm.n_img for tm in tms)
        P.n_ds = len(rec.ds) if (rec is not None and P.n_img > 0) else 0
        if P.n_img > 0:
            q_first = ctx.offs[P.members[0]][1] // 4 - rec.qo
            assert q_first == 0 and rec.img.shape[0] == P.n_img
            P.img_pos = torch.cat([tm.img_pos + o for tm, o in zip(tms, offs)])
            P.ds_rows = rec.ds
        self._llm_fwd_joint(P, mems, st, layer_evs)
        P.lse_direct = True
        # ---------------- head and losses
        for j, tm in zip(P.members, tms):
            r0, ro_j = P.r0[j], ctx.offs[j][2]
            torch.index_select(P.hf[r0:r0 + tm.T], 0, tm.rows, out=self.wb_HFR[ro_j:ro_j + tm.R])
            P.tms.append(tm)
            P.heads.append((ro_j, tm.R, tm, gas))
        groups_ = [P.heads] if P.joint_head else [[h] for h in P.heads]
        losses = []
        for heads in groups_:
            r_lo, R_all = heads[0][0], sum(h[1] for h in heads)
            self.lt.head_fwd(self.wb_HFR[r_lo:r_lo + R_all], self.E, self.wb_DLOG[r_lo:r_lo + R_all], st)
            for ro_j, R_j, tm_j, gas_j in heads:
                n_valid = torch.full((1,), float(R_j), dtype=F32, device=dev)
                cval = torch.full((1,), 1.0 / gas_j, dtype=F32, device=dev) / n_valid
                logits = self.wb_DLOG[ro_j:ro_j + R_j]
                loss_rows = torch.empty(R_j, dtype=F32, device=dev)
                K.ce_fwd_bwd(R_j, 1024, st, logits.data_ptr(), tm_j.tgts.data_ptr(), loss_rows.data_ptr(), self.V, cval.data_ptr())
                losses.append(loss_rows.sum() / n_valid[0] / gas_j)
        P.losses = dict(zip(P.members, losses))

    def _llm_backward(self, P, hooks=None):
        """Backward of the pair's language model over its TV rows; returns an event on the current stream."""
        K = self.K
        dev = self.dev
        main = torch.cuda.current_stream()
        st = main.cuda_stream
        TV, to, ro, qo = P.TV, P.to, P.ro, P.qo
        tms = P.tms
        if len(tms) == 1:
            tmp = tms[0]
            rows, img_pos, R, n_img = tmp.rows, tmp.img_pos, tmp.R, tmp.n_img
        else:
            offs = [P.r0[i] for i in P.members]
            rows = torch.cat([tm.rows + o for tm, o in zip(tms, offs)])
            img_pos = torch.cat([tm.img_pos + o for tm, o in zip(tms, offs)])
            cu = torch.cat([tms[0].cu] + [tm.cu[1:] + o for tm, o in zip(tms[1:], offs[1:])])
            R, n_img = sum(tm.R for tm in tms), sum(tm.n_img for tm in tms)
            tmp = _NS()
            tmp.T, tmp.cu, tmp.maxs = TV, cu, max(tm.maxs for tm in tms)
        # ---------------- output embedding and final norm
        dhr = torch.mm(self.wb_DLOG[ro:ro + R], self.E)
        dhf = torch.zeros(TV, 2048, dtype=BF16, device=dev)
        K.rows_scatter(R, 256, st, dhr.data_ptr(), rows.data_ptr(), dhf.data_ptr())
        del dhr
        n_layers = len(self.layers)
        K.rms_bwd((TV + 7) // 8, 256, st, dhf.data_ptr(), P.s_f.data_ptr(), P.rf.data_ptr(), self.w_final.data_ptr(), 0,
                  self.wb_DS[n_layers - 1, to:to + TV].data_ptr(), self.wb_RPF[to:to + TV].data_ptr(), TV)
        del dhf
        V = P.V
        if not getattr(P, "lse_direct", False):
            V.lse = list(V.lse_buf.unbind(0))
        V.s_in_p = [P.h0.data_ptr()] + [V.s.data_ptr() + l * TV * 4096 for l in range(1, n_layers)]
        if hooks is not None:
            hooks.after_head()
        self._llm_bwd(tmp, V, to, P.cosb, P.sinb, st, after_layer=hooks.after_layer if hooks is not None else None)
        if hooks is not None:
            hooks.after_embed()
        if n_img > 0:
            for i in range(P.n_ds):
                torch.index_select(self.wb_DS[i, to:to + TV], 0, img_pos, out=self.wb_MDOUT[1 + i, qo:qo + n_img])
            torch.index_select(self.wb_DH0[to:to + TV], 0, img_pos, out=self.wb_MDOUT[0, qo:qo + n_img])
        P.V = P.h0 = P.s_f = P.hf = P.cosb = P.sinb = None
        ev = torch.cuda.Event()
        ev.record(main)
        return ev

    def _llm_phase(self, inputs, gas, offs, rec, hooks=None):
        to, po, ro = offs
        K = self.K
        dev = self.dev
        main = torch.cuda.current_stream()
        st = main.cuda_stream
        tm = self._text_meta(inputs, to)
        T = tm.T
        pos = inputs["position_ids"].to(dev, non_blocking=True)
        ds = []
        img = None
        if rec is not None:
            assert rec.vm.n_merged == tm.n_img, "image features and image tokens do not match"
            main.wait_event(rec.ev)
            img, ds = rec.img, rec.ds
            img.record_stream(main)
            for d_ in ds:
                d_.record_stream(main)
            qo = rec.qo
        else:
            assert tm.n_img == 0
            qo = po // 4
        # ---------------- LLM forward
        cosb = torch.empty(T, 128, dtype=BF16, device=dev)
        sinb = torch.empty(T, 128, dtype=BF16, device=dev)
        K.rope_tab(T, 64, st, pos.data_ptr(), self.text_inv_freq.data_ptr(), cosb.data_ptr(), sinb.data_ptr(), T, pos.stride(0))
        h0 = torch.empty(T, 2048, dtype=BF16, device=dev)
        ctx = self._ctx
        layer_evs = ctx.layer_evs if ctx is not None else None
        if layer_evs is not None:
            ctx.layer_evs = None
            main.wait_event(layer_evs[0])        # embedding rows updated
        K.embed_fwd(T, 256, st, tm.ids.data_ptr(), tm.rank.data_ptr(), self.E.data_ptr(),
                    img.data_ptr() if img is not None else 0, h0.data_ptr())
        V = self._llm_views(T, to)
        sf_p, rf, hf, s_f_keep = self._llm_fwd(h0, tm, V, cosb, sinb, ds, st, layer_evs)
        # ---------------- loss (only rows with a target)
        R = tm.R
        n_valid = torch.full((1,), float(R), dtype=F32, device=dev)
        cval = torch.full((1,), 1.0 / gas, dtype=F32, device=dev) / n_valid
        hfr = self.wb_HFR[ro:ro + R]
        torch.index_select(hf, 0, tm.rows, out=hfr)
        logits = self.wb_DLOG[ro:ro + R]
        self.lt.head_fwd(hfr, self.E, logits, st)
        loss_rows = torch.empty(R, dtype=F32, device=dev)
        K.ce_fwd_bwd(R, 1024, st, logits.data_ptr(), tm.tgts.data_ptr(), loss_rows.data_ptr(), self.V, cval.data_ptr())
        loss = loss_rows.sum() / n_valid[0] / gas
        dhr = torch.mm(logits, self.E)
        dhf = torch.zeros(T, 2048, dtype=BF16, device=dev)
        K.rows_scatter(R, 256, st, dhr.data_ptr(), tm.rows.data_ptr(), dhf.data_ptr())
        del dhr
        # ---------------- LLM backward
        n_layers = len(self.layers)
        K.rms_bwd((T + 7) // 8, 256, st, dhf.data_ptr(), sf_p, rf.data_ptr(), self.w_final.data_ptr(), 0,
                  self.wb_DS[n_layers - 1, to:to + T].data_ptr(), self.wb_RPF[to:to + T].data_ptr(), T)
        del dhf, hf, s_f_keep
        if hooks is not None:
            hooks.after_head()
        self._llm_bwd(tm, V, to, cosb, sinb, st, after_layer=hooks.after_layer if hooks is not None else None)
        if hooks is not None:
            hooks.after_embed()
        # gradients of the deepstack features (rows of the stream gradient after layers 0..n_ds-1) and of
        # the image features (rows of the input-embedding gradient)
        for i in range(len(ds)):
            torch.index_select(self.wb_DS[i, to:to + T], 0, tm.img_pos, out=self.wb_MDOUT[1 + i, qo:qo + tm.n_img])
        if img is not None:
            torch.index_select(self.wb_DH0[to:to + T], 0, tm.img_pos, out=self.wb_MDOUT[0, qo:qo + tm.n_img])
        del V, h0
        ev = torch.cuda.Event()
        ev.record(main)
        return loss, ev
