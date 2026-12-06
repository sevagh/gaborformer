"""Packed inference engine for the Amalgam six-stem cascade."""
import collections
import time
import warnings

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..bands import BAND_PLANS
from ..nsgt import make_frontend

FP8_MAX = 448.0
_SDPA_CACHE = {}


def _shape_groups(shapes):
    g = collections.OrderedDict()
    for k, s in enumerate(shapes):
        g.setdefault(s, []).append(k)
    return list(g.items())


@torch.no_grad()
def _probe_sdpa_backend(device, dtype, seq_len, heads, dim_head):
    """Benchmark supported SDPA backends once per (device, dtype, seq_len, heads, dim_head)."""
    key = (str(device), dtype, seq_len, heads, dim_head)
    if key in _SDPA_CACHE:
        return _SDPA_CACHE[key]
    if not str(device).startswith("cuda") or dtype not in (torch.float16, torch.bfloat16):
        _SDPA_CACHE[key] = None
        return None
    q = torch.randn(32, heads, seq_len, dim_head, device=device, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    best_bk, best_ms = None, float("inf")
    for bk in (SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION):
        try:
            with sdpa_kernel(bk):
                _ = F.scaled_dot_product_attention(q, k, v)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(6):
                    _ = F.scaled_dot_product_attention(q, k, v)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000 / 6
            if ms < best_ms:
                best_ms, best_bk = ms, bk
        except Exception:
            continue
    del q, k, v
    _SDPA_CACHE[key] = best_bk
    return best_bk


@torch.no_grad()
def probe_fp8_support(device):
    """Detect native torch._scaled_mm float8_e4m3fn capability: 'rowwise', 'tensorwise', or None."""
    if not str(device).startswith("cuda") or not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "_scaled_mm"):
        return None
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) < (8, 9):
        return None
    a = torch.zeros(64, 64, device=device, dtype=torch.float8_e4m3fn)
    b = torch.zeros(64, 64, device=device, dtype=torch.float8_e4m3fn).t()
    # Try rowwise scaling first (Hopper sm_90 & Blackwell sm_120 — highest accuracy!)
    try:
        sa = torch.ones(64, 1, device=device, dtype=torch.float32)
        sb = torch.ones(1, 64, device=device, dtype=torch.float32)
        _ = torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        return "rowwise"
    except Exception:
        pass
    # Try tensorwise scaling (Ada sm_89 fallback)
    try:
        s1 = torch.ones(1, device=device, dtype=torch.float32)
        _ = torch._scaled_mm(a, b, scale_a=s1, scale_b=s1, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        return "tensorwise"
    except Exception:
        return None


class FP8Linear(nn.Module):
    """Drop-in native PyTorch 2.8 FP8 (float8_e4m3fn) linear wrapper for Blackwell / Hopper / Ada GPUs.
    Supports mode='rowwise' (sm_90/sm_120), mode='tensorwise' (sm_89), and mode='fake' (for parity testing on any GPU)."""

    def __init__(self, linear: nn.Linear, mode="rowwise", out_dtype=torch.bfloat16):
        super().__init__()
        self.mode = mode
        self.out_dtype = out_dtype
        w = linear.weight.detach().float()  # (N, K)
        if mode in ("rowwise", "fake"):
            w_scale = (w.abs().amax(dim=-1, keepdim=True) / FP8_MAX).clamp_min(1e-12)  # (N, 1)
            w_q = (w / w_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
            self.register_buffer("w_fp8", w_q.contiguous())  # (N, K) -> .t() is col-major (K, N)
            self.register_buffer("w_scale", w_scale.t().contiguous().float())  # (1, N)
        else:  # tensorwise
            w_scale = (w.abs().amax() / FP8_MAX).clamp_min(1e-12).reshape(1)
            w_q = (w / w_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
            self.register_buffer("w_fp8", w_q.contiguous())
            self.register_buffer("w_scale", w_scale.float())
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(out_dtype).contiguous())
        else:
            self.bias = None

    def forward(self, x):
        orig_shape = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        if self.mode == "fake":
            # Exact e4m3fn round-trip simulation for numerical parity verification on pre-Ada GPUs
            a_scale = (x2.float().abs().amax(dim=-1, keepdim=True) / FP8_MAX).clamp_min(1e-12)
            x_dq = ((x2.float() / a_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * a_scale).to(self.out_dtype)
            w_dq = (self.w_fp8.float() * self.w_scale.t()).to(self.out_dtype)
            y = F.linear(x_dq, w_dq, self.bias)
            return y.view(*orig_shape, -1)
        if self.mode == "rowwise":
            a_scale = (x2.float().abs().amax(dim=-1, keepdim=True) / FP8_MAX).clamp_min(1e-12)  # (M, 1)
            x_fp8 = (x2.float() / a_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
            y = torch._scaled_mm(x_fp8, self.w_fp8.t(), scale_a=a_scale, scale_b=self.w_scale, bias=self.bias, out_dtype=self.out_dtype)
            return y.view(*orig_shape, -1)
        # tensorwise
        a_scale = (x2.float().abs().amax() / FP8_MAX).clamp_min(1e-12).reshape(1)
        x_fp8 = (x2.float() / a_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        y = torch._scaled_mm(x_fp8, self.w_fp8.t(), scale_a=a_scale, scale_b=self.w_scale, bias=self.bias, out_dtype=self.out_dtype)
        return y.view(*orig_shape, -1)


class FastRotary(nn.Module):
    def __init__(self, dim_head, n_len, positions=None, theta=10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim_head, 2, dtype=torch.float32) / dim_head))
        pos = torch.arange(n_len, dtype=torch.float32) if positions is None else positions.float()
        ang = pos[:, None] * inv_freq
        self.register_buffer("cos", ang.cos().repeat_interleave(2, -1)[None, None], persistent=False)
        self.register_buffer("sin", ang.sin().repeat_interleave(2, -1)[None, None], persistent=False)

    def forward(self, x):
        n = x.shape[-2]
        cos, sin = self.cos[:, :, :n], self.sin[:, :, :n]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        rot = torch.stack((-x2, x1), dim=-1).flatten(-2)
        return x * cos + rot * sin


class FastBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, rotary):
        super().__init__()
        self.dim, self.heads, self.dim_head = dim, heads, dim_head
        self.rotary = rotary
        self.sdpa_backend = None
        self.norm1 = nn.Parameter(torch.ones(dim))
        self.to_qkv = nn.Linear(dim, 3 * heads * dim_head, bias=False)
        self.to_out = nn.Linear(heads * dim_head, dim, bias=False)
        self.norm2 = nn.Parameter(torch.ones(dim))
        self.ff1 = nn.Linear(dim, dim * 4)
        self.ff2 = nn.Linear(dim * 4, dim)

    def forward(self, x):
        b, n, _ = x.shape
        xn = F.rms_norm(x, (self.dim,), self.norm1, eps=1e-12)
        qkv = self.to_qkv(xn).view(b, n, 3, self.heads, self.dim_head)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q, k = self.rotary(q), self.rotary(k)
        if self.sdpa_backend is not None:
            with sdpa_kernel(self.sdpa_backend):
                out = F.scaled_dot_product_attention(q, k, v)
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        x = x + self.to_out(out.transpose(1, 2).reshape(b, n, -1))
        xn2 = F.rms_norm(x, (self.dim,), self.norm2, eps=1e-12)
        return x + self.ff2(F.gelu(self.ff1(xn2)))


class FastTrunk(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, t_len, k_len, band_positions=None):
        super().__init__()
        self.dim, self.heads, self.dim_head, self.t_len, self.k_len = dim, heads, dim_head, t_len, k_len
        self.rot_t = FastRotary(dim_head, t_len, positions=None)
        self.rot_b = FastRotary(dim_head, k_len, positions=band_positions)
        self.layers = nn.ModuleList([
            nn.ModuleList([
                FastBlock(dim, heads, dim_head, self.rot_t),
                FastBlock(dim, heads, dim_head, self.rot_b),
            ])
            for _ in range(depth)
        ])
        self.final_norm = nn.Parameter(torch.ones(dim))

    def set_sdpa_backends(self, time_bk, band_bk):
        for t_blk, b_blk in self.layers:
            t_blk.sdpa_backend = time_bk
            b_blk.sdpa_backend = band_bk

    def quantize_fp8(self, mode="rowwise", out_dtype=torch.bfloat16):
        for t_blk, b_blk in self.layers:
            for blk in (t_blk, b_blk):
                for attr in ("to_qkv", "to_out", "ff1", "ff2"):
                    lin = getattr(blk, attr)
                    if isinstance(lin, nn.Linear):
                        setattr(blk, attr, FP8Linear(lin, mode=mode, out_dtype=out_dtype))

    def forward(self, x):
        b, t, k, d = x.shape
        for t_blk, b_blk in self.layers:
            x = t_blk(x.transpose(1, 2).reshape(b * k, t, d)).view(b, k, t, d).transpose(1, 2)
            x = b_blk(x.reshape(b * t, k, d)).view(b, t, k, d)
        return F.rms_norm(x, (self.dim,), self.final_norm, eps=1e-12)


class FastBandSplit(nn.Module):
    """Batched cuBLAS BMM band-split with fp32 RMSNorm (prevents -50 dB fp16 subnormal floor at 0 ms cost!)."""

    def __init__(self, dim_in, dim):
        super().__init__()
        self.dim_in, self.dim = list(dim_in), dim
        self.groups = _shape_groups(self.dim_in)
        self.gamma = nn.ParameterList()
        self.w = nn.ParameterList()
        self.b = nn.ParameterList()
        for d, idx in self.groups:
            m = len(idx)
            self.gamma.append(nn.Parameter(torch.ones(m, 1, d)))
            self.w.append(nn.Parameter(torch.empty(m, d, dim)))
            self.b.append(nn.Parameter(torch.zeros(m, 1, dim)))
        order = [k for _, idx in self.groups for k in idx]
        inv = torch.empty(len(order), dtype=torch.long)
        inv[torch.tensor(order)] = torch.arange(len(order))
        self.register_buffer("inv", inv, persistent=False)

    def forward(self, bands_fp32):
        b, t = bands_fp32[0].shape[:2]
        n = b * t
        dt = self.w[0].dtype
        parts = []
        for gi, (d, idx) in enumerate(self.groups):
            x = torch.stack([bands_fp32[k].reshape(n, d) for k in idx], dim=0)  # (m, n, d) fp32!
            xn = F.rms_norm(x, (d,), eps=1e-12).to(dt) * self.gamma[gi]
            y = torch.bmm(xn, self.w[gi]) + self.b[gi]  # (m, n, dim)
            parts.append(y)
        out = torch.cat(parts, dim=0).index_select(0, self.inv)  # (K, n, dim)
        return out.view(len(self.dim_in), b, t, self.dim).permute(1, 2, 0, 3).contiguous()


class FastMaskHeads(nn.Module):
    """Batched first layer and grouped second layer for the packed stem heads."""

    def __init__(self, dim, dim_out, hidden, kept_stems):
        super().__init__()
        self.dim, self.dim_out, self.hidden = dim, list(dim_out), hidden
        self.kept_stems = tuple(kept_stems)
        self.k_len = len(self.dim_out)
        self.n_kept = len(self.kept_stems)
        self.groups = _shape_groups(self.dim_out)
        self.w1 = nn.Parameter(torch.empty(self.k_len, dim, self.n_kept, hidden))
        self.b1 = nn.Parameter(torch.zeros(self.k_len, 1, self.n_kept, hidden))
        self.w2 = nn.ParameterList()
        self.b2 = nn.ParameterList()
        for d, idx in self.groups:
            m = len(idx)
            self.w2.append(nn.Parameter(torch.empty(m, self.n_kept, hidden, 2 * d)))
            self.b2.append(nn.Parameter(torch.zeros(m, self.n_kept, 1, 2 * d)))
        offs = [0]
        for d in self.dim_out:
            offs.append(offs[-1] + d)
        order = [f for _, idx in self.groups for k in idx for f in range(offs[k], offs[k + 1])]
        inv = torch.empty(len(order), dtype=torch.long)
        inv[torch.tensor(order)] = torch.arange(len(order))
        self.register_buffer("inv", inv, persistent=False)

    def forward(self, x):
        """Map (batch, time, bands, dim) to (stems, batch, time, mask features)."""
        b, t, k, d = x.shape
        n = b * t
        s_act = self.n_kept
        x_k = x.permute(2, 0, 1, 3).reshape(k, n, d)
        w1 = self.w1.reshape(k, d, s_act * self.hidden)
        h = torch.tanh(torch.bmm(x_k, w1).view(k, n, s_act, self.hidden) + self.b1)

        parts = []
        for gi, (d_out, idx) in enumerate(self.groups):
            m = len(idx)
            hg = h[idx].permute(0, 2, 1, 3).reshape(m * s_act, n, self.hidden)
            w2g = self.w2[gi].reshape(m * s_act, self.hidden, 2 * d_out)
            b2g = self.b2[gi].reshape(m * s_act, 1, 2 * d_out)
            og = F.glu(torch.bmm(hg, w2g) + b2g, dim=-1)  # (m*s_act, n, d_out)
            og = og.view(m, s_act, n, d_out).permute(1, 2, 0, 3).reshape(s_act, n, m * d_out)
            parts.append(og)
        y = torch.cat(parts, dim=-1).index_select(-1, self.inv)
        return y.view(s_act, b, t, -1)


class FastGaborformer(nn.Module):
    """Inference-optimized BandSplitRoformer with pruned heads, grouped BMMs, auto-SDPA, and fp16/bf16/fp8 trunk."""

    def __init__(self, cfg, kept_stems=(0, 1, 2, 3, 4, 5)):
        super().__init__()
        self.cfg = dict(cfg)
        self.kept_stems = tuple(kept_stems)
        self.length = int(cfg["length"])
        self.channels = 2
        self.dim = int(cfg["dim"])
        self.depth = int(cfg["depth"])
        self.heads = int(cfg["heads"])
        self.dim_head = int(cfg["dim_head"])
        self.band_feats = bool(cfg.get("band_feats", False))
        self.feat_set = cfg.get("feat_set", "v1")
        self.n_feats = 8 if self.feat_set == "v2" else 4
        mm = cfg["mask_mult"]
        mult = float(mm) if isinstance(mm, (int, float)) else float(str(mm).split(",")[0])
        self.mask_hidden = int(round(self.dim * mult))

        self.frontend = make_frontend(cfg["frontend"], length=self.length)
        self.plan = BAND_PLANS[cfg["bands"]](self.frontend)
        self.dim_in = [(e - s) * self.channels * 2 for s, e in self.plan]
        synth = getattr(self.frontend, "synth_index", None)
        if synth is None:
            self.dim_out = list(self.dim_in)
            self.synth_index = None
        else:
            self.register_buffer("synth_index", synth.clone(), persistent=False)
            self.dim_out = [int(((synth >= s) & (synth < e)).sum()) * self.channels * 2 for s, e in self.plan]

        band_pos = None
        if cfg.get("band_pos", "index") == "log":
            fc = torch.as_tensor(self.frontend.centres, dtype=torch.float64)
            starts = [s for s, _ in self.frontend.bin_slices]
            lf = torch.stack([fc[[k for k, s0 in enumerate(starts) if s <= s0 < e]].mean().clamp(min=10.0).log2() for s, e in self.plan])
            band_pos = ((lf - lf[0]) / (lf[-1] - lf[0]) * (len(self.plan) - 1)).float()

        self.band_split = FastBandSplit(self.dim_in, self.dim)
        if self.band_feats:
            self.feat_w = nn.Parameter(torch.zeros(len(self.plan), self.n_feats, self.dim))
            self.feat_b = nn.Parameter(torch.zeros(len(self.plan), self.dim))
        self.trunk = FastTrunk(
            self.dim, self.depth, self.heads, self.dim_head,
            t_len=self.frontend.n_frames, k_len=len(self.plan),
            band_positions=band_pos,
        )
        self.mask_heads = FastMaskHeads(self.dim, self.dim_out, self.mask_hidden, self.kept_stems)
        self._compiled_trunk = None
        self._compute_dtype = torch.float32
        self.fp8_active_mode = None

    def prepare(self, device="cuda", dtype=torch.float16, compile_trunk=True, fp8_mode=None):
        """Move weights onto GPU in native compute dtype while keeping NSGT frontend in exact fp32.
        Pass dtype='fp8' (or fp8_mode='rowwise'|'tensorwise'|'fake') for Blackwell/Hopper/Ada FP8 trunk GEMMs."""
        self.to(device=device)
        is_cuda = str(device).startswith("cuda")
        self.fp8_active_mode = None

        if dtype == "fp8" or fp8_mode is not None:
            mode = fp8_mode if fp8_mode is not None else (probe_fp8_support(device) if is_cuda else None)
            if mode is None:
                warnings.warn("Hardware FP8 (sm_89+ / sm_120 Blackwell) not available on this device; falling back to native fp16.", RuntimeWarning)
                dtype = torch.float16
            else:
                self.fp8_active_mode = mode
                dtype = torch.bfloat16  # torch._scaled_mm rowwise outputs bf16 natively on Hopper/Blackwell

        if is_cuda:
            self._compute_dtype = dtype
            for name, mod in self.named_children():
                if name != "frontend":
                    mod.to(dtype=dtype)
            if self.band_feats:
                self.feat_w.data = self.feat_w.data.to(dtype=dtype)
                self.feat_b.data = self.feat_b.data.to(dtype=dtype)
            if self.fp8_active_mode is not None:
                self.trunk.quantize_fp8(mode=self.fp8_active_mode, out_dtype=dtype)
            t_bk = _probe_sdpa_backend(device, dtype, self.trunk.t_len, self.heads, self.dim_head)
            b_bk = _probe_sdpa_backend(device, dtype, self.trunk.k_len, self.heads, self.dim_head)
            self.trunk.set_sdpa_backends(t_bk, b_bk)
        else:
            self._compute_dtype = torch.float32
            self.trunk.set_sdpa_backends(None, None)

        self.eval()
        if compile_trunk and is_cuda:
            self._compiled_trunk = torch.compile(self.trunk, mode="default")
        else:
            self._compiled_trunk = None
        return self

    def _band_features(self, bands):
        eps = 1e-8
        lev, lr, coh, cre, cim = [], [], [], [], []
        for x in bands:
            v = x.float().view(*x.shape[:2], -1, self.channels, 2)
            e = v.square().sum((2, 4))
            lev.append(0.5 * torch.log(e.sum(-1) + eps))
            lr.append((0.5 * torch.log((e[..., 0] + eps) / (e[..., 1] + eps))).clamp(-6, 6))
            re = (v[..., 0, 0] * v[..., 1, 0] + v[..., 0, 1] * v[..., 1, 1]).sum(2)
            im = (v[..., 0, 1] * v[..., 1, 0] - v[..., 0, 0] * v[..., 1, 1]).sum(2)
            den = torch.sqrt(e[..., 0] * e[..., 1] + eps)
            coh.append(torch.sqrt(re.square() + im.square()) / den)
            if self.n_feats > 4:
                cre.append(re / den)
                cim.append(im / den)
        lev, lr, coh = torch.stack(lev, -1), torch.stack(lr, -1), torch.stack(coh, -1)
        rel = (lev - lev.mean(-1, keepdim=True)).clamp(-12, 12)
        diff = torch.cat([torch.zeros_like(lev[:, :1]), lev[:, 1:] - lev[:, :-1]], dim=1).clamp(-12, 12)
        if self.n_feats == 4:
            return torch.stack([rel, diff, lr, coh], -1)
        rel_c = (lev - lev.mean((1, 2), keepdim=True)).clamp(-15, 15) / 6
        lag4 = torch.cat([lev[:, :1].expand(-1, min(4, lev.shape[1]), -1), lev[:, :-4]], dim=1)[:, :lev.shape[1]]
        diff4 = (lev - lag4).clamp(-12, 12) / 6
        return torch.stack([rel / 6, rel_c, diff / 6, diff4, lr / 3, coh, torch.stack(cre, -1), torch.stack(cim, -1)], -1)

    @torch.no_grad()
    def forward(self, audio):
        """Map a batch of stereo chunks to float32 stem chunks."""
        b, ch, _ = audio.shape
        dt = self._compute_dtype
        C = self.frontend(audio.float())  # (B, ch, T, F) complex64
        t = C.shape[2]
        xr = torch.view_as_real(C).permute(0, 2, 3, 1, 4).reshape(b, t, -1)
        bands_fp32 = xr.split(self.dim_in, dim=-1)
        x = self.band_split(bands_fp32)  # fp32 RMSNorm -> dt BMM!
        if self.band_feats:
            f = self._band_features(bands_fp32).to(dt)
            x = x + torch.einsum("btkf,kfd->btkd", f, self.feat_w) + self.feat_b
        x = (self._compiled_trunk or self.trunk)(x)
        masks = self.mask_heads(x)
        s_act = masks.shape[0]
        Cs = C[..., self.synth_index] if self.synth_index is not None else C
        m = masks.float().view(s_act, b, t, -1, ch, 2).permute(1, 0, 4, 2, 3, 5).contiguous()
        Y = Cs.unsqueeze(1) * torch.view_as_complex(m)
        return self.frontend.inverse(Y)
