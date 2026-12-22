"""Dual-resolution 32-band Axial BS-RoFormer offline stereo teacher.

Operates on a fine `FFT 1024 / hop 128` (`46.875 Hz/bin` at 48 kHz) 32-subband
psychophysical grid with alternating bidirectional time-axis RoPE attention,
cross-band frequency-axis RoPE attention, frequency-specialized per-subband
SwiGLU experts, and channel-swap-equivariant stereo cross-channel blocks.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import math
from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .stft import build_dft_kernels

# 32 psychophysical subbands across 513 bins (FFT 1024 / hop 128, 46.875 Hz/bin @ 48 kHz):
# - Bands 0..8   (bins 0..76,    ~0.00 -  3.56 kHz): 8 low harmonic & bass anchor bands
# - Bands 8..18  (bins 76..220,  ~3.56 - 10.31 kHz): 10 upper-anchor / codec-hole bands
# - Bands 18..32 (bins 220..513, ~10.31 - 24.00 kHz): 14 high-frequency restoration bands
BAND_EDGES_32: tuple[int, ...] = (
    0,
    6,
    12,
    20,
    28,
    38,
    49,
    62,
    76,
    90,
    104,
    118,
    133,
    149,
    166,
    183,
    201,
    220,
    239,
    258,
    278,
    298,
    319,
    340,
    362,
    384,
    406,
    428,
    450,
    472,
    493,
    505,
    513,
)
NUM_BANDS_32 = len(BAND_EDGES_32) - 1  # 32
MAX_BINS_32 = max(hi - lo for lo, hi in pairwise(BAND_EDGES_32))  # 22 bins
N_FFT_TEACHER = 1024
HOP_TEACHER = 128
FREQ_BINS_1024 = N_FFT_TEACHER // 2 + 1  # 513

TEACHER_CONFIGS: dict[str, tuple[int, int, int, int]] = {
    # name: (d_model, depth, num_heads, band_expert_hidden)
    "small": (192, 6, 6, 256),  # 41.0M params
    "medium": (256, 8, 8, 384),  # 100.3M params
    "large": (384, 10, 8, 576),  # 273.3M params
    "xl": (448, 12, 8, 672),  # 438.3M params
}

TEACHER_ALIASES: dict[str, str] = {
    "control_small": "small",
}


def band_ranges_32() -> tuple[tuple[int, int], ...]:
    return tuple(pairwise(BAND_EDGES_32))


def resolve_teacher_size(size: str) -> str:
    canonical = TEACHER_ALIASES.get(size, size)
    if canonical not in TEACHER_CONFIGS:
        expected = tuple(TEACHER_CONFIGS)
        raise ValueError(f"unknown teacher size {size!r}; expected one of {expected}")
    return canonical


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """1D Rotary Position Embedding for time and subband-frequency axes."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE head_dim must be even")
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """q, k: `[N, H, L, D_head]`."""
        seq_len = q.shape[-2]
        pos = torch.arange(seq_len, device=q.device, dtype=self.inv_freq.dtype)
        angles = torch.outer(pos, self.inv_freq)
        emb = torch.cat((angles, angles), dim=-1)[None, None, :, :]
        cos = emb.cos().to(q.dtype)
        sin = emb.sin().to(q.dtype)
        return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class RoPEAttentionFFN(nn.Module):
    """Pre-norm Multi-Head RoPE Self-Attention + SwiGLU FFN block."""

    def __init__(self, dim: int, heads: int, ffn_mult: float = 3.5) -> None:
        super().__init__()
        if dim % heads != 0 or (dim // heads) % 2 != 0:
            raise ValueError(
                f"dim {dim} must divide evenly into even head_dim with {heads} heads"
            )
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.rope = RotaryEmbedding(self.head_dim)

        hidden = int((dim * ffn_mult) // 16 * 16)
        self.norm2 = nn.LayerNorm(dim)
        self.w_gate_val = nn.Linear(dim, 2 * hidden, bias=False)
        self.w_out = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: `[N, L, D]`."""
        n, seq_len, dim = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(n, seq_len, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        q, k = self.rope(q, k)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(attn.transpose(1, 2).reshape(n, seq_len, dim))

        gv = self.w_gate_val(self.norm2(x))
        gate, val = gv.chunk(2, dim=-1)
        x = x + self.w_out(F.silu(gate) * val)
        return x


class SymmetricStereoCrossBlock(nn.Module):
    """Channel-swap equivariant stereo interaction across physical L/R channels.

    Guarantees exact equivariance under `(L, R) <-> (R, L)` and preserves mono
    (`L == R`) symmetry without introducing channel bias.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm_self = nn.LayerNorm(dim)
        self.norm_other = nn.LayerNorm(dim)
        self.mix = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        nn.init.normal_(self.mix[-1].weight, std=1e-3)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: `[B, 2, T, K, D]`."""
        left, right = x[:, 0], x[:, 1]
        sl, sr = self.norm_self(left), self.norm_self(right)
        ol, or_ = self.norm_other(right), self.norm_other(left)
        dl = self.mix(torch.cat((sl, ol - sl), dim=-1))
        dr = self.mix(torch.cat((sr, or_ - sr), dim=-1))
        return torch.stack((left + dl, right + dr), dim=1)


class UnsharedBandSwiGLU(nn.Module):
    """Frequency-specialized SwiGLU FFN with dedicated unshared weights per subband."""

    def __init__(self, num_bands: int, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.w_gate_val = nn.Parameter(torch.empty(num_bands, dim, 2 * hidden_dim))
        self.w_out = nn.Parameter(torch.empty(num_bands, hidden_dim, dim))
        b1 = 1.0 / math.sqrt(dim)
        b2 = 1.0 / math.sqrt(hidden_dim)
        nn.init.uniform_(self.w_gate_val, -b1, b1)
        nn.init.uniform_(self.w_out, -b2, b2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: `[B, 2, T, K, D]` -> `[B, 2, T, K, D]`."""
        b, ch, t, k, d = x.shape
        xn = self.norm(x).reshape(b * ch * t, k, d).transpose(0, 1)
        gv = torch.bmm(xn, self.w_gate_val)
        gate, val = gv.chunk(2, dim=-1)
        out = torch.bmm(F.silu(gate) * val, self.w_out)
        return x + out.transpose(0, 1).reshape(b, ch, t, k, d)


class AxialBSRoFormerBlock(nn.Module):
    """Time-RoPE + Frequency-RoPE + Band-Specialized SwiGLU + Stereo Interaction."""

    def __init__(self, dim: int, heads: int, band_hidden: int) -> None:
        super().__init__()
        self.time_tf = RoPEAttentionFFN(dim, heads, ffn_mult=2.0)
        self.freq_tf = RoPEAttentionFFN(dim, heads, ffn_mult=2.0)
        self.band_expert = UnsharedBandSwiGLU(NUM_BANDS_32, dim, band_hidden)
        self.stereo_tf = SymmetricStereoCrossBlock(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: `[B, 2, T, K, D]` where `K = 32` subbands."""
        b, ch, t, k, d = x.shape
        xt = x.permute(0, 1, 3, 2, 4).reshape(b * ch * k, t, d)
        xt = self.time_tf(xt).reshape(b, ch, k, t, d).permute(0, 1, 3, 2, 4)
        xf = xt.reshape(b * ch * t, k, d)
        xf = self.freq_tf(xf).reshape(b, ch, t, k, d)
        xb = self.band_expert(xf)
        return self.stereo_tf(xb)


class UnsharedBandLinear(nn.Module):
    """Dedicated per-subband 2-layer projection executed via batched MatMul."""

    def __init__(
        self,
        num_bands: int,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        zero_out: bool = False,
    ) -> None:
        super().__init__()
        self.norm_in = nn.LayerNorm(in_dim)
        self.norm_mid = nn.LayerNorm(hidden_dim)
        self.w1 = nn.Parameter(torch.empty(num_bands, in_dim, hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(1, num_bands, hidden_dim))
        self.w2 = nn.Parameter(torch.empty(num_bands, hidden_dim, out_dim))
        self.b2 = nn.Parameter(torch.zeros(1, num_bands, out_dim))

        b1 = 1.0 / math.sqrt(in_dim)
        nn.init.uniform_(self.w1, -b1, b1)
        if zero_out:
            nn.init.normal_(self.w2, mean=0.0, std=1e-3)
        else:
            b2 = 1.0 / math.sqrt(hidden_dim)
            nn.init.uniform_(self.w2, -b2, b2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: `[N, K, in_dim]` -> `[N, K, out_dim]`."""
        x = self.norm_in(x)
        h = torch.bmm(x.transpose(0, 1), self.w1).transpose(0, 1) + self.b1
        h = F.gelu(self.norm_mid(h))
        return torch.bmm(h.transpose(0, 1), self.w2).transpose(0, 1) + self.b2


class BSRoFormerTeacher(nn.Module):
    """Dual-resolution (`FFT 1024 / hop 128`) 32-band Axial BS-RoFormer stereo teacher.

    Accepts stereo waveforms `[B, 2, L]` and sample rates `[B]` (44.1 or 48 kHz),
    returning `(raw_wave, fused_wave, gate_map, intermediate_latents)`.
    """

    def __init__(self, size: str = "large", *, use_checkpoint: bool = True) -> None:
        super().__init__()
        canonical = resolve_teacher_size(size)
        dim, depth, heads, band_hidden = TEACHER_CONFIGS[canonical]
        self.size = canonical
        self.dim = dim
        self.depth = depth
        self.heads = heads
        self.band_hidden = band_hidden
        self.use_checkpoint = use_checkpoint
        self.ranges = band_ranges_32()

        stft_k, idft_k, winsq_k = build_dft_kernels(N_FFT_TEACHER)
        self.register_buffer("stft1024_kernel", stft_k)
        self.register_buffer("idft1024_kernel", idft_k)
        self.register_buffer("winsq1024_kernel", winsq_k)

        gather = torch.zeros(
            FREQ_BINS_1024, NUM_BANDS_32 * MAX_BINS_32, dtype=torch.float32
        )
        for b_idx, (lo, hi) in enumerate(self.ranges):
            for k in range(lo, hi):
                gather[k, b_idx * MAX_BINS_32 + (k - lo)] = 1.0
        self.register_buffer("band_gather", gather)
        self.register_buffer("band_scatter", gather.T.contiguous())

        in_per_band = 8 * MAX_BINS_32 + 4
        self.band_encoder = UnsharedBandLinear(
            NUM_BANDS_32, in_per_band, dim, dim, zero_out=False
        )
        self.band_pos = nn.Parameter(torch.zeros(1, 1, 1, NUM_BANDS_32, dim))
        nn.init.normal_(self.band_pos, std=0.02)

        self.blocks = nn.ModuleList(
            [AxialBSRoFormerBlock(dim, heads, band_hidden) for _ in range(depth)]
        )

        self.amp_head = UnsharedBandLinear(
            NUM_BANDS_32, 2 * dim, dim, 2 * MAX_BINS_32, zero_out=True
        )
        self.phase_head = UnsharedBandLinear(
            NUM_BANDS_32, 2 * dim, dim, 2 * MAX_BINS_32, zero_out=True
        )

        # Preserved-band protection ramp on FFT 1024 grid:
        # 0 below bin 60 (~2.81 kHz @ 48 kHz), smooth cubic ramp 60..84, 1 above bin 84
        bins = torch.arange(FREQ_BINS_1024, dtype=torch.float32)
        ramp = ((bins - 60.0) / 24.0).clamp(0.0, 1.0)
        self.register_buffer("high_support", ramp * ramp * (3.0 - 2.0 * ramp))

        valid_imag = torch.ones(FREQ_BINS_1024, dtype=torch.float32)
        valid_imag[0] = valid_imag[-1] = 0.0
        self.register_buffer("valid_imag", valid_imag)

        # Harmonic phase carrier fold [513, 513] from preserved 2.1-6.75 kHz (bins 46..144)
        carrier = torch.zeros(FREQ_BINS_1024, FREQ_BINS_1024, dtype=torch.float32)
        for k in range(FREQ_BINS_1024):
            src = k if k < 72 else (46 + ((k - 72) % 96))
            carrier[src, k] = 1.0
        self.register_buffer("carrier_fold", carrier)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def stft_1024(self, stereo_wave: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """stereo_wave: `[B, 2, L]` -> `(real, imag)` each `[B, 2, T, 513]`."""
        b, ch, length = stereo_wave.shape
        pad = N_FFT_TEACHER - HOP_TEACHER
        rem = (-length) % HOP_TEACHER
        padded = F.pad(stereo_wave.reshape(b * ch, length).float(), (pad, pad + rem))
        ri = F.conv1d(padded.unsqueeze(1), self.stft1024_kernel, stride=HOP_TEACHER)
        n_hops = ri.shape[-1]
        re = (
            ri[:, :FREQ_BINS_1024, :]
            .transpose(1, 2)
            .reshape(b, ch, n_hops, FREQ_BINS_1024)
        )
        im = (
            ri[:, FREQ_BINS_1024:, :]
            .transpose(1, 2)
            .reshape(b, ch, n_hops, FREQ_BINS_1024)
        )
        return re, im

    def istft_1024(
        self, spec_ri: tuple[torch.Tensor, torch.Tensor], length: int
    ) -> torch.Tensor:
        """spec_ri: `(real, imag)` `[B, 2, T, 513]` -> `stereo_wave [B, 2, length]`."""
        re, im = spec_ri
        b, ch, n_hops, _ = re.shape
        pad = N_FFT_TEACHER - HOP_TEACHER
        cart_ch = torch.cat(
            (
                re.reshape(b * ch, n_hops, FREQ_BINS_1024).transpose(1, 2),
                im.reshape(b * ch, n_hops, FREQ_BINS_1024).transpose(1, 2),
            ),
            dim=1,
        ).float()
        folded = F.conv_transpose1d(
            cart_ch, self.idft1024_kernel, stride=HOP_TEACHER
        ).squeeze(1)
        ones = torch.ones((1, 1, n_hops), device=re.device, dtype=torch.float32)
        norm = (
            F.conv_transpose1d(ones, self.winsq1024_kernel, stride=HOP_TEACHER)
            .squeeze(0)
            .squeeze(0)
            .clamp_min(1e-6)
        )
        wave = (folded / norm)[:, pad : pad + length]
        return wave.reshape(b, ch, length)

    def forward_spectra(
        self, dry_wave: torch.Tensor, sample_rates: torch.Tensor
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
        torch.Tensor,
        list[torch.Tensor],
    ]:
        """Predict raw `(re, im)`, deficit-fused `(re, im)`, gate map, and latents."""
        if dry_wave.ndim != 3 or dry_wave.shape[1] != 2:
            raise ValueError("expected stereo dry_wave [B, 2, L]")
        b, _, _ = dry_wave.shape
        with torch.autocast(device_type=dry_wave.device.type, enabled=False):
            real, imag = self.stft_1024(dry_wave.float())
            t = real.shape[2]
            power = real.square() + imag.square()
            mag = (power + 1e-24).sqrt()
            raw_db = 10.0 * power.clamp_min(1e-20).log10()

            low_rms = (
                power[..., 2:76].mean(dim=-1, keepdim=True).clamp_min(1e-20).sqrt()
            )
            edge_rms = (
                power[..., 48:150].mean(dim=-1, keepdim=True).clamp_min(1e-20).sqrt()
            )
            prev_power = F.pad(power[:, :, :-1, :], (0, 0, 1, 0))
            flux_rms = (
                F.relu(power[..., 40:170] - prev_power[..., 40:170])
                .mean(dim=-1, keepdim=True)
                .clamp_min(1e-20)
                .sqrt()
            )
            ref_anchor = (
                0.35 * low_rms.square()
                + 0.65 * edge_rms.square()
                + 1.6 * flux_rms.square()
            ).sqrt()

            anchor_norm = ref_anchor.clamp_min(1e-10)
            comp_mag = (mag / anchor_norm).clamp(1e-10, 1e4).pow(0.3)
            cos_p = real / mag.clamp_min(1e-12)
            sin_p = (imag / mag.clamp_min(1e-12)) * self.valid_imag
            re_c = comp_mag * cos_p
            im_c = comp_mag * sin_p
            db_norm = raw_db.clamp(-120.0, 60.0) / 60.0

            prev_db1 = F.pad(db_norm[:, :, :-1, :], (0, 0, 1, 0))
            pad4 = F.pad(db_norm[:, :, :-1, :], (0, 0, 4, 0))
            prev_db4 = (
                pad4[:, :, :-3] + pad4[:, :, 1:-2] + pad4[:, :, 2:-1] + pad4[:, :, 3:]
            ) * 0.25
            flux_fast = F.relu(db_norm - prev_db1) * 2.0
            flux_wide = F.relu(db_norm - prev_db4) * 1.5

            prev_re = F.pad(re_c[:, :, :-1, :], (0, 0, 1, 0))
            prev_im = F.pad(im_c[:, :, :-1, :], (0, 0, 1, 0))
            den = 1.0 + re_c.square() + im_c.square()
            coh_re = (re_c * prev_re + im_c * prev_im) / den
            coh_im = (im_c * prev_re - re_c * prev_im) / den

            stereo_diff = torch.stack(
                (db_norm[:, 0] - db_norm[:, 1], db_norm[:, 1] - db_norm[:, 0]), dim=1
            )

            eight_ch = torch.stack(
                (
                    db_norm,
                    flux_fast,
                    flux_wide,
                    re_c,
                    im_c,
                    coh_re,
                    coh_im,
                    stereo_diff,
                ),
                dim=3,
            )
            packed = (
                torch.matmul(eight_ch, self.band_gather)
                .reshape(b, 2, t, 8, NUM_BANDS_32, MAX_BINS_32)
                .permute(0, 1, 2, 4, 3, 5)
                .reshape(b, 2, t, NUM_BANDS_32, 8 * MAX_BINS_32)
            )

            cues = (
                torch.cat(
                    (
                        low_rms.log10().clamp(-6.0, 3.0) / 3.0,
                        edge_rms.log10().clamp(-6.0, 3.0) / 3.0,
                        flux_rms.log10().clamp(-6.0, 3.0) / 3.0,
                        ((sample_rates.float() - 44100.0) / 3900.0)
                        .view(b, 1, 1, 1)
                        .expand(b, 2, t, 1),
                    ),
                    dim=-1,
                )
                .unsqueeze(-2)
                .expand(b, 2, t, NUM_BANDS_32, 4)
            )
            band_in = torch.cat((packed, cues), dim=-1).reshape(
                b * 2 * t, NUM_BANDS_32, -1
            )

        local_tokens = self.band_encoder(band_in).reshape(
            b, 2, t, NUM_BANDS_32, self.dim
        )
        h = local_tokens + self.band_pos

        latents: list[torch.Tensor] = []
        for idx, blk in enumerate(self.blocks):
            if self.use_checkpoint and self.training:
                h = grad_checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h)
            if idx in (len(self.blocks) // 2 - 1, len(self.blocks) - 1):
                latents.append(h)

        dec_in = torch.cat((local_tokens, h), dim=-1).reshape(
            b * 2 * t, NUM_BANDS_32, 2 * self.dim
        )
        amp_packed = self.amp_head(dec_in).float()
        phs_packed = self.phase_head(dec_in).float()

        with torch.autocast(device_type=dry_wave.device.type, enabled=False):
            delta_db_b, gate_logit_b = amp_packed.chunk(2, dim=-1)
            d_re_b, d_im_b = phs_packed.chunk(2, dim=-1)

            def unpack_bins(z: torch.Tensor) -> torch.Tensor:
                return torch.matmul(
                    z.reshape(b, 2, t, NUM_BANDS_32 * MAX_BINS_32), self.band_scatter
                )

            delta_db = unpack_bins(delta_db_b)
            gate = torch.sigmoid(unpack_bins(gate_logit_b)) * self.high_support
            d_re = unpack_bins(d_re_b)
            d_im = unpack_bins(d_im_b) * self.valid_imag

            synth_db = -12.0 + 38.0 * torch.tanh(delta_db * 0.4)
            synth_amp = ref_anchor * torch.pow(10.0, synth_db / 20.0) * gate

            anc_re = torch.matmul(re_c, self.carrier_fold) + 1e-2
            anc_im = torch.matmul(im_c, self.carrier_fold) * self.valid_imag
            anc_inv = (anc_re.square() + anc_im.square() + 1e-8).rsqrt()
            base_re, base_im = anc_re * anc_inv, anc_im * anc_inv

            rot_re_raw = 1.0 + d_re
            rot_inv = (rot_re_raw.square() + d_im.square() + 1e-6).rsqrt()
            rot_re, rot_im = rot_re_raw * rot_inv, d_im * rot_inv

            unit_re = base_re * rot_re - base_im * rot_im
            unit_im = (base_re * rot_im + base_im * rot_re) * self.valid_imag

            raw_out = (
                real + synth_amp * unit_re,
                (imag + synth_amp * unit_im) * self.valid_imag,
            )
            fused_out = self._fuse_subband_deficit_v2((real, imag), raw_out, gate)
        return raw_out, fused_out, gate, latents

    def _fuse_subband_deficit_v2(
        self,
        dry_ri: tuple[torch.Tensor, torch.Tensor],
        pred_ri: tuple[torch.Tensor, torch.Tensor],
        gate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Real-valued subband-deficit spectral fusion (CUDA & XLA compatible)."""
        dry_re, dry_im = dry_ri
        pred_re, pred_im = pred_ri
        po = dry_re.square() + dry_im.square()
        pg = pred_re.square() + pred_im.square()
        floor = 1e-24

        band_counts = (
            self.band_gather.sum(dim=0).reshape(NUM_BANDS_32, MAX_BINS_32).sum(dim=-1)
        )
        b_mat = self.band_gather.reshape(FREQ_BINS_1024, NUM_BANDS_32, MAX_BINS_32).sum(
            dim=-1
        )
        b_mean_mat = b_mat / band_counts.clamp_min(1.0)

        dry_b = torch.matmul(po, b_mean_mat)
        pred_b = torch.matmul(pg, b_mean_mat)
        deficit_db_b = 10.0 * torch.log10((pred_b + floor) / (dry_b + floor))
        deficit_db = torch.matmul(deficit_db_b, b_mat.T)

        bin_def_db = 10.0 * torch.log10((pg + floor) / (po + floor))
        eff_def = torch.maximum(deficit_db, bin_def_db - 2.0)

        u = ((eff_def - 1.25) / 4.5).clamp(0.0, 1.0)
        blend = (u * u * (3.0 - 2.0 * u)) * self.high_support * gate.clamp(0.0, 1.0)
        mix_re = dry_re * (1.0 - blend) + pred_re * blend
        mix_im = (dry_im * (1.0 - blend) + pred_im * blend) * self.valid_imag
        mix_re = torch.cat((dry_re[..., :1], mix_re[..., 1:]), dim=-1)
        return mix_re, mix_im

    def forward(
        self, dry_wave: torch.Tensor, sample_rates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Return `(raw_wave [B,2,L], fused_wave [B,2,L], gate [B,2,T,513], latents)`."""
        length = dry_wave.shape[-1]
        raw_spec, fused_spec, gate, latents = self.forward_spectra(
            dry_wave, sample_rates
        )
        with torch.autocast(device_type=dry_wave.device.type, enabled=False):
            raw_wave = self.istft_1024(raw_spec, length)
            fused_wave = self.istft_1024(fused_spec, length)
        return raw_wave, fused_wave, gate, latents
