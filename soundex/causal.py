"""SoundEx causal spectral reconstruction with explicit stream state.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import math
from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F

# 16 sub-bands across 129 bins (at 48 kHz, 187.5 Hz/bin):
# Low preserved anchors (0..18 ~ 0-3.38 kHz): 4 bands
# Mid-high retained/hole region (18..58 ~ 3.38-10.88 kHz): 5 bands
# High restoration region (58..129 ~ 10.88-24.0 kHz): 7 bands
BAND_EDGES_16: tuple[int, ...] = (
    0,
    4,
    8,
    13,
    18,
    24,
    31,
    39,
    48,
    58,
    69,
    80,
    92,
    104,
    116,
    123,
    129,
)
NUM_BANDS = len(BAND_EDGES_16) - 1
MAX_BAND_BINS = max(hi - lo for lo, hi in pairwise(BAND_EDGES_16))  # 12 bins
FREQ_BINS = 129
PREV_FRAME_STATE = (
    3 * FREQ_BINS
)  # prev_db_norm (129) + prev_real_comp (129) + prev_imag_comp (129)


def band_ranges_16() -> tuple[tuple[int, int], ...]:
    return tuple(pairwise(BAND_EDGES_16))


class BatchedBandMLP(nn.Module):
    """Fused per-band 2-layer MLP (`NUM_BANDS` independent weight matrices in 2 batched MatMuls)."""

    def __init__(
        self,
        num_bands: int,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        pre_norm: bool = False,
        mid_norm: bool = True,
        zero_init_out: bool = False,
    ) -> None:
        super().__init__()
        self.pre_norm = nn.LayerNorm(in_dim) if pre_norm else None
        self.mid_norm = nn.LayerNorm(hidden_dim) if mid_norm else None
        self.w1 = nn.Parameter(torch.empty(num_bands, in_dim, hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(1, 1, num_bands, hidden_dim))
        self.w2 = nn.Parameter(torch.empty(num_bands, hidden_dim, out_dim))
        self.b2 = nn.Parameter(torch.zeros(1, 1, num_bands, out_dim))

        bound1 = 1.0 / math.sqrt(in_dim)
        nn.init.uniform_(self.w1, -bound1, bound1)
        if zero_init_out:
            nn.init.normal_(self.w2, mean=0.0, std=1e-3)
        else:
            bound2 = 1.0 / math.sqrt(hidden_dim)
            nn.init.uniform_(self.w2, -bound2, bound2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: `[B, T, NUM_BANDS, in_dim]` -> `[B, T, NUM_BANDS, out_dim]`."""
        if self.pre_norm is not None:
            x = self.pre_norm(x)
        # Transpose to [N, B*T, in_dim] @ [N, in_dim, H] -> single batched ONNX MatMul
        bsz, frames, bands, in_d = x.shape
        x_n = x.permute(2, 0, 1, 3).reshape(bands, bsz * frames, in_d)
        h = (
            torch.bmm(x_n, self.w1).reshape(bands, bsz, frames, -1).permute(1, 2, 0, 3)
            + self.b1
        )
        if self.mid_norm is not None:
            h = self.mid_norm(h)
        h = F.gelu(h)
        h_n = h.permute(2, 0, 1, 3).reshape(bands, bsz * frames, -1)
        out = (
            torch.bmm(h_n, self.w2).reshape(bands, bsz, frames, -1).permute(1, 2, 0, 3)
            + self.b2
        )
        return out


class CausalDilatedGatedBlock(nn.Module):
    """1:1 MAC-per-parameter causal dilated ConvNeXt/GLU block with explicit state."""

    def __init__(self, width: int, dilation: int) -> None:
        super().__init__()
        self.width = width
        self.dilation = dilation
        self.norm = nn.LayerNorm(width)
        self.depthwise = nn.Conv1d(
            width, width, kernel_size=2, dilation=dilation, groups=width
        )
        self.pw_expand = nn.Linear(width, width * 2)
        self.pw_proj = nn.Linear(width, width)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x: `[B, T, W]`, state: `[B, dilation, W]` -> `(y, next_state)`."""
        normed = self.norm(x)
        history = torch.cat((state, normed), dim=1)
        temporal = self.depthwise(history.transpose(1, 2)).transpose(1, 2)
        val, gate = self.pw_expand(temporal).chunk(2, dim=-1)
        gated = F.gelu(val) * torch.sigmoid(gate)
        y = x + 0.35 * self.pw_proj(gated)
        return y, history[:, -self.dilation :]


class CausalBandSplitGenerator(nn.Module):
    """Reconstruct log magnitude and phase for one or more independent channels.

    The input is [channels, 2, frames, 129]. The planes contain dB magnitude
    and phase in radians. Pass state from the preceding call for each stream.
    """

    def __init__(
        self,
        token_width: int = 96,
        temporal_state_width: int | None = None,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
        gru_layers: int = 1,
        attn_heads: int = 4,
        *,
        unit_circle_phase: bool = False,
        deadzone_gate: bool = False,
        history_window: int | None = None,
    ) -> None:
        super().__init__()
        if token_width < 16:
            raise ValueError("token_width must be >= 16")
        del (
            temporal_state_width,
            attn_heads,
        )  # preserved for checkpoint config compatibility
        self.kind = "tcn"  # Compatible with schema 2.0 `soundex.temporal_kind`
        self.width = token_width
        self.token_width = token_width
        self.unit_circle_phase = bool(unit_circle_phase)
        self.deadzone_gate = bool(deadzone_gate)
        # Map `token_width` (64 / 96 / 112) cleanly to 1:1-MAC backbone width (160 / 240 / 280)
        self.band_dim = max(16, token_width // 3)
        self.backbone_width = (token_width * 5) // 2
        self.dilations = dilations
        self.gru_layers = gru_layers
        self.ranges = band_ranges_16()

        self.conv_state_floats = sum(dilations) * self.backbone_width
        self.gru_state_floats = gru_layers * self.backbone_width
        self.state_size = (
            PREV_FRAME_STATE + self.conv_state_floats + self.gru_state_floats
        )
        if self.state_size > 32768:
            raise ValueError(
                f"state_size {self.state_size} exceeds schema 2.0 limit 32768"
            )

        # Static gather [129, 16*12] fuses all 16 sub-band slices into one MatMul
        gather = torch.zeros(FREQ_BINS, NUM_BANDS * MAX_BAND_BINS, dtype=torch.float32)
        for b_idx, (lo, hi) in enumerate(self.ranges):
            for k in range(lo, hi):
                slot = b_idx * MAX_BAND_BINS + (k - lo)
                gather[k, slot] = 1.0
        self.register_buffer("band_gather", gather)

        # Dedicated unshared 16-band encoder: [B, T, 16, 74] -> [B, T, 16, band_dim]
        self.band_encoder = BatchedBandMLP(
            NUM_BANDS,
            6 * MAX_BAND_BINS + 2,
            self.band_dim * 2,
            self.band_dim,
            pre_norm=False,
            mid_norm=True,
            zero_init_out=False,
        )

        split_total = NUM_BANDS * self.band_dim
        self.cross_band_in = nn.Sequential(
            nn.LayerNorm(split_total),
            nn.Linear(split_total, self.backbone_width),
            nn.GELU(),
        )

        self.temporal_blocks = nn.ModuleList(
            [CausalDilatedGatedBlock(self.backbone_width, d) for d in dilations]
        )

        self.pre_gru_norm = nn.LayerNorm(self.backbone_width)
        self.causal_gru = nn.GRU(
            self.backbone_width,
            self.backbone_width,
            num_layers=gru_layers,
            batch_first=True,
        )

        # Dual-stream Amplitude+Gate and Phase/Direction heads conditioned on both
        # fine band-local tokens (`split_total`) and cross-band temporal context (`backbone_width`)
        head_in = split_total + self.backbone_width
        self.amp_head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, self.backbone_width),
            nn.GELU(),
            nn.Linear(self.backbone_width, 2 * FREQ_BINS),
        )
        self.phase_head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, self.backbone_width),
            nn.GELU(),
            nn.Linear(self.backbone_width, 2 * FREQ_BINS),
        )
        for head in (self.amp_head, self.phase_head):
            last = head[-1]
            assert isinstance(last, nn.Linear)
            nn.init.normal_(last.weight, std=1e-3)
            nn.init.zeros_(last.bias)

        # Smooth preserved-band protection ramp: 0 below bin 16 (~3.0 kHz), 1 above bin 23 (~4.3 kHz)
        bins = torch.arange(FREQ_BINS, dtype=torch.float32)
        support = ((bins - 16.0) / 7.0).clamp(0.0, 1.0)
        support = support * support * (3.0 - 2.0 * support)
        self.register_buffer("high_support", support)

        valid_imag = torch.ones(FREQ_BINS, dtype=torch.float32)
        valid_imag[0] = valid_imag[-1] = 0.0
        self.register_buffer("valid_imag", valid_imag)

        # Harmonic anchor carrier fold [129, 129]: maps high bins into preserved 2.25-6.75 kHz
        # carrier bins (12..36) so unit-circle phase rotation inherits natural L/R stereo phase differences.
        carrier_fold = torch.zeros(FREQ_BINS, FREQ_BINS, dtype=torch.float32)
        for k in range(FREQ_BINS):
            src_k = k if k < 18 else (12 + ((k - 18) % 24))
            carrier_fold[src_k, k] = 1.0
        self.register_buffer("carrier_fold", carrier_fold)
        self.context = None
        if history_window is not None:
            from .rolling_spectrum import RollingSpectrum

            self.context = RollingSpectrum(history_window, self.band_dim)
            self.state_size += self.context.state_size
            if self.state_size > 32768:
                raise ValueError("trailing context exceeds schema 2.0 state limit")

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def initial_state(
        self, batch: int, *, device: torch.device | str | None = None
    ) -> torch.Tensor:
        return torch.zeros(batch, self.state_size, dtype=torch.float32, device=device)

    def forward_cartesian(
        self,
        features: torch.Tensor,
        state: torch.Tensor,
        sample_rate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(predicted_cartesian [B,2,T,129], next_state [B,S], gate_map [B,T,129])`."""
        bsz, _, frames, _ = features.shape
        raw_db = features[:, 0].clamp(-200.0, 80.0)
        phase = features[:, 1]

        mag = torch.pow(10.0, raw_db / 20.0)
        cos_p = torch.cos(phase)
        sin_p = torch.sin(phase) * self.valid_imag
        real = mag * cos_p
        imag = mag * sin_p

        # Per-frame 0-4 kHz broadband RMS anchor
        low_rms = (
            mag[..., 1:22].square().mean(dim=-1, keepdim=True).clamp_min(1e-20).sqrt()
        )
        comp_mag = (mag / low_rms).clamp_min(1e-10).pow(0.3)
        real_comp = comp_mag * cos_p
        imag_comp = comp_mag * sin_p
        db_norm = raw_db.clamp(-120.0, 60.0) / 60.0

        prev_db0 = state[:, 0:FREQ_BINS]
        prev_re0 = state[:, FREQ_BINS : 2 * FREQ_BINS]
        prev_im0 = state[:, 2 * FREQ_BINS : 3 * FREQ_BINS]

        prev_db = torch.cat((prev_db0.unsqueeze(1), db_norm[:, :-1]), dim=1)
        prev_re = torch.cat((prev_re0.unsqueeze(1), real_comp[:, :-1]), dim=1)
        prev_im = torch.cat((prev_im0.unsqueeze(1), imag_comp[:, :-1]), dim=1)

        pos_flux = F.relu(db_norm - prev_db) * 2.0
        coh_denom = 1.0 + (real_comp.square() + imag_comp.square())
        coh_real = (real_comp * prev_re + imag_comp * prev_im) / coh_denom
        coh_imag = (imag_comp * prev_re - real_comp * prev_im) / coh_denom

        loudness_feat = (
            low_rms.log10().unsqueeze(-1).expand(bsz, frames, NUM_BANDS, 1) / 5.0
        )
        rate_feat = (
            ((sample_rate - 44100.0) / 3900.0)
            .view(bsz, 1, 1, 1)
            .expand(bsz, frames, NUM_BANDS, 1)
        )

        six_ch = torch.stack(
            (db_norm, pos_flux, real_comp, imag_comp, coh_real, coh_imag), dim=2
        )
        padded_bands = (
            torch.matmul(six_ch, self.band_gather)
            .reshape(bsz, frames, 6, NUM_BANDS, MAX_BAND_BINS)
            .permute(0, 1, 3, 2, 4)
            .reshape(bsz, frames, NUM_BANDS, 6 * MAX_BAND_BINS)
        )
        band_local = self.band_encoder(
            torch.cat((padded_bands, loudness_feat, rate_feat), dim=-1)
        ).reshape(bsz, frames, NUM_BANDS * self.band_dim)

        context_state = ()
        if self.context is not None:
            extra, update = self.context(
                real, imag, state[:, -self.context.state_size :], self.band_gather
            )
            band_local = band_local + extra
            context_state = (update,)

        x = self.cross_band_in(band_local)
        offset = PREV_FRAME_STATE
        next_conv_states = []
        for tblock, d in zip(self.temporal_blocks, self.dilations, strict=True):
            count = d * self.backbone_width
            t_hist = state[:, offset : offset + count].reshape(
                bsz, d, self.backbone_width
            )
            x, t_next = tblock(x, t_hist)
            next_conv_states.append(t_next.reshape(bsz, count))
            offset += count

        gru_raw = state[:, offset : offset + self.gru_state_floats]
        h0 = (
            gru_raw.reshape(bsz, self.gru_layers, self.backbone_width)
            .transpose(0, 1)
            .contiguous()
        )
        gru_out, hn = self.causal_gru(self.pre_gru_norm(x), h0)
        x_ctx = x + 0.5 * gru_out
        next_gru_state = hn.transpose(0, 1).reshape(bsz, self.gru_state_floats)

        dec_in = torch.cat((band_local, x_ctx), dim=-1)
        delta_db_bins, gate_logits_bins = self.amp_head(dec_in).split(FREQ_BINS, dim=-1)
        delta_re_bins, delta_im_bins = self.phase_head(dec_in).split(FREQ_BINS, dim=-1)

        raw_gate = torch.sigmoid(gate_logits_bins)
        if self.deadzone_gate:
            gate = (F.relu(raw_gate - 0.12) / 0.88).square() * self.high_support
            synth_db_offset = -12.0 + 28.0 * torch.tanh(delta_db_bins * 0.45)
            gate_report = raw_gate * self.high_support
        elif self.unit_circle_phase:
            # Smooth never-zero-gradient sigmoid gate + [-32, +16] dB dynamic offset around low_rms
            gate = raw_gate * self.high_support
            synth_db_offset = -8.0 + 24.0 * torch.tanh(delta_db_bins * 0.5)
            gate_report = gate
        else:
            gate = raw_gate * self.high_support
            synth_db_offset = 18.0 * torch.tanh(delta_db_bins * 0.5)
            gate_report = gate
        synth_amp = low_rms * torch.pow(10.0, synth_db_offset / 20.0) * gate

        if self.unit_circle_phase:
            anc_re = torch.matmul(real_comp, self.carrier_fold)
            anc_im = torch.matmul(imag_comp, self.carrier_fold) * self.valid_imag
            anc_re_safe = anc_re + 1e-2
            anc_norm = (anc_re_safe.square() + anc_im.square() + 1e-8).sqrt()
            base_re = anc_re_safe / anc_norm
            base_im = anc_im / anc_norm

            rot_raw_re = 1.0 + delta_re_bins
            rot_raw_im = delta_im_bins * self.valid_imag
            rot_norm = (rot_raw_re.square() + rot_raw_im.square() + 1e-6).sqrt()
            rot_re = rot_raw_re / rot_norm
            rot_im = rot_raw_im / rot_norm

            unit_re = base_re * rot_re - base_im * rot_im
            unit_im = (base_re * rot_im + base_im * rot_re) * self.valid_imag
        else:
            d_re = torch.tanh(delta_re_bins)
            d_im = torch.tanh(delta_im_bins) * self.valid_imag
            dir_norm = (d_re.square() + d_im.square() + 1.0).sqrt()
            unit_re = d_re / dir_norm
            unit_im = d_im / dir_norm

        out_real = real + synth_amp * unit_re
        out_imag = (imag + synth_amp * unit_im) * self.valid_imag

        next_state = torch.cat(
            (
                db_norm[:, -1],
                real_comp[:, -1],
                imag_comp[:, -1],
                *next_conv_states,
                next_gru_state,
                *context_state,
            ),
            dim=1,
        )
        return torch.stack((out_real, out_imag), dim=1), next_state, gate_report

    def forward(
        self,
        features: torch.Tensor,
        state: torch.Tensor,
        sample_rate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cartesian, next_state, _ = self.forward_cartesian(features, state, sample_rate)
        real, imag = cartesian[:, 0], cartesian[:, 1]
        power = real.square() + imag.square()
        magnitude_db = 10.0 * power.clamp_min(1e-20).log10()
        safe_real = torch.where(power > 1e-20, real, torch.ones_like(real) * 1e-10)
        safe_imag = torch.where(power > 1e-20, imag, torch.zeros_like(imag))
        phase = torch.atan2(safe_imag, safe_real)
        return torch.stack((magnitude_db, phase), dim=1), next_state


STREAMING_CONFIGS: dict[str, dict[str, object]] = {
    "live": {
        "token_width": 96,
        "dilations": (1, 2, 4, 8, 16),
        "gru_layers": 1,
        "history_window": 256,
    },
    "wide": {
        "token_width": 192,
        "dilations": (1, 2, 4, 8, 16),
        "gru_layers": 1,
        "history_window": 256,
    },
    "pro": {
        "token_width": 216,
        "dilations": (1, 2, 4, 8, 16),
        "gru_layers": 2,
        "history_window": 2048,
    },
    "ultra": {
        "token_width": 360,
        "dilations": (1, 2, 4, 8, 8),
        "gru_layers": 4,
        "history_window": 2048,
    },
}

STREAMING_ALIASES: dict[str, str] = {
    "lite": "live",
    "tier3_lite_cpu": "live",
    "tier2_pro_cpu": "pro",
    "tier1_ultra_gpu": "ultra",
}


def resolve_streaming_size(size: str) -> str:
    canonical = STREAMING_ALIASES.get(size, size)
    if canonical not in STREAMING_CONFIGS:
        expected = tuple(STREAMING_CONFIGS)
        raise ValueError(f"unknown streaming size {size!r}; expected one of {expected}")
    return canonical


def build_streaming_model(size: str = "live") -> CausalBandSplitGenerator:
    """Build a randomly initialized causal streaming model with explicit state."""
    canonical = resolve_streaming_size(size)
    cfg = STREAMING_CONFIGS[canonical]
    return CausalBandSplitGenerator(
        unit_circle_phase=True,
        deadzone_gate=False,
        **cfg,
    )
