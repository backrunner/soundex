"""High-energy spectral restoration objectives, adversarial critics, and distillation.

Includes:
- `HighEnergyRestorationLoss`: 4-scale multiresolution magnitude, reference-energy
  weighted high-frequency focus, multi-window soft-peak subband envelope, onset
  attack flux, anti-needle regularity, and clean/silence protection.
- `MultiScaleHighBandDiscriminator`: 4-resolution phase-aware stereo high-band
  STFT discriminator (`1.94M` training-only parameters, `0 ms` inference cost).
- `distillation_loss`: ground-truth-primary student distillation from a frozen
  teacher (or larger student) on damaged pairs.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .stft import build_dft_kernels


class WeightNormConv2d(nn.Module):
    """Pure-tensor weight-normalized Conv2d compatible with CPU, CUDA, MPS, and XLA."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: tuple[int, int],
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0),
    ) -> None:
        super().__init__()
        self.stride = stride
        self.padding = padding
        conv = nn.Conv2d(
            in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding
        )
        v0 = conv.weight.detach().clone()
        g0 = v0.square().sum(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12).sqrt()
        self.weight_v = nn.Parameter(v0)
        self.weight_g = nn.Parameter(g0)
        assert conv.bias is not None
        self.bias = nn.Parameter(conv.bias.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_v = (
            self.weight_v.square()
            .sum(dim=(1, 2, 3), keepdim=True)
            .clamp_min(1e-12)
            .sqrt()
        )
        w = self.weight_v * (self.weight_g / norm_v)
        return F.conv2d(x, w, self.bias, stride=self.stride, padding=self.padding)


class HighEnergyRestorationLoss(nn.Module):
    """High-energy multiresolution spectral, soft-peak envelope, onset, and stereo loss.

    Guarantees exact stationarity (`loss == 0, grad == 0` on spectral terms) when
    `pred == ref` and finite gradients on silence and low-energy inputs.
    """

    def __init__(self, warmup_samples: int = 88 * 128) -> None:
        super().__init__()
        self.warmup_samples = warmup_samples
        self.fft_sizes = (256, 512, 1024, 2048)
        for n_fft in self.fft_sizes:
            self.register_buffer(f"stftk_{n_fft}", build_dft_kernels(n_fft)[0])
            f_bins = n_fft // 2 + 1
            lo_start = max(2, (n_fft * 3400) // 48000)
            edges = torch.linspace(lo_start, f_bins, 17, dtype=torch.long)
            bmat = torch.zeros(f_bins, 16, dtype=torch.float32)
            bexp = torch.zeros(16, f_bins, dtype=torch.float32)
            for idx in range(16):
                a, b = int(edges[idx]), max(int(edges[idx]) + 1, int(edges[idx + 1]))
                b = min(b, f_bins)
                a = min(a, b - 1)
                bmat[a:b, idx] = 1.0 / float(b - a)
                bexp[idx, a:b] = 1.0
            self.register_buffer(f"hi_bmat_{n_fft}", bmat)
            self.register_buffer(f"hi_bexp_{n_fft}", bexp)

    @staticmethod
    def _huber(diff: torch.Tensor, beta: float = 1e-3) -> torch.Tensor:
        ad = diff.abs()
        return torch.where(ad < beta, 0.5 * ad.square() / beta, ad - 0.5 * beta)

    def _scale_terms(
        self, pred_flat: torch.Tensor, ref_flat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(mr_mag, high_energy_focus, peak_env, onset_flux, anti_needle)`."""
        z = pred_flat.new_zeros(())
        mr_mag, he_focus, peak_env, onset_flux, anti_needle = z, z, z, z, z
        used = 0

        for n_fft in self.fft_sizes:
            hop = n_fft // 4
            if pred_flat.shape[-1] < n_fft + 4 * hop:
                continue
            used += 1
            stft_k = getattr(self, f"stftk_{n_fft}")
            bmat = getattr(self, f"hi_bmat_{n_fft}")
            bexp = getattr(self, f"hi_bexp_{n_fft}")
            f_bins = n_fft // 2 + 1

            ri_p = F.conv1d(pred_flat.unsqueeze(1), stft_k, stride=hop)
            ri_r = F.conv1d(ref_flat.unsqueeze(1), stft_k, stride=hop)
            pp = (
                ri_p[:, :f_bins, :].square() + ri_p[:, f_bins:, :].square()
            ).transpose(1, 2)
            pr = (
                ri_r[:, :f_bins, :].square() + ri_r[:, f_bins:, :].square()
            ).transpose(1, 2)

            lp = 10.0 * (pp + 1e-9).log10()
            lr = 10.0 * (pr + 1e-9).log10()

            # 1. Broadband multiresolution log-magnitude + smooth squared spectral convergence
            sc_den_sq = pr.sum(dim=(-2, -1)).clamp_min(1e-8)
            sc_num_sq = (
                ((pp + 1e-12).sqrt() - (pr + 1e-12).sqrt()).square().sum(dim=(-2, -1))
            )
            mr_mag = mr_mag + (
                self._huber(lp - lr).mean() / 10.0
                + 0.50 * (sc_num_sq / sc_den_sq).mean()
            )

            # 2. High-energy TF-cell focus (>= 5.2 kHz) weighted by detached reference energy
            hi_bin = max(2, (n_fft * 5200) // 48000)
            lp_hi = lp[:, :, hi_bin:]
            lr_hi = lr[:, :, hi_bin:]
            with torch.no_grad():
                base_r = lr_hi.mean(dim=-2, keepdim=True)
                loud_gate = torch.sigmoid((lr_hi - base_r) / 5.0) * torch.sigmoid(
                    (lr_hi + 68.0) / 6.0
                )
                cell_w = 1.0 + 6.0 * loud_gate
                cell_w = cell_w / cell_w.mean().clamp_min(1e-6)

            cell_diff = lr_hi - lp_hi
            asym_w = torch.where(cell_diff > 0.0, 1.5, 1.0)
            he_focus = (
                he_focus + (self._huber(cell_diff) * cell_w * asym_w).mean() / 10.0
            )

            # 3. Linear-pooled subband calibration + multi-window soft-peak envelope loss
            bp = 10.0 * (torch.matmul(pp, bmat) + 1e-9).log10()
            br = 10.0 * (torch.matmul(pr, bmat) + 1e-9).log10()
            band_diff = br - bp
            band_asym = torch.where(band_diff > 0.0, 1.45, 1.0)
            band_mean_err = (self._huber(band_diff) * band_asym).mean()

            peak_err = z
            for k_win in (4, 12):
                if bp.shape[1] >= k_win:
                    tau = 2.5
                    pk_p = tau * torch.logsumexp(
                        bp.unfold(1, k_win, max(1, k_win // 2)) / tau, dim=-1
                    )
                    pk_r = tau * torch.logsumexp(
                        br.unfold(1, k_win, max(1, k_win // 2)) / tau, dim=-1
                    )
                    p_diff = pk_r - pk_p
                    peak_err = (
                        peak_err
                        + (
                            self._huber(p_diff) * torch.where(p_diff > 0, 1.6, 1.0)
                        ).mean()
                    )
            peak_env = peak_env + (band_mean_err + 0.5 * peak_err) / 10.0

            # 4. Signed temporal dynamics + positive transient attack onset supervision
            dp_b = bp[:, 1:, :] - bp[:, :-1, :]
            dr_b = br[:, 1:, :] - br[:, :-1, :]
            atk_p = F.softplus(dp_b * 4.0) / 4.0
            atk_r = F.softplus(dr_b * 4.0) / 4.0
            dp_bin = lp_hi[:, 1:, :] - lp_hi[:, :-1, :]
            dr_bin = lr_hi[:, 1:, :] - lr_hi[:, :-1, :]
            onset_flux = (
                onset_flux
                + (
                    self._huber(dp_b - dr_b).mean()
                    + 1.2 * self._huber(atk_p - atk_r).mean()
                    + 0.4 * (self._huber(dp_bin - dr_bin) * cell_w[:, 1:, :]).mean()
                )
                / 10.0
            )

            # 5. Anti-needle guard against artificial narrowband spikes >6 dB sharper than ref
            lo_hi = max(2, (n_fft * 3400) // 48000)
            bp_bins = torch.matmul(bp, bexp)[:, :, lo_hi:]
            br_bins = torch.matmul(br, bexp)[:, :, lo_hi:]
            crest_p = lp[:, :, lo_hi:] - bp_bins
            crest_r = lr[:, :, lo_hi:] - br_bins
            needle = F.relu(crest_p - crest_r - 6.0)
            anti_needle = anti_needle + self._huber(needle).mean() / 5.0

        denom = float(max(1, used))
        return (
            mr_mag / denom,
            he_focus / denom,
            peak_env / denom,
            onset_flux / denom,
            anti_needle / denom,
        )

    def forward(
        self,
        raw_wave: torch.Tensor,
        fused_wave: torch.Tensor,
        ref_wave: torch.Tensor,
        dry_wave: torch.Tensor,
        gate_map: torch.Tensor,
        is_clean_or_dark: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute joint raw + fused paired restoration loss after warmup trim."""
        bsz, _, total = fused_wave.shape
        trim = min(total // 3, self.warmup_samples)
        rw = raw_wave[:, :, trim:].float()
        fw = fused_wave[:, :, trim:].float()
        tw = ref_wave[:, :, trim : trim + fw.shape[-1]].float()
        dw = dry_wave[:, :, trim : trim + fw.shape[-1]].float()

        f_mid, f_side = 0.5 * (fw[:, 0] + fw[:, 1]), 0.5 * (fw[:, 0] - fw[:, 1])
        t_mid, t_side = 0.5 * (tw[:, 0] + tw[:, 1]), 0.5 * (tw[:, 0] - tw[:, 1])

        pred_views = torch.cat(
            (fw.reshape(bsz * 2, -1), rw.reshape(bsz * 2, -1), f_mid, f_side), dim=0
        )
        ref_views = torch.cat(
            (tw.reshape(bsz * 2, -1), tw.reshape(bsz * 2, -1), t_mid, t_side), dim=0
        )

        mr_mag, he_focus, peak_env, onset_flux, anti_needle = self._scale_terms(
            pred_views, ref_views
        )

        clean_edit = (
            (fw - dw).abs().mean(dim=(1, 2)) * is_clean_or_dark.float()
        ).mean() * 25.0
        gate_tail = gate_map[:, :, gate_map.shape[2] // 4 :, :].float()
        gate_excess = self._huber(F.relu(gate_tail - 0.015))
        clean_gate = (gate_excess * is_clean_or_dark.float().view(bsz, 1, 1, 1)).mean()
        clean_guard = clean_edit + clean_gate

        total_loss = (
            0.80 * mr_mag
            + 1.60 * he_focus
            + 1.45 * peak_env
            + 0.85 * onset_flux
            + 0.35 * anti_needle
            + 1.00 * clean_guard
        )
        metrics = {
            "total_rec": float(total_loss.detach()),
            "mr_mag": float(mr_mag.detach()),
            "he_focus": float(he_focus.detach()),
            "peak_env": float(peak_env.detach()),
            "onset_flux": float(onset_flux.detach()),
            "anti_needle": float(anti_needle.detach()),
            "clean_guard": float(clean_guard.detach()),
        }
        return total_loss, metrics


class PhaseAwareSTFTCritic(nn.Module):
    """Single-scale 2D critic over `[log_power, cos(dphi_t), sin(dphi_t)]` >= 3.2 kHz."""

    def __init__(self, n_fft: int, hop: int) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("stft_k", build_dft_kernels(n_fft)[0])
        self.convs = nn.ModuleList(
            [
                WeightNormConv2d(
                    12, 48, kernel_size=(3, 5), stride=(1, 2), padding=(1, 2)
                ),
                WeightNormConv2d(
                    48, 96, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2)
                ),
                WeightNormConv2d(
                    96, 128, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1)
                ),
                WeightNormConv2d(
                    128, 128, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1)
                ),
                WeightNormConv2d(
                    128, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)
                ),
            ]
        )
        self.head = WeightNormConv2d(128, 1, kernel_size=(3, 3), padding=(1, 1))

    def forward(
        self, stereo_wave: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        bsz, _, samples = stereo_wave.shape
        mid = 0.5 * (stereo_wave[:, 0] + stereo_wave[:, 1])
        side = 0.5 * (stereo_wave[:, 0] - stereo_wave[:, 1])
        views = torch.stack(
            (stereo_wave[:, 0], stereo_wave[:, 1], mid, side), dim=1
        ).reshape(bsz * 4, samples)
        f_bins = self.n_fft // 2 + 1
        ri = F.conv1d(views.float().unsqueeze(1), self.stft_k, stride=self.hop)
        lo_bin = max(1, (self.n_fft * 3200) // 48000)
        sh_re = ri[:, lo_bin:f_bins, :].transpose(1, 2)
        sh_im = ri[:, f_bins + lo_bin :, :].transpose(1, 2)

        power = sh_re.square() + sh_im.square()
        log_p = 0.2 * torch.log10(power + 1e-9)

        prev_re = F.pad(sh_re[:, :-1, :], (0, 0, 1, 0))
        prev_im = F.pad(sh_im[:, :-1, :], (0, 0, 1, 0))
        prod_re = sh_re * prev_re + sh_im * prev_im
        prod_im = sh_im * prev_re - sh_re * prev_im
        p_norm = (prod_re.square() + prod_im.square() + 1e-12).rsqrt()
        active = torch.sigmoid((10.0 * torch.log10(power + 1e-12) + 65.0) / 6.0)
        cos_dp = prod_re * p_norm * active
        sin_dp = prod_im * p_norm * active

        feat = (
            torch.stack((log_p, cos_dp, sin_dp), dim=1)
            .reshape(bsz, 12, sh_re.shape[1], sh_re.shape[2])
            .contiguous()
        )
        fmaps: list[torch.Tensor] = []
        for conv in self.convs:
            feat = F.leaky_relu(conv(feat), 0.2)
            fmaps.append(feat)
        return self.head(feat), fmaps


class MultiScaleHighBandDiscriminator(nn.Module):
    """4-resolution phase-aware stereo high-band STFT discriminator (training-only)."""

    def __init__(self) -> None:
        super().__init__()
        self.critics = nn.ModuleList(
            [
                PhaseAwareSTFTCritic(256, 64),
                PhaseAwareSTFTCritic(512, 128),
                PhaseAwareSTFTCritic(1024, 256),
                PhaseAwareSTFTCritic(2048, 512),
            ]
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, stereo_wave: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        logits, fmaps = [], []
        for critic in self.critics:
            lg, fm = critic(stereo_wave)
            logits.append(lg)
            fmaps.append(fm)
        return logits, fmaps


def discriminator_hinge_loss(
    real_logits: list[torch.Tensor], fake_logits: list[torch.Tensor]
) -> torch.Tensor:
    loss = real_logits[0].new_zeros(())
    for rl, fl in zip(real_logits, fake_logits, strict=True):
        loss = loss + (F.relu(1.0 - rl).mean() + F.relu(1.0 + fl).mean())
    return loss / len(real_logits)


def generator_adv_and_fm_loss(
    real_fmaps: list[list[torch.Tensor]],
    fake_logits: list[torch.Tensor],
    fake_fmaps: list[list[torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    adv = fake_logits[0].new_zeros(())
    for fl in fake_logits:
        adv = adv + F.relu(1.0 - fl).mean()
    adv = adv / len(fake_logits)

    fm = fake_logits[0].new_zeros(())
    count = 0
    for rf_list, ff_list in zip(real_fmaps, fake_fmaps, strict=True):
        for rf, ff in zip(rf_list, ff_list, strict=True):
            fm = fm + (ff - rf.detach()).abs().mean()
            count += 1
    fm = fm / max(1, count)
    return adv, fm


def distillation_loss(
    student_wave: torch.Tensor,
    teacher_wave: torch.Tensor,
    ref_wave: torch.Tensor,
    dry_wave: torch.Tensor,
    student_gate: torch.Tensor,
    is_clean_or_dark: torch.Tensor,
    base_criterion: HighEnergyRestorationLoss,
    *,
    teacher_weight: float = 0.45,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Ground-truth-primary high-energy distillation from frozen teacher to student.

    1. Primary supervision (`1.0x`) compares the student directly against the paired
       lossless reference.
    2. Auxiliary distillation (`teacher_weight`) transfers high-energy spectral,
       peak-envelope, and onset structure from the frozen teacher on damaged pairs only.
    """
    gt_loss, metrics = base_criterion(
        student_wave, student_wave, ref_wave, dry_wave, student_gate, is_clean_or_dark
    )
    active = (~is_clean_or_dark).float()
    if teacher_weight <= 0.0 or active.sum() < 0.5:
        metrics["distill_kd"] = 0.0
        metrics["total_distill"] = float(gt_loss.detach())
        return gt_loss, metrics

    trim = min(student_wave.shape[-1] // 3, base_criterion.warmup_samples)
    sw = student_wave[:, :, trim:].float()
    tw = teacher_wave[:, :, trim : trim + sw.shape[-1]].detach().float()

    mask = active.view(-1, 1)
    s_flat = sw.reshape(sw.shape[0] * 2, -1) * mask.repeat_interleave(2, dim=0)
    t_flat = tw.reshape(tw.shape[0] * 2, -1) * mask.repeat_interleave(2, dim=0)

    kd_mag, kd_he, kd_peak, kd_onset, _ = base_criterion._scale_terms(s_flat, t_flat)
    frac = (active.sum() / float(len(active))).clamp_min(1e-3)
    kd_total = (0.5 * kd_mag + 1.2 * kd_he + 1.2 * kd_peak + 0.6 * kd_onset) / frac

    combined = gt_loss + teacher_weight * kd_total
    metrics["distill_kd"] = float(kd_total.detach())
    metrics["total_distill"] = float(combined.detach())
    return combined, metrics
