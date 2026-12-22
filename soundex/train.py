"""Resumable training and distillation CLI for SoundEx models.

Supports two stages over aligned lossless/degraded stereo `.npz` pair manifests:
1. `teacher`: trains `BSRoFormerTeacher` (`small`, `medium`, `large`, `xl`) with
   `HighEnergyRestorationLoss` and Stage-2 `MultiScaleHighBandDiscriminator`
   adversarial + paired feature-matching supervision, writing atomic checkpoints
   and periodic HTML spectral diagnostics.
2. `distill`: distills a frozen offline teacher (or larger streaming model) into
   a causal streaming student (`live`, `wide`, `pro`, `ultra`) with ground-truth-
   primary supervision (`--teacher-weight 0.0` runs a matched direct student control).

Runs across CUDA (BF16 on SM >= 8, FP16 + GradScaler on Turing/SM < 8),
XLA / TPU (BF16 via `torch_xla`), MPS, and CPU.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .causal import (
    STREAMING_ALIASES,
    STREAMING_CONFIGS,
    build_streaming_model,
    resolve_streaming_size,
)
from .losses import (
    HighEnergyRestorationLoss,
    MultiScaleHighBandDiscriminator,
    discriminator_hinge_loss,
    distillation_loss,
    generator_adv_and_fm_loss,
)
from .stft import causal_stft_256, causal_wola_256
from .teacher import (
    TEACHER_ALIASES,
    TEACHER_CONFIGS,
    BSRoFormerTeacher,
    resolve_teacher_size,
)

# 384 hops = 49,152 samples (~1.024 s @ 48 kHz, ~1.115 s @ 44.1 kHz; 88 warmup + 296 supervised)
DEFAULT_CROP_HOPS = 384


def resolve_accelerator(device_arg: str):
    """Return `(torch.device, is_xla, xm_module_or_None)` for CUDA, XLA/TPU, MPS, or CPU."""
    if device_arg in ("auto", "xla"):
        try:
            import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

            if device_arg == "xla" or not torch.cuda.is_available():
                return xm.xla_device(), True, xm
        except Exception:
            if device_arg == "xla":
                raise
    if device_arg in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda"), False, None
    if device_arg in ("auto", "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), False, None
    return torch.device("cpu"), False, None


def _resolve_amp(
    dev: torch.device, is_xla: bool
) -> tuple[bool, torch.dtype, bool, str]:
    if is_xla:
        return True, torch.bfloat16, False, "xla"
    if dev.type == "cuda":
        major, _ = torch.cuda.get_device_capability(dev)
        if major >= 8:
            return True, torch.bfloat16, False, "cuda"
        return True, torch.float16, True, "cuda"
    return False, torch.float32, False, dev.type


class AlignedPairDataset(Dataset):
    """Balanced multi-genre aligned lossless/degraded stereo crop dataset.

    Each JSON Lines entry in `pairs_manifest` must specify:
      - `pair_file`: path to an `.npz` file containing `clean` and `degraded`
        float32 arrays of shape `[2, N]`, aligned to zero lag.

    Optional metadata keys:
      - `sample_rate`: `44100` or `48000` (default `44100`)
      - `genre`: genre label used for inverse-sqrt frequency balancing
      - `corpus`: `"music"` (default) or `"speech"`
      - `weight`: optional positive float sampling weight multiplier (default `1.0`)
      - `band_limited_master`: `true` for naturally band-limited masters protected
        by the clean/dark guard (default `false`)
    """

    def __init__(
        self,
        pairs_manifest: Path,
        *,
        total_draws: int,
        crop_hops: int = DEFAULT_CROP_HOPS,
        seed: int = 1721,
    ) -> None:
        self.rows = [json.loads(line) for line in pairs_manifest.open() if line.strip()]
        if not self.rows:
            raise ValueError(f"no aligned pairs found in {pairs_manifest}")
        self.crop_samples = crop_hops * 128
        self.total_draws = total_draws
        self.seed = seed

        music_idx, speech_idx, piano_idx = [], [], []
        for idx, row in enumerate(self.rows):
            if row.get("corpus") == "speech" or row.get("genre") == "speech":
                speech_idx.append(idx)
            elif row.get("genre") == "classical_piano":
                piano_idx.append(idx)
            else:
                music_idx.append(idx)
        if not music_idx:
            music_idx = list(range(len(self.rows)))
        self.music_idx = np.asarray(music_idx, dtype=np.int64)
        self.speech_idx = np.asarray(speech_idx, dtype=np.int64)
        self.piano_idx = np.asarray(piano_idx, dtype=np.int64)

        g_counts = Counter(
            self.rows[i].get("genre", "unlabeled") for i in self.music_idx
        )
        weights = np.asarray(
            [
                max(float(self.rows[i].get("weight", 1.0)), 1e-6)
                / math.sqrt(max(1, g_counts[self.rows[i].get("genre", "unlabeled")]))
                for i in self.music_idx
            ],
            dtype=np.float64,
        )
        self.music_probs = weights / weights.sum()

    def __len__(self) -> int:
        return self.total_draws

    def __getitem__(self, draw_idx: int):
        rng = np.random.default_rng(self.seed * 1_000_003 + draw_idx)
        u_pool = rng.random()
        if len(self.speech_idx) > 0 and u_pool < 0.025:
            row_i = int(rng.choice(self.speech_idx))
        elif len(self.piano_idx) > 0 and u_pool < 0.070:
            row_i = int(rng.choice(self.piano_idx))
        else:
            row_i = int(rng.choice(self.music_idx, p=self.music_probs))

        row = self.rows[row_i]
        with np.load(row["pair_file"], allow_pickle=False) as data:
            clean_full = data["clean"]
            deg_full = data["degraded"]

        n_total = clean_full.shape[-1]
        if n_total <= self.crop_samples:
            pad = self.crop_samples - n_total
            clean = np.pad(clean_full, ((0, 0), (0, pad)))
            deg = np.pad(deg_full, ((0, 0), (0, pad)))
        else:
            s1 = int(rng.integers(0, n_total - self.crop_samples + 1))
            s2 = int(rng.integers(0, n_total - self.crop_samples + 1))
            c1 = clean_full[:, s1 : s1 + self.crop_samples]
            c2 = clean_full[:, s2 : s2 + self.crop_samples]
            if rng.random() < 0.75 and float(np.square(c2).mean()) > float(
                np.square(c1).mean()
            ):
                clean, deg = c2.copy(), deg_full[:, s2 : s2 + self.crop_samples].copy()
            else:
                clean, deg = c1.copy(), deg_full[:, s1 : s1 + self.crop_samples].copy()

        u = rng.random()
        silence = u < 0.03
        identity = (not silence) and (rng.random() < 0.18)
        swap = (not silence) and (rng.random() < 0.5)
        fold = (not silence) and (rng.random() < 0.07)
        gain_db = (
            0.0
            if silence
            else float(rng.uniform(-20.0, -6.0) if u < 0.16 else rng.uniform(-6.0, 3.0))
        )

        peak = max(float(np.abs(clean).max()), float(np.abs(deg).max()), 1e-6)
        gain = 0.0 if silence else min(10.0 ** (gain_db / 20.0), 0.96 / peak)

        def transform(arr: np.ndarray) -> np.ndarray:
            if silence:
                return np.zeros((2, self.crop_samples), dtype=np.float32)
            out = (arr * gain).astype(np.float32)
            if swap:
                out = out[::-1].copy()
            if fold:
                out[:] = out.mean(axis=0, keepdims=True)
            return out

        ref_t = transform(clean)
        dry_t = transform(clean if identity else deg)
        is_clean_or_dark = bool(
            silence or identity or row.get("band_limited_master", False)
        )
        sr = int(row.get("sample_rate", 44100))
        return (
            torch.from_numpy(dry_t),
            torch.from_numpy(ref_t),
            torch.tensor(sr, dtype=torch.long),
            torch.tensor(is_clean_or_dark, dtype=torch.bool),
        )


def cosine_lr(
    step: int,
    total_steps: int,
    warmup: int = 512,
    peak_lr: float = 2.0e-4,
    min_lr: float = 2.0e-5,
) -> float:
    if step <= warmup:
        return min_lr + (peak_lr - min_lr) * (step / max(1, warmup))
    prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def atomic_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def save_spectrogram_diagnostic(
    out_html: Path,
    dry_wave: torch.Tensor,
    pred_wave: torch.Tensor,
    ref_wave: torch.Tensor,
    sr: int,
    step: int,
) -> None:
    """Write a self-contained HTML band-energy and TF-cell power IoU diagnostic."""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    n_fft, hop = 1024, 256
    win = torch.hann_window(n_fft, device=dry_wave.device)
    hz = np.fft.rfftfreq(n_fft, 1.0 / sr)

    bands = [
        (4000, 8000),
        (8000, 12000),
        (12000, 16000),
        (16000, min(22000, int(sr * 0.48))),
    ]
    rows_html = []
    for name, wave in (
        ("Untreated Compressed", dry_wave),
        ("Model Restored", pred_wave),
        ("Original Lossless", ref_wave),
    ):
        mono = wave.mean(dim=0).float()
        spec = torch.fft.rfft(mono.unfold(0, n_fft, hop) * win, dim=-1)
        p_np = (spec.real.square() + spec.imag.square()).cpu().numpy()
        vals = []
        for f0, f1 in bands:
            mask = (hz >= f0) & (hz < f1)
            mean_db = 10.0 * math.log10(max(float(p_np[:, mask].mean()), 1e-18))
            p95_db = 10.0 * math.log10(
                max(float(np.quantile(p_np[:, mask].mean(axis=1), 0.95)), 1e-18)
            )
            vals.append(f"<td>{mean_db:.2f} dB (p95: {p95_db:.2f} dB)</td>")
        rows_html.append(f"<tr><td><b>{name}</b></td>{''.join(vals)}</tr>")

    def spec_pow(wave: torch.Tensor) -> np.ndarray:
        spec = torch.fft.rfft(wave.float().unfold(-1, n_fft, hop) * win, dim=-1)
        return (spec.real.square() + spec.imag.square()).cpu().numpy()

    pd, pp, pr = spec_pow(dry_wave), spec_pow(pred_wave), spec_pow(ref_wave)
    m12_16 = (hz >= 12000) & (hz < 16000)
    dry_iou = (
        100.0
        * np.minimum(pd[..., m12_16], pr[..., m12_16]).sum()
        / max(np.maximum(pd[..., m12_16], pr[..., m12_16]).sum(), 1e-18)
    )
    out_iou = (
        100.0
        * np.minimum(pp[..., m12_16], pr[..., m12_16]).sum()
        / max(np.maximum(pp[..., m12_16], pr[..., m12_16]).sum(), 1e-18)
    )

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>SoundEx Step {step} Diagnostic</title>
<style>body{{font-family:system-ui,sans-serif;padding:24px;max-width:960px;margin:auto}}
table{{border-collapse:collapse;width:100%;margin-top:16px}}
th,td{{border:1px solid #ccc;padding:8px 12px;text-align:right}}th:first-child,td:first-child{{text-align:left}}</style>
</head><body>
<h2>SoundEx High-Energy Spectral Diagnostic — Step {step} ({sr} Hz)</h2>
<p><b>12–16 kHz Time-Frequency Cell Power Overlap (IoU):</b>
Untreated = <code>{dry_iou:.2f}%</code> &rarr; Restored = <code><b>{out_iou:.2f}%</b></code></p>
<table><thead><tr><th>Signal</th><th>4–8 kHz</th><th>8–12 kHz</th><th>12–16 kHz</th><th>16k–Nyquist</th></tr></thead>
<tbody>{"".join(rows_html)}</tbody></table>
</body></html>"""
    out_html.write_text(html)


def forward_student_waveform(
    student,
    dry_wave: torch.Tensor,
    rates: torch.Tensor,
    warmup_hops: int = 88,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run causal `CausalBandSplitGenerator` on `[B, 2, L]` PCM with detached warmup."""
    bsz, _, length = dry_wave.shape
    flat = dry_wave.reshape(bsz * 2, length)
    feats, _ = causal_stft_256(flat)
    rate_in = rates.float().repeat_interleave(2)[:, None]
    state0 = student.initial_state(bsz * 2, device=dry_wave.device)
    w = min(warmup_hops, feats.shape[2] // 3)
    with torch.no_grad():
        c_pre, state1, g_pre = student.forward_cartesian(
            feats[:, :, :w], state0, rate_in
        )
    c_main, _, g_main = student.forward_cartesian(feats[:, :, w:], state1, rate_in)
    cart = torch.cat((c_pre.detach(), c_main), dim=2)
    gate = torch.cat((g_pre.detach(), g_main), dim=1).reshape(bsz, 2, -1, 129)
    wave = causal_wola_256(cart, length).reshape(bsz, 2, length)
    return wave, gate


def train_teacher(
    pairs_manifest: Path,
    output_dir: Path,
    *,
    teacher_size: str = "large",
    total_steps: int = 16384,
    batch_size: int = 4,
    grad_accum: int = 2,
    disc_start_step: int = 1536,
    save_every: int = 512,
    crop_hops: int = DEFAULT_CROP_HOPS,
    num_workers: int = 2,
    seed: int = 1721,
    device: str = "auto",
    license_id: str = "SoundEx-NC-Research-1.0",
) -> Path:
    """Train or resume `BSRoFormerTeacher` with paired spectral + adversarial objectives."""
    torch.manual_seed(seed)
    canonical_size = resolve_teacher_size(teacher_size)
    dev, is_xla, xm = resolve_accelerator(device)
    use_amp, amp_dtype, use_scaler, amp_dev_type = _resolve_amp(dev, is_xla)
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_scaler)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_scaler)

    teacher = BSRoFormerTeacher(canonical_size, use_checkpoint=not is_xla).to(dev)
    disc = MultiScaleHighBandDiscriminator().to(dev)
    criterion = HighEnergyRestorationLoss(warmup_samples=88 * 128).to(dev)

    opt_g = torch.optim.AdamW(
        teacher.parameters(), lr=2e-5, betas=(0.85, 0.99), weight_decay=1e-4
    )
    opt_d = torch.optim.AdamW(
        disc.parameters(), lr=1.5e-4, betas=(0.80, 0.99), weight_decay=1e-4
    )

    ckpt_dir = output_dir / f"teacher_{canonical_size}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = ckpt_dir / "latest.pt"

    start_step = 0
    if latest_ckpt.is_file():
        pkt = torch.load(latest_ckpt, map_location="cpu", weights_only=True)
        teacher.load_state_dict(pkt["teacher"])
        disc.load_state_dict(pkt["disc"])
        opt_g.load_state_dict(pkt["opt_g"])
        opt_d.load_state_dict(pkt["opt_d"])
        start_step = int(pkt["step"])
        print(
            f"[Resume Teacher] Resumed {canonical_size} "
            f"({teacher.count_parameters() / 1e6:.2f}M params) at step {start_step}",
            flush=True,
        )
    else:
        print(
            f"[Init Teacher] {canonical_size}: {teacher.count_parameters() / 1e6:.2f}M params | "
            f"Disc: {disc.count_parameters() / 1e6:.2f}M params | device={dev} | amp={amp_dtype if use_amp else 'fp32'}",
            flush=True,
        )

    needed_draws = (total_steps - start_step) * batch_size * grad_accum
    if needed_draws <= 0:
        return ckpt_dir / "teacher_final.pt"

    ds = AlignedPairDataset(
        pairs_manifest,
        total_draws=total_steps * batch_size * grad_accum,
        crop_hops=crop_hops,
        seed=seed,
    )
    start_draw = start_step * batch_size * grad_accum
    subset = torch.utils.data.Subset(ds, range(start_draw, len(ds)))
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(dev.type == "cuda"),
        drop_last=True,
    )
    it = iter(loader)
    log_path = ckpt_dir / "train_log.jsonl"
    t0 = time.monotonic()

    for step in range(start_step + 1, total_steps + 1):
        lr_g = cosine_lr(step, total_steps, warmup=512, peak_lr=2.0e-4, min_lr=2.0e-5)
        for pg in opt_g.param_groups:
            pg["lr"] = lr_g

        batches = [next(it) for _ in range(grad_accum)]
        use_disc = step > disc_start_step

        d_loss_val = 0.0
        if use_disc:
            opt_d.zero_grad(set_to_none=True)
            for dry, ref, sr, _is_clean in batches:
                dry, ref = dry.to(dev), ref.to(dev)
                sr = sr.to(dev)
                with (
                    torch.no_grad(),
                    torch.autocast(
                        device_type=amp_dev_type, dtype=amp_dtype, enabled=use_amp
                    ),
                ):
                    _, fused_w, _, _ = teacher(dry, sr)
                trim = min(fused_w.shape[-1] // 3, criterion.warmup_samples)
                real_logits, _ = disc(ref[:, :, trim:].float())
                fake_logits, _ = disc(fused_w[:, :, trim:].detach().float())
                loss_d = discriminator_hinge_loss(real_logits, fake_logits) / grad_accum
                scaler_d.scale(loss_d).backward()
                d_loss_val += float(loss_d.detach().cpu())
            scaler_d.unscale_(opt_d)
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 3.0)
            if is_xla:
                xm.optimizer_step(opt_d)
            else:
                scaler_d.step(opt_d)
                scaler_d.update()

        opt_g.zero_grad(set_to_none=True)
        agg_metrics: dict[str, float] = {}
        last_sample = None

        for dry, ref, sr, is_clean in batches:
            dry, ref = dry.to(dev), ref.to(dev)
            sr, is_clean = sr.to(dev), is_clean.to(dev)
            with torch.autocast(
                device_type=amp_dev_type, dtype=amp_dtype, enabled=use_amp
            ):
                raw_w, fused_w, gate, _ = teacher(dry, sr)
            rec_loss, metrics = criterion(
                raw_w.float(),
                fused_w.float(),
                ref.float(),
                dry.float(),
                gate.float(),
                is_clean,
            )
            g_total = rec_loss

            if use_disc:
                trim = min(fused_w.shape[-1] // 3, criterion.warmup_samples)
                with torch.no_grad():
                    _, real_fmaps = disc(ref[:, :, trim:].float())
                fake_logits, fake_fmaps = disc(fused_w[:, :, trim:].float())
                adv_l, fm_l = generator_adv_and_fm_loss(
                    real_fmaps, fake_logits, fake_fmaps
                )
                g_total = g_total + 0.12 * adv_l + 0.65 * fm_l
                metrics["adv"] = float(adv_l.detach().cpu())
                metrics["fm"] = float(fm_l.detach().cpu())

            scaler_g.scale(g_total / grad_accum).backward()
            for k, v in metrics.items():
                agg_metrics[k] = agg_metrics.get(k, 0.0) + v / grad_accum
            if (step % save_every == 0 or step == total_steps) and not bool(
                is_clean[0].cpu()
            ):
                last_sample = (
                    dry[0].detach().cpu(),
                    fused_w[0].detach().cpu(),
                    ref[0].detach().cpu(),
                    int(sr[0].cpu()),
                )

        scaler_g.unscale_(opt_g)
        gnorm = float(torch.nn.utils.clip_grad_norm_(teacher.parameters(), 3.0).cpu())
        if is_xla:
            xm.optimizer_step(opt_g)
        else:
            scaler_g.step(opt_g)
            scaler_g.update()

        rec_entry = {
            "step": step,
            "lr": round(lr_g, 7),
            "gnorm": round(gnorm, 4),
            "d_loss": round(d_loss_val, 4),
            **{k: round(v, 5) for k, v in agg_metrics.items()},
        }
        with log_path.open("a") as lf:
            lf.write(json.dumps(rec_entry) + "\n")

        if step == start_step + 1 or step % 32 == 0 or step == total_steps:
            sec_per_step = (time.monotonic() - t0) / (step - start_step)
            vram_gb = (
                (torch.cuda.max_memory_allocated() / 1e9) if dev.type == "cuda" else 0.0
            )
            print(
                f"[Teacher {step}/{total_steps}] rec={agg_metrics.get('total_rec', 0):.4f} "
                f"he={agg_metrics.get('he_focus', 0):.4f} peak={agg_metrics.get('peak_env', 0):.4f} "
                f"fm={agg_metrics.get('fm', 0):.4f} d={d_loss_val:.3f} "
                f"({sec_per_step:.2f}s/step, {vram_gb:.2f}GB)",
                flush=True,
            )

        if step % save_every == 0 or step == total_steps:
            payload = {
                "format": "soundex-bs-roformer-teacher-v1",
                "license": license_id,
                "teacher_size": canonical_size,
                "parameters": teacher.count_parameters(),
                "step": step,
                "teacher": {k: v.cpu() for k, v in teacher.state_dict().items()},
                "disc": {k: v.cpu() for k, v in disc.state_dict().items()},
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
            }
            atomic_save(latest_ckpt, payload)
            atomic_save(
                ckpt_dir / f"block_{step:05d}.pt",
                {"step": step, "teacher": payload["teacher"]},
            )
            if last_sample is not None:
                save_spectrogram_diagnostic(
                    ckpt_dir / f"diag_step_{step:05d}.html", *last_sample, step=step
                )
            print(f"[Saved Checkpoint] step={step} -> {latest_ckpt}", flush=True)

    final_path = ckpt_dir / "teacher_final.pt"
    atomic_save(
        final_path,
        {
            "format": "soundex-bs-roformer-teacher-v1",
            "license": license_id,
            "teacher_size": canonical_size,
            "parameters": teacher.count_parameters(),
            "step": total_steps,
            "teacher": {k: v.cpu() for k, v in teacher.state_dict().items()},
        },
    )
    return final_path


def distill_student(
    pairs_manifest: Path,
    teacher_ckpt: Path,
    output_dir: Path,
    *,
    student_size: str = "live",
    teacher_weight: float = 0.45,
    total_steps: int = 16384,
    batch_size: int = 8,
    save_every: int = 1024,
    crop_hops: int = DEFAULT_CROP_HOPS,
    num_workers: int = 2,
    seed: int = 1722,
    device: str = "auto",
    license_id: str = "SoundEx-NC-Research-1.0",
) -> Path:
    """Distill a frozen teacher (or larger streaming model) into a causal student."""
    torch.manual_seed(seed)
    canonical_student = resolve_streaming_size(student_size)
    dev, is_xla, xm = resolve_accelerator(device)
    use_amp, amp_dtype, use_scaler, amp_dev_type = _resolve_amp(dev, is_xla)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    t_pkt = torch.load(teacher_ckpt, map_location="cpu", weights_only=True)
    if "teacher_size" in t_pkt:
        teacher = BSRoFormerTeacher(t_pkt["teacher_size"], use_checkpoint=False).to(dev)
        teacher.load_state_dict(t_pkt["teacher"], strict=True)
        teacher_is_offline = True
    else:
        t_size = t_pkt.get("student_size") or t_pkt["student_tier"]
        teacher = build_streaming_model(t_size).to(dev)
        teacher.load_state_dict(t_pkt["student"], strict=True)
        teacher_is_offline = False
    teacher.eval()
    for p_t in teacher.parameters():
        p_t.requires_grad_(False)

    student = build_streaming_model(canonical_student).to(dev)
    criterion = HighEnergyRestorationLoss(warmup_samples=88 * 128).to(dev)
    opt = torch.optim.AdamW(
        student.parameters(), lr=2e-5, betas=(0.85, 0.99), weight_decay=1e-4
    )

    tag = f"distill_{canonical_student}_tw{teacher_weight:.2f}"
    ckpt_dir = output_dir / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = ckpt_dir / "latest.pt"

    start_step = 0
    if latest_ckpt.is_file():
        pkt = torch.load(latest_ckpt, map_location="cpu", weights_only=True)
        student.load_state_dict(pkt["student"])
        opt.load_state_dict(pkt["opt"])
        start_step = int(pkt["step"])
        print(
            f"[Resume Student] {tag} ({student.count_parameters() / 1e6:.2f}M params) at step {start_step}",
            flush=True,
        )
    else:
        print(
            f"[Init Student] {tag}: {student.count_parameters() / 1e6:.2f}M params "
            f"(state={student.state_size}) <- Teacher ({teacher.count_parameters() / 1e6:.2f}M params)",
            flush=True,
        )

    if start_step >= total_steps:
        return ckpt_dir / f"{canonical_student}_final.pt"

    ds = AlignedPairDataset(
        pairs_manifest,
        total_draws=total_steps * batch_size,
        crop_hops=crop_hops,
        seed=seed,
    )
    subset = torch.utils.data.Subset(ds, range(start_step * batch_size, len(ds)))
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(dev.type == "cuda"),
        drop_last=True,
    )
    log_path = ckpt_dir / "distill_log.jsonl"
    t0 = time.monotonic()

    for step, (dry, ref, sr, is_clean) in enumerate(loader, start=start_step + 1):
        lr_s = cosine_lr(step, total_steps, warmup=512, peak_lr=2.5e-4, min_lr=2.0e-5)
        for pg in opt.param_groups:
            pg["lr"] = lr_s

        dry, ref = dry.to(dev), ref.to(dev)
        sr, is_clean = sr.to(dev), is_clean.to(dev)

        with (
            torch.no_grad(),
            torch.autocast(device_type=amp_dev_type, dtype=amp_dtype, enabled=use_amp),
        ):
            if teacher_is_offline:
                _, t_wave, _, _ = teacher(dry, sr)
            else:
                t_wave, _ = forward_student_waveform(teacher, dry, sr)

        opt.zero_grad(set_to_none=True)
        s_wave, s_gate = forward_student_waveform(student, dry, sr)
        loss, metrics = distillation_loss(
            s_wave.float(),
            t_wave.float(),
            ref.float(),
            dry.float(),
            s_gate.float(),
            is_clean,
            criterion,
            teacher_weight=teacher_weight,
        )
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 3.0).cpu())
        if is_xla:
            xm.optimizer_step(opt)
        else:
            scaler.step(opt)
            scaler.update()

        with log_path.open("a") as lf:
            lf.write(
                json.dumps(
                    {
                        "step": step,
                        "lr": round(lr_s, 7),
                        "gnorm": round(gnorm, 4),
                        **{k: round(v, 5) for k, v in metrics.items()},
                    }
                )
                + "\n"
            )

        if step == start_step + 1 or step % 64 == 0 or step == total_steps:
            sec = (time.monotonic() - t0) / (step - start_step)
            print(
                f"[Student {canonical_student} {step}/{total_steps}] "
                f"gt={metrics['total_rec']:.4f} kd={metrics['distill_kd']:.4f} "
                f"he={metrics['he_focus']:.4f} ({sec:.2f}s/step)",
                flush=True,
            )

        if step % save_every == 0 or step == total_steps:
            payload = {
                "format": "soundex-causal-band-split-v1",
                "license": license_id,
                "student_size": canonical_student,
                "width": student.width,
                "model_config": {
                    "token_width": student.width,
                    "unit_circle_phase": True,
                    "deadzone_gate": False,
                    "history_window": student.context.window
                    if student.context
                    else None,
                    "dilations": student.dilations,
                    "gru_layers": student.gru_layers,
                },
                "step": step,
                "student": {k: v.cpu() for k, v in student.state_dict().items()},
                "model": {k: v.cpu() for k, v in student.state_dict().items()},
                "opt": opt.state_dict(),
            }
            atomic_save(latest_ckpt, payload)
            if step == total_steps:
                atomic_save(ckpt_dir / f"{canonical_student}_final.pt", payload)

    return ckpt_dir / f"{canonical_student}_final.pt"


def main(argv: list[str] | None = None) -> None:
    teacher_choices = tuple(TEACHER_CONFIGS) + tuple(TEACHER_ALIASES)
    student_choices = tuple(STREAMING_CONFIGS) + tuple(STREAMING_ALIASES)

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_t = sub.add_parser("teacher", help="Train or resume BSRoFormerTeacher")
    p_t.add_argument("--pairs", type=Path, required=True)
    p_t.add_argument("--output-dir", type=Path, required=True)
    p_t.add_argument("--size", default="large", choices=teacher_choices)
    p_t.add_argument("--steps", type=int, default=16384)
    p_t.add_argument("--batch-size", type=int, default=4)
    p_t.add_argument("--grad-accum", type=int, default=2)
    p_t.add_argument("--disc-start", type=int, default=1536)
    p_t.add_argument("--save-every", type=int, default=512)
    p_t.add_argument("--crop-hops", type=int, default=DEFAULT_CROP_HOPS)
    p_t.add_argument("--num-workers", type=int, default=2)
    p_t.add_argument("--seed", type=int, default=1721)
    p_t.add_argument("--device", default="auto")
    p_t.add_argument("--license-id", default="SoundEx-NC-Research-1.0")

    p_d = sub.add_parser(
        "distill", help="Distill frozen teacher into a streaming student"
    )
    p_d.add_argument("--pairs", type=Path, required=True)
    p_d.add_argument("--teacher-ckpt", type=Path, required=True)
    p_d.add_argument("--output-dir", type=Path, required=True)
    p_d.add_argument("--size", default="live", choices=student_choices)
    p_d.add_argument("--teacher-weight", type=float, default=0.45)
    p_d.add_argument("--steps", type=int, default=16384)
    p_d.add_argument("--batch-size", type=int, default=8)
    p_d.add_argument("--save-every", type=int, default=1024)
    p_d.add_argument("--crop-hops", type=int, default=DEFAULT_CROP_HOPS)
    p_d.add_argument("--num-workers", type=int, default=2)
    p_d.add_argument("--seed", type=int, default=1722)
    p_d.add_argument("--device", default="auto")
    p_d.add_argument("--license-id", default="SoundEx-NC-Research-1.0")

    args = parser.parse_args(argv)
    if args.cmd == "teacher":
        train_teacher(
            args.pairs.resolve(),
            args.output_dir.resolve(),
            teacher_size=args.size,
            total_steps=args.steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            disc_start_step=args.disc_start,
            save_every=args.save_every,
            crop_hops=args.crop_hops,
            num_workers=args.num_workers,
            seed=args.seed,
            device=args.device,
            license_id=args.license_id,
        )
    else:
        distill_student(
            args.pairs.resolve(),
            args.teacher_ckpt.resolve(),
            args.output_dir.resolve(),
            student_size=args.size,
            teacher_weight=args.teacher_weight,
            total_steps=args.steps,
            batch_size=args.batch_size,
            save_every=args.save_every,
            crop_hops=args.crop_hops,
            num_workers=args.num_workers,
            seed=args.seed,
            device=args.device,
            license_id=args.license_id,
        )


if __name__ == "__main__":
    main()
