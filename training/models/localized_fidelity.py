"""P96 reference fidelity under the frozen P95 high-frequency fusion policy."""

import math

import torch

from models.complex_synthesis import complex_features, synthesize
from models.fused_spectrum import BURN, WARMUP, fused_stages, prepare_fusion
from models.hf_output_objective import hf_output_risks
from models.restoration_head import predict_budget


def localized_bins(weights, active, rates):
    """Native magnitude override, including active HF bins with zero model weight."""
    n = weights.shape[-1]
    bins = torch.arange(n, device=weights.device)
    high = bins * rates.reshape(-1, 1) >= 8000 * (2 * (n - 1))
    ready = torch.arange(active.shape[1], device=active.device) >= WARMUP
    return active.bool()[:, :, None] & ready[None, :, None] & high[:, None] & (weights[:, 0] < 1)


def role_waves(model, batch, context, features, *, clean, both=False):
    role = batch["identity"].bool()
    role = role if clean else ~role
    view = {k: batch[k][role] for k in ("rate", "active", "cutoff", "mask", "dry")}
    view["x"] = features
    prediction, _ = predict_budget(model, view, context[role])
    plan = prepare_fusion(view)
    bins = localized_bins(plan["weights"], view["active"], view["rate"])
    final = fused_stages(prediction, features, plan, model_magnitude_bins=bins)["final"]
    raw = synthesize(complex_features(prediction))
    waves = {"raw": raw, "phase-only-hf": final}
    if both:
        waves["current"] = fused_stages(prediction, features, plan)["final"]
    ref = batch["clean_wave"][role].detach()
    if any(v.shape != ref.shape for v in waves.values()):
        raise ValueError("native and original timelines differ")
    region = slice(BURN * 128, -128)
    return {k: v[:, region] for k, v in waves.items()}, ref[:, region], view["rate"]


def clean_errors(wave, reference, rates):
    magnitude, _ = hf_output_risks(wave, reference, rates)
    pcm = wave.double() - reference.detach().double()
    return magnitude, torch.linalg.vector_norm(pcm, dim=1) / math.sqrt(pcm.shape[1])
