"""P86 conditional one-step attribution under the frozen canonical optimizer."""

import numpy as np
import torch

from evaluation.restoration_evidence import spectral_dynamics
from evaluation.restoration_panel import _band
from evaluation.spectral_training import adam_update
from models.complex_synthesis import complex_features
from models.direct_spectrum_objective import direct_spectrum_loss
from models.fused_spectrum import BURN, fused_spectrum_loss
from models.multires_spectrum import multires_spectrum_loss
from models.restoration_head import predict_budget

LOSSES = {
    "direct": direct_spectrum_loss,
    "raw": multires_spectrum_loss,
    "fused": fused_spectrum_loss,
}
TERMS = tuple(f"{stage}_{role}" for stage in LOSSES for role in ("paired", "identity"))


def weighted_terms(prediction, batch):
    identity = batch["identity"].bool()
    values = {}
    for stage, loss in LOSSES.items():
        per_case = loss(prediction, batch)["per_example"].log1p()
        for role, mask in (("paired", ~identity), ("identity", identity)):
            values[f"{stage}_{role}"] = 0.5 * per_case[mask].mean()
    return values


def gradients(model, items):
    """Four-draw, pre-clip gradients in the same parameter coordinates as P85."""
    parameters = list(model.parameters())
    pooled = {}
    risks = dict.fromkeys(TERMS, 0.0)
    for objective, context in items:
        prediction, _ = predict_budget(model, objective.batch, context)
        terms = weighted_terms(prediction, objective.batch)
        for index, (key, term) in enumerate(terms.items()):
            grad = torch.autograd.grad(
                term / len(items),
                parameters,
                retain_graph=index < len(terms) - 1,
                allow_unused=True,
            )
            vector = torch.cat(
                [
                    (g if g is not None else torch.zeros_like(p)).flatten()
                    for g, p in zip(grad, parameters, strict=True)
                ]
            )
            pooled[key] = pooled.get(key, 0) + vector
            risks[key] += float(term.detach()) / len(items)
    return pooled, risks


def finite_step(model, optimizer, vector, risk):
    pieces = vector.split([p.numel() for p in model.parameters()])

    def closure():
        for p, part in zip(model.parameters(), pieces, strict=True):
            p.grad = part.reshape_as(p).clone()
        return risk

    return adam_update(model.parameters(), optimizer, closure)


def gradient_geometry(parts, full):
    flat = {k: v.double() for k, v in {**parts, "canonical": full}.items()}

    def cosine(a, b):
        scale = float(a.norm() * b.norm())
        return float(a.dot(b)) / scale if scale else None

    return {
        "norms": {k: float(v.norm()) for k, v in flat.items()},
        "cosines": {a: {b: cosine(x, y) for b, y in flat.items()} for a, x in flat.items()},
        "sum_residual_relative_l2": float(
            (sum(flat[k] for k in TERMS) - flat["canonical"]).norm() / flat["canonical"].norm()
        ),
    }


@torch.no_grad()
def direct_scores(prediction, batch):
    """Independent spectral rulers on the actual unmasked FFT256 frame outputs."""
    target = torch.where(batch["identity"].bool()[:, None, None, None], batch["x"], batch["y"])
    p, t = [complex_features(x.double())[:, BURN:].numpy() for x in (prediction, target)]
    n = 256
    sides = np.full(n // 2 + 1, 2.0)
    sides[[0, -1]] = 1
    window = np.hanning(n + 1)[:-1]
    scale = np.sqrt(sides / (n * (window @ window)))
    result = []
    for a, b, rate in zip(p * scale, t * scale, batch["rate"].flatten(), strict=True):
        hz = np.fft.rfftfreq(n, 1 / int(rate))
        values = {}
        for key, lo, hi in (
            ("hf", 8000, np.inf),
            ("8k", 8000, 12000),
            ("12k", 12000, 16000),
            ("16k", 16000, np.inf),
        ):
            mask = (hz >= lo) & (hz < hi)
            aa, bb = a[:, mask], b[:, mask]
            data = {**_band(aa, bb), **spectral_dynamics(aa, bb)}
            for label, x in (("prediction", aa), ("reference", bb)):
                data[label + "_power"] = float(np.square(np.abs(x)).sum(-1).mean())
            data["signed_power_error"] = data["prediction_power"] - data["reference_power"]
            data["absolute_power_error"] = abs(data["signed_power_error"])
            values.update({key + "_" + k: v for k, v in data.items()})
        result.append(values)
    return result
