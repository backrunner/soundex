"""Offline temporal context with a full-rate complex residual path.

All tokens are made from the impaired input alone. The patch clock is an
internal feature rate. The output stays on SoundEx's 256/128 spectral grid.
No live-state metadata or streaming capability is advertised.
SPDX-License-Identifier: Apache-2.0
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

BINS = 129
PATCH = 8
LEFT = 88
CORE = 169
RIGHT = 87
STEPS = LEFT + CORE + RIGHT
STRIDE = 160
FRONT = 128
CONFIGS = {
    "compact": (256, 8),
    "medium": (1024, 8),
    "large": (1728, 8),
    "xl": (3072, 9),
    "xxl": (5120, 9),
}


class TemporalBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.heads = width // 64
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .view(b, t, 3, self.heads, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        h = F.scaled_dot_product_attention(q, k, v)
        x = x + self.project(h.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)


def stop_context(x):
    """Context affects the prediction but gets no separate supervision."""
    first = LEFT // PATCH
    last = (LEFT + CORE + PATCH - 1) // PATCH
    return torch.cat((x[:, :first].detach(), x[:, first:last], x[:, last:].detach()), 1)


class FileTeacher(nn.Module):
    """Independent physical channels, local skip and bidirectional compressed context."""

    def __init__(self, size):
        super().__init__()
        width, depth = CONFIGS[size]
        self.size = size
        self.local = nn.Sequential(
            nn.Linear(6 * BINS + 2, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, FRONT),
        )
        self.encode = nn.Linear(PATCH * FRONT, width)
        self.position = nn.Parameter(torch.empty(1, STEPS // PATCH, width))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(TemporalBlock(width) for _ in range(depth))
        self.decode = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, PATCH * FRONT)
        )
        self.head = nn.Sequential(
            nn.LayerNorm(2 * FRONT),
            nn.Linear(2 * FRONT, 384),
            nn.GELU(),
            nn.Linear(384, 4 * BINS),
        )
        nn.init.normal_(self.head[-1].weight, std=0.001)
        nn.init.zeros_(self.head[-1].bias)
        bins = torch.arange(BINS)
        ramp = ((bins.float() - 16) / 7).clamp(0, 1)
        self.register_buffer("support", ramp.square() * (3 - 2 * ramp))
        self.register_buffer("inner", ((bins > 0) & (bins < BINS - 1)).float())
        self.register_buffer(
            "carrier", torch.where(bins < 18, bins, 12 + (bins - 18) % 24)
        )

    def count_parameters(self):
        return sum(x.numel() for x in self.parameters())

    def corrections(self, inputs):
        local = self.local(inputs)
        x = (
            self.encode(
                local.flatten(1).view(len(local), STEPS // PATCH, PATCH * FRONT)
            )
            + self.position
        )
        for block in self.blocks:
            x = block(stop_context(x))
        context = self.decode(x).reshape(len(x), STEPS, FRONT)
        return self.head(torch.cat((local, context), dim=-1))

    def forward(self, obs, rate):
        """Return cartesian spectra and gates. Input [channels, 2, 344, 129]."""
        if (
            obs.ndim != 4
            or obs.shape[1:] != (2, STEPS, BINS)
            or rate.shape != (len(obs), 1)
        ):
            raise ValueError(
                "expected one complete file tile and one rate per physical channel"
            )
        db = obs[:, 0].clamp(-200.0, 80.0)
        mag = 10 ** (db / 20.0)
        c, s = obs[:, 1].cos(), obs[:, 1].sin() * self.inner
        low = mag[..., 1:22].square().mean(-1, keepdim=True).clamp_min(1e-20).sqrt()
        norm = (mag / low).clamp(1e-10, 1e4).pow(0.3)
        re, im = norm * c, norm * s
        level = db.clamp(-120, 60) / 60

        def prev(t):
            return F.pad(t[:, :-1], (0, 0, 1, 0))

        den = 1 + re.square() + im.square()
        phase_dot = (re * prev(re) + im * prev(im)) / den
        phase_cross = (im * prev(re) - re * prev(im)) / den
        features = torch.cat(
            (
                level,
                F.relu(level - prev(level)) * 2,
                re,
                im,
                phase_dot,
                phase_cross,
                low.log10().clamp(-6, 3) / 3,
                ((rate - 44100) / 3900)[:, :, None].expand(-1, STEPS, -1),
            ),
            dim=-1,
        )
        amplitude, logit, real, imag = self.corrections(features).chunk(4, dim=-1)
        # The low-band carrier supplies a phase reference for the residual.
        gate = logit.sigmoid() * self.support
        amp = low * (10 ** ((-8 + 24 * torch.tanh(amplitude * 0.5)) / 20)) * gate
        ar = re.index_select(-1, self.carrier) + 0.01
        ai = im.index_select(-1, self.carrier) * self.inner
        anchor = (ar.square() + ai.square() + 1e-8).rsqrt()
        ar, ai = ar * anchor, ai * anchor
        dr, di = 1 + real, imag * self.inner
        inv = (dr.square() + di.square() + 1e-6).rsqrt()
        dr, di = dr * inv, di * inv
        x = mag * c + amp * (ar * dr - ai * di)
        y = (mag * s + amp * (ar * di + ai * dr)) * self.inner
        return torch.stack((x, y), dim=1), gate


@torch.no_grad()
def predict(net, obs, sample_rate, *, batch_tiles=4):
    """Overlap nine complex predictions at each join. Positions depend only on source time."""
    if (
        sample_rate not in (44100, 48000)
        or obs.ndim != 4
        or obs.shape[1] < 2
        or obs.shape[-1] != BINS
        or batch_tiles < 1
        or not obs.shape[2]
    ):
        raise ValueError("invalid file observation")
    dev = next(net.parameters()).device
    channels, _, n, bins = obs.shape
    count = 1 + math.ceil(max(0, n - CORE) / STRIDE)
    used = CORE + (count - 1) * STRIDE
    padded = F.pad(obs[:, :2], (0, 0, LEFT, used - n + RIGHT))
    padded[:, 0, :LEFT] = -200
    padded[:, 0, LEFT + n :] = -200
    tiles = padded.unfold(2, STEPS, STRIDE).permute(2, 0, 1, 4, 3)
    result = obs.new_zeros(channels, 2, used, bins)
    overlap = CORE - STRIDE
    fade = torch.arange(1, overlap + 1, device=obs.device, dtype=obs.dtype) / (
        overlap + 1
    )
    for a in range(0, count, batch_tiles):
        x = tiles[a : a + batch_tiles].flatten(0, 1).to(dev)
        rate = x.new_full((len(x), 1), float(sample_rate))
        pred, _ = net(x, rate)
        cores = (
            pred[:, :, LEFT : LEFT + CORE]
            .to(obs.device)
            .reshape(-1, channels, 2, CORE, bins)
        )
        for j, values in enumerate(cores, a):
            start = j * STRIDE
            dst = result[:, :, start : start + CORE]
            if j:
                dst[:, :, :overlap].lerp_(values[:, :, :overlap], fade[:, None])
                dst[:, :, overlap:] = values[:, :, overlap:]
            else:
                dst.copy_(values)
    return result[:, :, :n].contiguous()
