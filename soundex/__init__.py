"""SoundEx spectral restoration models and training objectives.

SPDX-License-Identifier: Apache-2.0
"""

from .causal import (
    STREAMING_ALIASES,
    STREAMING_CONFIGS,
    CausalBandSplitGenerator,
    build_streaming_model,
)
from .losses import (
    HighEnergyRestorationLoss,
    MultiScaleHighBandDiscriminator,
    discriminator_hinge_loss,
    distillation_loss,
    generator_adv_and_fm_loss,
)
from .offline import FileTeacher, predict
from .stft import build_dft_kernels, causal_stft_256, causal_wola_256
from .teacher import TEACHER_ALIASES, TEACHER_CONFIGS, BSRoFormerTeacher

__all__ = [
    "STREAMING_ALIASES",
    "STREAMING_CONFIGS",
    "TEACHER_ALIASES",
    "TEACHER_CONFIGS",
    "BSRoFormerTeacher",
    "CausalBandSplitGenerator",
    "FileTeacher",
    "HighEnergyRestorationLoss",
    "MultiScaleHighBandDiscriminator",
    "build_dft_kernels",
    "causal_stft_256",
    "causal_wola_256",
    "discriminator_hinge_loss",
    "distillation_loss",
    "generator_adv_and_fm_loss",
    "predict",
    "streaming",
]


def streaming(size: str = "live") -> CausalBandSplitGenerator:
    """Build a randomly initialized streaming model with explicit per-channel state.

    Supported sizes: ``'live'`` (1.95M), ``'wide'`` (7.35M), ``'pro'`` (11.0M),
    and ``'ultra'`` (39.7M), plus tier aliases (``'tier3_lite_cpu'``,
    ``'tier2_pro_cpu'``, ``'tier1_ultra_gpu'``).
    """
    return build_streaming_model(size)
