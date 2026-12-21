"""SoundEx spectral restoration models.

SPDX-License-Identifier: Apache-2.0
"""

from .causal import CausalBandSplitGenerator
from .offline import FileTeacher, predict

__all__ = ["CausalBandSplitGenerator", "FileTeacher", "predict", "streaming"]


def streaming(size: str = "live") -> CausalBandSplitGenerator:
    """Build a randomly initialized streaming model with explicit per-channel state."""
    widths = {"live": 96, "wide": 192}
    if size not in widths:
        raise ValueError("expected 'live' or 'wide'")
    return CausalBandSplitGenerator(
        token_width=widths[size],
        unit_circle_phase=True,
        deadzone_gate=False,
        history_window=256,
    )
