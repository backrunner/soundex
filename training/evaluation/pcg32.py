"""PCG32 (O'Neill, pcg32_random_r / pcg32_srandom_r): a portable generator shared
bit-for-bit with `soundex_dsp::envelope::Pcg32`, so native and proxy hole-filling
noise match exactly. SPDX-License-Identifier: Apache-2.0
"""

MASK64 = (1 << 64) - 1
MULT = 6364136223846793005


class Pcg32:
    def __init__(self, seed, stream):
        self.state, self.inc = 0, ((stream << 1) | 1) & MASK64
        self.next_u32()
        self.state = (self.state + seed) & MASK64
        self.next_u32()

    def next_u32(self):
        old = self.state
        self.state = (old * MULT + self.inc) & MASK64
        xorshifted = (((old >> 18) ^ old) >> 27) & 0xFFFFFFFF
        rot = old >> 59
        return ((xorshifted >> rot) | (xorshifted << ((-rot) & 31))) & 0xFFFFFFFF

    def uniform(self):
        """[0, 1) with 24-bit resolution (exact in f32 and f64)."""
        return (self.next_u32() >> 8) * (1.0 / 16777216.0)
