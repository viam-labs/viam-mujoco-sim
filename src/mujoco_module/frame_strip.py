"""A black-and-white sequence number drawn into rendered frames.

The browser viewer reads it back to measure the delay from a mouse move to the frame that shows it.
Big black-or-white cells are used because the frame goes through JPEG and then H.264 on the way.
The viewer decodes the same layout, so a change here has to be made there too.
"""

import numpy as np

STRIP_PX = 16  # cell size and strip height
STRIP_CELLS = 36  # 576 px wide

# Cells: a fixed marker, 24 bits of sequence number (most significant first), then a check byte.
# The marker and check byte keep an ordinary picture from being read as a number.
_MARKER = (1, 0, 1, 0)
_SEQ_BITS = 24
_CHECK_BITS = 8


def _check_byte(seq: int) -> int:
    return (seq >> 16) ^ ((seq >> 8) & 0xFF) ^ (seq & 0xFF) ^ 0xA5


def _bits(value: int, width: int) -> list[int]:
    return [(value >> shift) & 1 for shift in range(width - 1, -1, -1)]


def _value(bits: list[int]) -> int:
    value = 0
    for bit in bits:
        value = (value << 1) | bit
    return value


def draw_strip(rgb: np.ndarray, seq: int) -> None:
    """Overwrite the bottom STRIP_PX rows of an HxWx3 frame with `seq mod 2^24`, in place."""
    seq %= 1 << _SEQ_BITS
    strip = rgb[-STRIP_PX:]
    strip[:] = 0
    cells = [*_MARKER, *_bits(seq, _SEQ_BITS), *_bits(_check_byte(seq), _CHECK_BITS)]
    for i, bit in enumerate(cells):
        if bit:
            strip[:, i * STRIP_PX : (i + 1) * STRIP_PX] = 255


def read_strip(rgb: np.ndarray) -> int | None:
    """The sequence number in a frame's strip, or None if the frame carries no valid strip."""
    strip = rgb[-STRIP_PX:]
    # Only the middle half of each cell: compression smears the edges into the neighbours.
    lo, hi = STRIP_PX // 4, STRIP_PX * 3 // 4
    cells = [
        int(strip[lo:hi, i * STRIP_PX + lo : i * STRIP_PX + hi].mean() > 127)
        for i in range(STRIP_CELLS)
    ]
    if tuple(cells[: len(_MARKER)]) != _MARKER:
        return None
    seq = _value(cells[len(_MARKER) : -_CHECK_BITS])
    if _value(cells[-_CHECK_BITS:]) != _check_byte(seq):
        return None
    return seq
