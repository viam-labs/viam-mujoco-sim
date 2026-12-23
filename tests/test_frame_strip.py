from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from mujoco_module.frame_strip import draw_strip, read_strip


@pytest.mark.parametrize("seq", [0, 1, 500, 2**24 - 1])
def test_strip_survives_jpeg(seq):
    rgb = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    draw_strip(rgb, seq)
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=30)
    assert read_strip(np.asarray(Image.open(buf))) == seq


@pytest.mark.parametrize("fill", [0, 127, 255])
def test_no_strip_reads_as_none(fill):
    assert read_strip(np.full((720, 1280, 3), fill, np.uint8)) is None


def test_strip_leaves_the_picture_alone():
    rgb = np.full((720, 1280, 3), 90, np.uint8)
    draw_strip(rgb, 7)
    assert (rgb[:-16] == 90).all() and (rgb[-16:, 576:] == 0).all()
