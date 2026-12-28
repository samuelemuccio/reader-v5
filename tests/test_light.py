"""Light reading: three readings on shifted grids, mixed as in the full network."""
import numpy as np
import pytest
import torch

from reader_v5 import infer
from reader_v5.network import LAYERS, ReaderV5


@pytest.mark.parametrize("size", [384, 385, 600, 1000, 4512])
def test_a_shifted_grid_covers_the_page(size):
    tile = infer.TILE
    for _, common, first in infer.LIGHT:
        s = infer._starts(size, tile - common, first)
        assert s[0] == 0 and s[-1] + tile == size and s == sorted(set(s)) and max(np.diff(s), default=0) <= tile - common


def test_every_filled_pixel_is_read():
    """Tiles with papyrus only in their rim are dropped, and their papyrus lies inside a neighbour."""

    class One:
        def part(self, names, x):
            return torch.ones_like(x[:, :, 10]), None

    rng = np.random.default_rng(0)
    for _ in range(3):
        stack = np.zeros((LAYERS, 900, 1100), np.uint8)
        stack[:, rng.integers(0, 900, 40), rng.integers(0, 1100, 40)] = 9
        ink, _ = infer.read_slab(One(), stack, device="cpu", light=True)
        assert (ink[stack[10] > 0] > 0).all()


def test_light_mixes_the_three_readings():
    """With constant readings the light map is their mix, and 0 where no tile was read."""

    class Fake:
        def part(self, names, x):
            one = torch.ones_like(x[:, :, 10])
            return (0.5 * one, None) if names == ("plain",) else (-0.2 * one, one)

    stack = np.zeros((LAYERS, 1500, 900), np.uint8)
    stack[:, 600:] = 9
    ink, dz = infer.read_slab(Fake(), stack, device="cpu", light=True)
    assert (ink[:200] == 0).all() and (dz[:200] == 0).all()
    inside = stack[10] > 0
    assert np.allclose(ink[inside], 1 / (1 + np.exp(-(0.5 - 0.2))), atol=1e-5) and np.allclose(dz[inside], 1, atol=1e-5)


def test_the_parts_make_the_whole():
    torch.manual_seed(0)
    model, x = ReaderV5().eval(), torch.randn(1, 1, LAYERS, 64, 64)
    with torch.inference_mode():
        ink, dz = model(x)
        parts = [model.part(names, x) for names, _, _ in infer.LIGHT]
    assert sorted(n for names, _, _ in infer.LIGHT for n in names) == ["focused", "plain", "planar"]
    assert torch.allclose(ink, sum(p for p, _ in parts), atol=1e-5)
    assert torch.allclose(dz, sum(o for _, o in parts if o is not None), atol=1e-6)
