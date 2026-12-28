"""Fast checks on the CPU, without the checkpoint."""
import inspect
import json

import numpy as np
import pytest
import tifffile
import torch
import zarr

from reader_v5 import cli, infer
from reader_v5.infer import centre_layers, normalise
from reader_v5.network import LAYERS, AutoFocus, ReaderV5


def test_network_reads_a_patch():
    model = ReaderV5().eval()
    with torch.no_grad():
        ink, dz = model(torch.randn(2, 1, LAYERS, 64, 96))
    assert ink.shape == dz.shape == (2, 1, 64, 96)
    assert torch.isfinite(ink).all() and dz.abs().max() <= 5.5
    with pytest.raises(ValueError):
        model(torch.randn(1, 1, 17, 64, 64))


def test_autofocus_moves_layers_by_the_offset():
    af = AutoFocus(17)
    af.offset_and_side = lambda x: (torch.full((1, 1, 64, 64), 3.25), torch.zeros(1))
    x = torch.arange(LAYERS, dtype=torch.float32).view(1, 1, -1, 1, 1).expand(1, 1, LAYERS, 64, 64)
    assert af(x)[0][0, 0, 8, 32, 32].item() == pytest.approx(13.25, abs=1e-3)


@pytest.mark.parametrize("d", [15, 17, 21, 24, 28, 37])
def test_surface_layer_stays_in_the_middle(d):
    s = np.arange(d, dtype=np.uint8)[:, None, None] * np.ones((1, 4, 4), np.uint8)
    c = centre_layers(s)
    assert c.shape[0] == LAYERS and c[LAYERS // 2, 0, 0] == d // 2


def test_empty_voxels_do_not_count():
    p = np.random.default_rng(0).normal(120, 15, (LAYERS, 64, 64)).clip(1, 255)
    p[:, :16] = 0
    n = normalise(p)
    assert np.abs(n[:, :16]).max() == 0 and abs(np.median(n[:, 16:])) < 0.05


def test_uint16_volumes_keep_their_grey_values():
    a = np.array([0, 256, 65535], np.uint16)
    assert cli.to_u8(a).tolist() == [0, 1, 255]


def test_flat_mesh_gives_back_the_layers_of_the_scan(tmp_path):
    ct = np.random.default_rng(1).integers(1, 255, (60, 90, 100), np.uint8)
    zarr.save_array(str(tmp_path / "ct.zarr"), ct)
    y, x = np.mgrid[12:80:4, 10:90:4].astype(np.float32)
    mesh = tmp_path / "flat.tifxyz"
    mesh.mkdir()
    for k, a in {"x": x, "y": y, "z": np.full_like(x, 30)}.items():
        tifffile.imwrite(mesh / f"{k}.tif", a)
    (mesh / "meta.json").write_text(json.dumps({"scale": [0.25, 0.25]}))
    zyx, ok, _ = cli.load_mesh(mesh)
    nrm = cli.mesh_normals(zyx, ok)
    arr = cli.open_array(str(tmp_path / "ct.zarr"))
    whole = cli.sample_layers(arr, zyx, nrm, ok)[1.0]
    s = int(np.sign(nrm[5, 5, 0]))
    want = np.stack([ct[30 + s * (d - 10), 12:80:4, 10:90:4] for d in range(LAYERS)])
    assert np.array_equal(whole, want)
    assert np.array_equal(cli.sample_layers(arr, zyx, nrm, ok, block=7)[1.0], whole)


def test_empty_vertices_are_left_out(tmp_path):
    x = np.full((6, 6), 5, np.float32)
    x[0, 0], x[1, 1] = 0, -1
    for k in "xyz":
        tifffile.imwrite(tmp_path / f"{k}.tif", x)
    ok = cli.load_mesh(tmp_path)[1]
    assert not ok[0, 0] and not ok[1, 1] and ok.sum() == 34


def test_normals_next_to_a_hole():
    y, x = np.mgrid[:12, :12].astype(np.float32) * 20
    zyx = np.stack([np.full_like(x, 500), y + 100, x + 100], -1)
    ok = np.ones((12, 12), bool)
    ok[4:7, 5:8] = False
    zyx[~ok] = -1
    n = cli.mesh_normals(zyx, ok)
    assert np.allclose(np.abs(n[ok][:, 0]), 1, atol=1e-5)


def test_a_mesh_is_read_at_the_chosen_level(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    vol = rng.integers(0, 255, (40, 32, 32), np.uint8)
    root = zarr.open_group(tmp_path / "scan.zarr", mode="w")
    for k, a in (("0", np.zeros((160, 128, 128), np.uint8)), ("2", vol)):
        root.create_array(k, shape=a.shape, dtype=a.dtype, chunks=(16, 16, 16))[:] = a
    mesh = tmp_path / "mesh"
    mesh.mkdir()
    y, x = np.mgrid[4:28, 4:28].astype(np.float32)
    full = {"z": np.full_like(x, 20), "y": y, "x": x}
    for k in full:
        full[k] = (full[k] + 0.5) * 4 - 0.5
        tifffile.imwrite(mesh / f"{k}.tif", full[k])
    (mesh / "meta.json").write_text('{"scale": [0.25, 0.25]}')
    seen = {}

    def fake(args, stacks, ok, *_):
        seen["stack"] = stacks[1.0]
        return {False: np.ones(ok.shape, np.float32)}

    monkeypatch.setattr(cli, "read", fake)
    cli.main(["read-tifxyz", "--tifxyz", str(mesh), "--zarr", str(tmp_path / "scan.zarr"), "--level", "2",
              "--ckpt", "x", "--out", "x.png", "--refine-tifxyz", str(tmp_path / "moved")])
    s = seen["stack"][:, 1:-1, 1:-1]
    want = vol[10:31, 5:27, 5:27]
    assert np.array_equal(s, want) or np.array_equal(s, want[::-1])
    assert np.allclose(np.abs(tifffile.imread(tmp_path / "moved/z.tif") - full["z"]), 4)
    assert np.allclose(tifffile.imread(tmp_path / "moved/x.tif"), full["x"])


@pytest.mark.parametrize("scores, files", [((0.7, 0.3), ["ink.png"]), ((0.55, 0.52), ["ink_forward.png", "ink_reverse.png"])])
def test_an_unclear_layer_order_saves_both_readings(tmp_path, monkeypatch, scores, files):
    monkeypatch.setattr(cli, "load_reader", lambda *a: None)
    monkeypatch.setattr(cli, "find_direction", lambda *a, **k: (scores[1] > scores[0], *scores))
    monkeypatch.setattr(cli, "read_slab", lambda m, s, reverse, **k: (np.full(s.shape[1:], 0.9 if reverse else 0.1, np.float32),) * 2)
    zarr.save_array(str(tmp_path / "sv.zarr"), np.full((21, 40, 40), 9, np.uint8))
    cli.main(["read-sv", "--sv", str(tmp_path / "sv.zarr"), "--ckpt", "x", "--out", str(tmp_path / "ink.png"), "--device", "cpu"])
    assert sorted(p.name for p in tmp_path.glob("*.png")) == files


def test_a_narrower_view_samples_closer_layers():
    ramp = np.broadcast_to(np.arange(60, dtype=np.uint8)[:, None, None] * 4, (60, 24, 24)).copy()
    y, x = np.mgrid[4:20, 4:20].astype(np.float32)
    zyx = np.stack([np.full_like(x, 30), y, x], -1)
    nrm = np.zeros_like(zyx)
    nrm[..., 0] = 1
    ok = np.ones(x.shape, bool)
    both = cli.sample_layers(ramp, zyx, nrm, ok, views=(1.0, 0.5))
    for v in both:
        assert np.array_equal(both[v], cli.sample_layers(ramp, zyx, nrm, ok, views=(v,))[v])
    wide, narrow = (both[v][:, 5, 5].astype(int) for v in (1.0, 0.5))
    assert wide[LAYERS // 2] == narrow[LAYERS // 2] == 120
    assert (np.diff(wide) == 4).all() and (np.diff(narrow) == 2).all()


def test_several_views_give_one_map(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load_reader", lambda *a: None)
    monkeypatch.setattr(cli, "read_slab", lambda m, s, **k: (np.full(s.shape[1:], s[0, 0, 0] / 100, np.float32), np.full(s.shape[1:], 2, np.float32)))
    monkeypatch.setattr(cli, "read_sv", lambda args: seen.update(cli.read(args, {v: np.full((LAYERS, 40, 50), g, np.uint8) for v, g in ((0.5, 20), (1.0, 80))}, None)))
    seen = {}
    cli.main(["read-sv", "--sv", "x", "--ckpt", "x", "--out", str(tmp_path / "ink.tif"), "--direction", "forward"])
    assert np.all(tifffile.imread(tmp_path / "ink.tif") == 128)      # 20 % and 80 % meet in the middle
    assert np.allclose(seen[False], 1.5)                             # offsets in voxels, averaged


def small_mesh(z=30.0):
    y, x = np.mgrid[0:12, 0:12].astype(np.float32)
    return np.stack([np.full_like(x, z), y * 20 + 10, x * 20 + 10], -1), np.ones(x.shape, bool)


def layers_of(vol, zyx, ok):
    z, n, big = cli.upsample_mesh(zyx, cli.mesh_normals(zyx, ok), ok, 20)
    return cli.sample_layers(vol, z, n, big)[1.0].astype(int), big


@pytest.mark.parametrize("empty", [np.nan, -1.0, 0.0])
def test_a_hole_does_not_touch_its_surroundings(empty):
    vol = np.random.default_rng(3).integers(1, 255, (60, 260, 260), np.uint8)
    zyx, ok = small_mesh()
    whole, _ = layers_of(vol, zyx, ok)
    zyx[5, 5], ok[5, 5] = empty, False
    holed, big = layers_of(vol, zyx, ok)
    assert not big.all() and np.abs(holed - whole)[:, big].max() <= 5      # at most 0.02 voxel beside the hole


def test_a_mesh_outside_the_scan_is_refused():
    zyx, ok = small_mesh(500.0)
    with pytest.raises(SystemExit, match="outside this scan"):
        cli.sample_layers(np.ones((60, 260, 260), np.uint8), zyx, cli.mesh_normals(zyx, ok), ok)


@pytest.mark.parametrize("volume, message", [(np.ones((60, 50, 21), np.uint8), "layers, height, width"), (np.ones((21, 60, 50), np.float32), "uint8 or uint16")])
def test_volumes_it_cannot_read_are_refused(tmp_path, volume, message):
    zarr.save_array(str(tmp_path / "sv.zarr"), volume)
    with pytest.raises(SystemExit, match=message):
        cli.main(["read-sv", "--sv", str(tmp_path / "sv.zarr"), "--ckpt", "x", "--out", "x.png", "--device", "cpu"])


@pytest.mark.parametrize("option", [["--view", "0"], ["--view", "-1"], ["--scale", "0"], ["--level", "-1"]])
def test_impossible_settings_are_refused(option):
    with pytest.raises(SystemExit):
        cli.main(["read-tifxyz", "--tifxyz", "x", "--zarr", "x", "--ckpt", "x", "--out", "x.png", *option])


def test_a_wrong_mesh_scale_is_measured_instead(tmp_path, monkeypatch):
    zyx, _ = small_mesh()
    for k, name in enumerate("zyx"):
        tifffile.imwrite(tmp_path / f"{name}.tif", zyx[..., k])
    (tmp_path / "meta.json").write_text('{"scale": [20, 20]}')
    zarr.save_array(str(tmp_path / "scan.zarr"), np.ones((60, 260, 260), np.uint8))
    seen = {}
    monkeypatch.setattr(cli, "read", lambda args, stacks, ok, *_: seen.update(size=ok.shape, direction=args.direction) or {})
    cli.main(["read-tifxyz", "--tifxyz", str(tmp_path), "--zarr", str(tmp_path / "scan.zarr"), "--ckpt", "x", "--out", "x.png", "--direction", "both", "--device", "cpu"])
    assert seen == {"size": (240, 240), "direction": "both"}


def test_a_dropped_connection_is_tried_again(monkeypatch):
    class Shaky:
        shape, calls = (60, 260, 260), 0
        def __getitem__(self, at):
            self.calls += 1
            if self.calls <= 3:
                raise ConnectionError("server disconnected")
            return vol[at]

    vol = np.random.default_rng(4).integers(1, 255, Shaky.shape, np.uint8)
    waits = []
    monkeypatch.setattr(cli.time, "sleep", waits.append)
    assert np.array_equal(cli.load_box(Shaky(), (5, 6, 7), (15, 26, 37)), vol[5:15, 6:26, 7:37]) and waits == [1, 3, 10]

    class Dead(Shaky):
        def __getitem__(self, at):
            raise ConnectionError("server disconnected")

    with pytest.raises(ConnectionError):
        cli.load_box(Dead(), (0, 0, 0), (5, 5, 5))


@pytest.mark.parametrize("shape, up", [((13, 9), 20), ((40, 31), 3), ((2, 57), 7)])
def test_a_part_of_the_fine_mesh_is_the_same_as_the_whole(shape, up):
    from scipy.ndimage import zoom
    rng = np.random.default_rng(5)
    zyx, nrm = rng.uniform(0, 6000, (*shape, 3)).astype(np.float32), rng.normal(size=(*shape, 3)).astype(np.float32)
    whole = [np.stack([zoom(a[..., k], up, order=1) for k in range(3)], -1) for a in (zyx, nrm)]
    size = np.linalg.norm(whole[1], axis=-1, keepdims=True)
    whole[1] = np.where(size > 1e-6, whole[1] / np.maximum(size, 1e-6), 0)
    parts = cli.upsample_mesh(zyx, nrm, np.ones(shape, bool), up)
    h, w = whole[0].shape[:2]
    for a, b in zip(whole, parts):
        assert b.shape == a.shape and b[:h, :w].dtype == a.dtype
        for at in (np.s_[:h, :w], np.s_[3:h - 1, 5:12], np.s_[h - 9:h + 40, w - 4:w + 40]):          # a tile at the border runs past it
            assert np.array_equal(b[at], a[at])


def test_the_reverse_reading_takes_no_copy_of_the_page(monkeypatch):
    from reader_v5 import infer
    stack = np.random.default_rng(3).integers(0, 255, (LAYERS, 40, 50), np.uint8)
    seen = []
    monkeypatch.setattr(infer, "_read_once", lambda model, page, *a: seen.append(page) or (page[0].astype(np.float32),) * 2)
    for reverse in (False, True):
        infer.read_slab(None, stack, reverse=reverse)
        assert np.shares_memory(seen[-1], stack) and np.array_equal(seen[-1], stack[::-1] if reverse else stack)


def test_opening_a_scan_is_tried_again(monkeypatch):
    waits, calls, level = [], [], np.zeros((4, 4, 4), np.uint8)
    monkeypatch.setattr(cli.time, "sleep", waits.append)

    def answers(*given):
        waits.clear(), calls.clear()
        def fake(path, mode):
            calls.append(path)
            got = given[min(len(calls), len(given)) - 1]
            if isinstance(got, Exception):
                raise got
            return got
        monkeypatch.setattr(cli.zarr, "open", fake)

    class Dropped(dict):
        def __getitem__(self, name):
            raise ConnectionError("getaddrinfo failed")

    url, dead = "https://host/scan.zarr", ConnectionError("getaddrinfo failed")
    answers(dead, Dropped(), {"2": level})          # the folder or the level can be the one that drops
    assert cli.open_array(url, 2) is level and waits == [1, 3]
    answers(dead, level)
    assert cli.open_array(url) is level and waits == [1]
    answers(dead)
    with pytest.raises(ConnectionError):
        cli.open_array(url)
    assert waits == [1, 3, 10, 30] and len(calls) == 5
    for path, given, error in ((url, FileNotFoundError("no scan"), FileNotFoundError), (url, {"0": level}, KeyError), ("scan.zarr", dead, ConnectionError)):
        answers(given)          # nothing there, or a local folder: no waiting
        with pytest.raises(error):
            cli.open_array(path, 9)
        assert not waits and len(calls) == 1
    answers(level)
    with pytest.raises(SystemExit, match="all levels"):
        cli.open_array(url, 1)
    assert not waits


@pytest.mark.parametrize("error", [ValueError("cannot decode"), KeyError("codec"), MemoryError(), FileNotFoundError("gone"), PermissionError("no")])
def test_errors_that_stay_are_not_tried_again(monkeypatch, error):
    class Broken:
        def __getitem__(self, at):
            raise error

    def broken(path, mode):
        raise error

    waits = []
    monkeypatch.setattr(cli.time, "sleep", waits.append)
    monkeypatch.setattr(cli.zarr, "open", broken)
    for work in (lambda: cli.load_box(Broken(), (0, 0, 0), (5, 5, 5)), lambda: cli.open_array("https://host/scan.zarr")):
        with pytest.raises(type(error)):
            work()
    assert not waits


@pytest.mark.parametrize("status, again", [(429, True), (503, True), (403, False), (401, False)])
def test_an_overloaded_server_is_asked_again(monkeypatch, status, again):
    aiohttp = pytest.importorskip("aiohttp")

    class Answer:
        def __getitem__(self, at):
            raise aiohttp.ClientResponseError(None, (), status=status)

    waits = []
    monkeypatch.setattr(cli.time, "sleep", waits.append)
    with pytest.raises(aiohttp.ClientResponseError):
        cli.load_box(Answer(), (0, 0, 0), (5, 5, 5))
    assert waits == ([1, 3, 10, 30] if again else [])


def test_errors_that_come_in_a_group_are_judged_one_by_one(monkeypatch):
    class Group(Exception):         # zarr reads the pieces of a shard together and raises an ExceptionGroup, which Python 3.10 has not
        def __init__(self, *errors):
            self.exceptions = errors

    class Broken:
        def __init__(self, error):
            self.error = error
        def __getitem__(self, at):
            raise self.error

    drop, waits = ConnectionError("server disconnected"), []
    monkeypatch.setattr(cli.time, "sleep", waits.append)
    for error, again in ((Group(drop), True), (Group(Group(drop), TimeoutError()), True), (Group(drop, ValueError("cannot decode")), False), (Group(), False)):
        waits.clear()
        with pytest.raises(Group):
            cli.load_box(Broken(error), (0, 0, 0), (5, 5, 5))
        assert waits == ([1, 3, 10, 30] if again else [])


def test_the_table_of_a_sharded_scan_is_fetched_once():
    from zarr.abc.store import SuffixByteRequest
    from zarr.storage import MemoryStore, WrapperStore
    asked = []

    class Counting(WrapperStore):
        async def get(self, key, prototype, byte_range=None):
            if isinstance(byte_range, SuffixByteRequest):
                asked.append(key)
                if len(asked) == 1:
                    raise ConnectionError("dropped")
            return await super().get(key, prototype, byte_range)

    level, store = np.random.default_rng(0).integers(0, 255, (32, 32, 32), np.uint8), MemoryStore()
    zarr.create_array(store, data=level, chunks=(8, 8, 8), shards=(16, 16, 32))
    scan = zarr.open(cli.Tables(Counting(store)), mode="r")
    with pytest.raises(ConnectionError):
        scan[:8, :8, :8]        # a dropped table is not kept
    pieces = [scan[z:z + 8, y:y + 8, x:x + 8] for z in range(0, 32, 8) for y in range(0, 32, 8) for x in range(0, 32, 8)]
    assert np.array_equal(np.stack(pieces).reshape(4, 4, 4, 8, 8, 8).transpose(0, 3, 1, 4, 2, 5).reshape(level.shape), level)
    assert np.array_equal(scan[:], level) and len(asked) == 5 and len(set(asked)) == 4


def test_a_surface_volume_is_opened_once(tmp_path, monkeypatch):
    zarr.save_array(str(tmp_path / "sv.zarr"), np.full((21, 40, 40), 9, np.uint8))
    opened, real = [], cli.open_array
    monkeypatch.setattr(cli, "open_array", lambda *a: opened.append(a) or real(*a))
    monkeypatch.setattr(cli, "load_reader", lambda *a, **k: None)
    monkeypatch.setattr(cli, "read_slab", lambda m, s, **k: (np.zeros(s.shape[1:], np.float32),) * 2)
    cli.main(["read-sv", "--sv", str(tmp_path / "sv.zarr"), "--ckpt", "x", "--out", str(tmp_path / "ink.png"), "--device", "cpu", "--direction", "forward"])
    assert len(opened) == 1


@pytest.mark.parametrize("chunks", [(4, 8, 8), (1, 1, 1), (3, 5, 64), (128, 128, 128)])
@pytest.mark.parametrize("views", [(1.0,), (1.5,), (1.0, 1.5), (4.0,)])
def test_small_chunks_leave_no_gap_between_the_layers(chunks, views):
    vol = np.random.default_rng(6).integers(1, 255, (100, 40, 40), np.uint8)

    class Scan:
        shape = vol.shape
        __getitem__ = lambda self, box: vol[box]

    arr = Scan()
    arr.chunks = chunks
    y, x = np.mgrid[12:20, 12:20].astype(np.float32)
    zyx, ok = np.stack([np.full_like(x, 50.3), y, x], -1), np.ones(x.shape, bool)
    nrm = np.broadcast_to(np.float32([0.8, 0.6, 0]), zyx.shape)
    got = cli.sample_layers(arr, zyx, nrm, ok, views=views)
    for v in views:
        at = [zyx + (d - LAYERS // 2) * v * nrm for d in range(LAYERS)]
        want = cli.scipy.ndimage.map_coordinates(vol.astype(np.float32), np.clip(np.stack(at), 0, np.array(vol.shape) - 1).transpose(3, 0, 1, 2), order=1)
        assert np.abs(got[v] - want).max() <= 0.51


@pytest.mark.parametrize("size", [1, 2, 4, 9])
def test_the_layer_order_is_found_in_batches_of_the_chosen_size(monkeypatch, size):
    from reader_v5 import infer
    monkeypatch.setattr(infer, "TILE", 32)
    seen = []

    class Model:
        def side(self, x):
            seen.append(len(x))
            return x[:, 0, 0].mean((1, 2))

    stack = np.random.default_rng(8).integers(1, 255, (LAYERS, 96, 96), np.uint8)
    got = infer.find_direction(Model(), stack, batch_size=size, device="cpu")
    assert max(seen) <= size and sum(seen) == 18
    assert got == pytest.approx(infer.find_direction(Model(), stack, batch_size=100, device="cpu"))


def test_every_way_in_reads_the_same_number_of_tiles_at_once():
    """The command line and the Python functions share one default; batch takes its lines through the same parser."""
    for cmd in (["read-sv", "--sv", "s"], ["read-tifxyz", "--tifxyz", "t", "--zarr", "z"]):
        assert cli.parser().parse_args([*cmd, "--ckpt", "c", "--out", "o"]).batch_size == infer.BATCH == 3
    for f in (infer.read_slab, infer.find_direction):
        assert inspect.signature(f).parameters["batch_size"].default == infer.BATCH
