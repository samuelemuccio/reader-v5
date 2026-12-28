"""CPU tests for reader-v5 batch mode, using a fake model and local zarr scans."""
from __future__ import annotations

import gc
import json
import os
import threading
import weakref
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile
import zarr

from reader_v5 import batch as batch_mod
from reader_v5 import cli, infer
from test_files import make_mesh, read_png, scene  # noqa: F401


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(batch_mod, "ask", lambda url: {"ETag": "one"})


def write_job(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def fake_reader(monkeypatch, *, fail_at: int | None = None, on_call=None):
    state = {"loads": 0, "calls": 0, "failed": False}

    def load_reader(ckpt, device, fast=False):
        state["loads"] += 1
        return object()

    def read_once(model, stack, overlap, batch_size, device, light):
        state["calls"] += 1
        if fail_at is not None and not state["failed"] and state["calls"] == fail_at:
            state["failed"] = True
            raise KeyboardInterrupt("simulated interrupt")
        if on_call is not None:
            on_call()
        ink = stack.astype(np.float32).mean(0) / 255
        dz = stack[0].astype(np.float32) / 255
        return ink, dz

    monkeypatch.setattr(batch_mod, "load_reader", load_reader)
    monkeypatch.setattr(cli, "load_reader", load_reader)
    monkeypatch.setattr(infer, "_read_once", read_once)
    return state


class CountingArray:
    def __init__(self, arr, requested: list, lock: threading.Lock):
        self.arr = arr
        self.shape = arr.shape
        self.dtype = arr.dtype
        self.chunks = getattr(arr, "chunks", None)
        self._requested = requested
        self._lock = lock

    def __getitem__(self, box):
        key = tuple((int(s.start), int(s.stop)) for s in box)
        with self._lock:
            self._requested.append(key)
        return self.arr[box]


def run_batch(job: Path, folder: Path, scan: str | Path, mesh: Path, ckpt: Path, extra: list[str] = ()):
    cli.main([
        "batch", str(job), "--folder", str(folder), *extra,
        "--tifxyz", str(mesh), "--zarr", str(scan), "--ckpt", str(ckpt), "--device", "cpu",
    ])


def test_batch_matches_individual_cli_runs(tmp_path, scene, monkeypatch):
    scan, mesh, ckpt, _, _ = scene
    fake_reader(monkeypatch)
    specs = [
        "--direction both",
        "--direction forward --scale 1.2",
        "--direction forward --view 0.5 1",
        "--direction forward --move 2",
        "--direction forward --level 1 --view 1.5",
        "--direction forward --passes 4",
    ]
    batch_dir = tmp_path / "batch"
    run_batch(write_job(tmp_path / "jobs.txt", specs), batch_dir, scan, mesh, ckpt)

    single_dir = tmp_path / "single"
    for i, spec in enumerate(specs, 1):
        out = single_dir / f"{i:02d}.png"
        cli.main([
            "read-tifxyz", "--tifxyz", str(mesh), "--zarr", str(scan),
            "--ckpt", str(ckpt), "--out", str(out), "--device", "cpu", *spec.split(),
        ])

    expected = [
        "01_forward.png", "01_reverse.png",
        "02.png", "03.png", "04.png", "05.png", "06.png",
    ]
    for name in expected:
        assert np.array_equal(read_png(batch_dir / name), read_png(single_dir / name)), name


def test_model_loads_once_and_readings_are_shared(tmp_path, scene, monkeypatch):
    scan, mesh, ckpt, _, _ = scene
    state = fake_reader(monkeypatch)
    specs = [
        "--direction forward",
        "--direction forward --passes 4",
        "--direction forward --view 1 1.5",
    ]
    run_batch(write_job(tmp_path / "jobs.txt", specs), tmp_path / "out", scan, mesh, ckpt)
    assert state["loads"] == 1
    assert state["calls"] == 5  # 1 + 3 new turns + 1 new view


def test_online_scan_requests_each_box_once(tmp_path, scene, monkeypatch):
    scan, mesh, ckpt, _, _ = scene
    fake_reader(monkeypatch)
    specs = [
        "--direction forward",
        "--direction forward --move 2",
        "--direction forward --move -2",
    ]
    job = write_job(tmp_path / "jobs.txt", specs)
    local_dir = tmp_path / "local"
    run_batch(job, local_dir, scan, mesh, ckpt)

    root = zarr.open_group(scan, mode="r")
    requested, lock = [], threading.Lock()
    monkeypatch.setattr(cli, "open_array", lambda path, level=0: CountingArray(root[str(level)], requested, lock))
    online_dir = tmp_path / "online"
    run_batch(job, online_dir, "https://example.invalid/scan.zarr", mesh, ckpt)

    assert requested
    assert len(requested) == len(set(requested))
    for name in ("01.png", "02.png", "03.png"):
        assert np.array_equal(read_png(online_dir / name), read_png(local_dir / name))


def test_resume_after_keyboard_interrupt_skips_completed_work(tmp_path, scene, monkeypatch):
    scan, mesh, ckpt, _, _ = scene
    specs = [
        "--direction forward",
        "--direction forward --move 2",
        "--direction forward --move -2",
        "--direction reverse",
    ]
    job = write_job(tmp_path / "jobs.txt", specs)
    root = zarr.open_group(scan, mode="r")
    url = "https://example.invalid/scan.zarr"

    # Uninterrupted reference run.
    fake_reader(monkeypatch)
    ref_dir = tmp_path / "ref"
    run_batch(job, ref_dir, scan, mesh, ckpt)

    # Interrupted online run: fail on the 3rd _read_once call.
    requested, lock = [], threading.Lock()
    monkeypatch.setattr(cli, "open_array", lambda path, level=0: CountingArray(root[str(level)], requested, lock))
    state = fake_reader(monkeypatch, fail_at=3)
    res_dir = tmp_path / "resume"
    with pytest.raises(KeyboardInterrupt):
        run_batch(job, res_dir, url, mesh, ckpt)
    calls_before = state["calls"]
    boxes_before = set(requested)
    assert calls_before == 3 and boxes_before

    # Resume with the same command and folder.
    state["calls"] = 0
    requested.clear()
    run_batch(job, res_dir, url, mesh, ckpt)

    assert state["calls"] == 2          # only the 2 readings that had not finished
    assert boxes_before.isdisjoint(requested)
    for name in ("01.png", "02.png", "03.png", "04.png"):
        assert np.array_equal(read_png(res_dir / name), read_png(ref_dir / name))


def test_rerun_reuses_done_and_rewrites_sheet(tmp_path, scene, monkeypatch):
    scan, mesh, ckpt, _, _ = scene
    state = fake_reader(monkeypatch)
    out = tmp_path / "out"
    job = write_job(tmp_path / "jobs.txt", ["--direction forward"])
    run_batch(job, out, scan, mesh, ckpt)
    sheet = out / "sheet.png"
    old_ns = sheet.stat().st_mtime_ns - 5_000_000_000
    os.utime(sheet, ns=(old_ns, old_ns))

    state["loads"] = state["calls"] = 0
    run_batch(job, out, scan, mesh, ckpt)
    assert state["loads"] == 0 and state["calls"] == 0
    assert sheet.stat().st_mtime_ns > old_ns

    write_job(job, ["--direction forward", "--direction reverse"])
    run_batch(job, out, scan, mesh, ckpt)
    assert state["loads"] == 1 and state["calls"] == 1


def test_changing_mesh_or_checkpoint_invalidates_cache(tmp_path, scene, monkeypatch):
    scan, mesh, ckpt, _, _ = scene
    state = fake_reader(monkeypatch)
    out = tmp_path / "out"
    job = write_job(tmp_path / "jobs.txt", ["--direction forward"])
    run_batch(job, out, scan, mesh, ckpt)

    z_path = mesh / "z.tif"
    old_mesh_ns = z_path.stat().st_mtime_ns
    tifffile.imwrite(z_path, np.full((24, 24), 45.0, np.float32))
    os.utime(z_path, ns=(old_mesh_ns + 2_000_000_000, old_mesh_ns + 2_000_000_000))
    state["calls"] = 0
    run_batch(job, out, scan, mesh, ckpt)
    assert state["calls"] == 1

    old_ckpt_ns = ckpt.stat().st_mtime_ns
    ckpt.write_bytes(b"v2")
    os.utime(ckpt, ns=(old_ckpt_ns + 2_000_000_000, old_ckpt_ns + 2_000_000_000))
    state["calls"] = 0
    run_batch(job, out, scan, mesh, ckpt)
    assert state["calls"] == 1


def test_one_failing_line_does_not_stop_others(tmp_path, scene, monkeypatch):
    scan, mesh, ckpt, _, _ = scene
    fake_reader(monkeypatch)
    outside = make_mesh(tmp_path / "outside", z=5000.0)
    out = tmp_path / "out"
    job = write_job(tmp_path / "jobs.txt", [
        f"--tifxyz {mesh} --direction forward",
        f"--tifxyz {outside} --direction forward",
        f"--tifxyz {mesh} --direction reverse",
    ])
    with pytest.raises(SystemExit):
        cli.main(["batch", str(job), "--folder", str(out), "--zarr", str(scan), "--ckpt", str(ckpt), "--device", "cpu"])
    assert (out / "01.png").exists()
    assert not (out / "02.png").exists()
    assert (out / "03.png").exists()


def test_keep_flag_and_foreign_file_survival(tmp_path, scene, monkeypatch):
    scan, mesh, ckpt, _, _ = scene
    fake_reader(monkeypatch)
    job, out = write_job(tmp_path / "jobs.txt", ["--direction forward"]), tmp_path / "out"
    run_batch(job, out, scan, mesh, ckpt, extra=["--keep"])
    kept = list((out / "work").glob("**/*.npy"))
    assert kept
    note = kept[0].with_name("note.txt")
    note.write_text("keep me", encoding="utf-8")
    run_batch(job, out, scan, mesh, ckpt)       # nothing left to read, but the space is given back
    assert not list((out / "work").glob("**/*.npy")) and note.exists()


def test_a_finished_surface_leaves_the_disk(tmp_path, scene, monkeypatch):
    scan, mesh, ckpt, _, _ = scene
    others = [make_mesh(tmp_path / f"m{i}", z=30.0 + i) for i in range(4)]
    seen = []
    state = fake_reader(monkeypatch, on_call=lambda: seen.append(len(list((tmp_path / "out" / "work").glob("**/*.npy")))))
    lines = [f"--direction forward --tifxyz {m} {move}" for move in ("", "--move 2") for m in others]
    run_batch(write_job(tmp_path / "jobs.txt", lines), tmp_path / "out", scan, mesh, ckpt)
    assert state["calls"] == 8 and max(seen) == 0


@pytest.mark.parametrize("ahead", [0, 1])
def test_neighbouring_surfaces_share_the_pieces_of_the_scan(tmp_path, scene, monkeypatch, ahead):
    scan, _, ckpt, _, _ = scene
    monkeypatch.setattr(batch_mod, "AHEAD", ahead)
    heights = [18.0, 18.5, 19.0, 34.0, 50.0, 66.0, 50.5]          # three neighbours, then others further away
    meshes = [make_mesh(tmp_path / f"m{i}", z=z) for i, z in enumerate(heights)]
    root, requested, lock = zarr.open_group(scan, mode="r"), [], threading.Lock()
    out = tmp_path / "out"
    on_disk = lambda: {f.name for f in (out / "work").glob("*/*.npy")}
    state, seen = fake_reader(monkeypatch), []
    monkeypatch.setattr(cli, "open_array", lambda path, level=0: CountingArray(root[str(level)], requested, lock))
    real_drop = batch_mod.Shelf.drop
    monkeypatch.setattr(batch_mod.Shelf, "drop", lambda self, names: (real_drop(self, names), seen.append(len(on_disk())))[0])
    job = write_job(tmp_path / "jobs.txt", [f"--direction forward --tifxyz {m}" for m in meshes])
    common = ["--folder", str(out), "--zarr", "https://example.invalid/scan.zarr", "--ckpt", str(ckpt), "--device", "cpu"]
    cli.main(["batch", str(job), *common])
    first = [b for b in requested if b[0][0] < 32]
    assert state["calls"] == 7 and first and len(set(first)) == len(first)          # the three neighbours asked for them once
    row = len(first) // 2
    assert seen[-1] == 2 * row < len(set(requested)) == 5 * row and not on_disk()       # only the last sheet's pieces were left, then none
    for i, m in enumerate(meshes, 1):
        cli.main(["read-tifxyz", "--tifxyz", str(m), "--zarr", "https://example.invalid/scan.zarr", "--ckpt", str(ckpt), "--out", str(tmp_path / f"{i:02d}.png"), "--direction", "forward", "--device", "cpu"])
        assert np.array_equal(read_png(out / f"{i:02d}.png"), read_png(tmp_path / f"{i:02d}.png"))


def test_a_failed_surface_keeps_its_pieces(tmp_path, scene, monkeypatch):
    scan, _, ckpt, _, _ = scene
    meshes = [make_mesh(tmp_path / f"m{i}", z=z) for i, z in enumerate((34.0, 50.0, 66.0))]
    root, requested, lock = zarr.open_group(scan, mode="r"), [], threading.Lock()
    monkeypatch.setattr(cli, "open_array", lambda path, level=0: CountingArray(root[str(level)], requested, lock))
    fake_reader(monkeypatch)
    real, done = infer._read_once, []

    def read_once(model, stack, *rest):
        if not done:
            done.append(1)
            raise RuntimeError("out of memory")
        return real(model, stack, *rest)

    monkeypatch.setattr(infer, "_read_once", read_once)
    job = write_job(tmp_path / "jobs.txt", [f"--direction forward --tifxyz {m}" for m in meshes])
    call = ["batch", str(job), "--folder", str(tmp_path / "out"), "--zarr", "https://example.invalid/scan.zarr", "--ckpt", str(ckpt), "--device", "cpu"]
    with pytest.raises(SystemExit, match="1 readings failed"):
        cli.main(call)
    requested.clear()
    cli.main(call)
    assert not requested and (tmp_path / "out" / "01.png").exists() and not list((tmp_path / "out" / "work").glob("**/*.npy"))


def test_shelf_rebuilds_truncated_npy(tmp_path):
    shelf = batch_mod.Shelf(tmp_path / "shelf")
    calls = 0

    def make():
        nonlocal calls
        calls += 1
        return np.full((3, 4), calls, np.uint8)

    first = shelf(["item", 1], make)
    assert calls == 1 and np.all(first == 1)

    saved = tmp_path / "shelf" / f"{batch_mod.digest(['item', 1])}.npy"
    saved.write_bytes(b"\x93NUMPY\x01\x00")      # truncated header

    rebuilt = shelf(["item", 1], make)
    assert calls == 2 and np.all(rebuilt == 2)


def test_at_most_three_surfaces_alive_at_once(tmp_path, scene, monkeypatch):
    scan, _, ckpt, _, _ = scene
    meshes = [make_mesh(tmp_path / f"mesh_{i}", z=36.0 + i * 1.5) for i in range(6)]
    refs: list[weakref.ref] = []
    lock = threading.Lock()
    peak = [0]

    class TrackedDict(dict):
        pass

    def check_alive():
        gc.collect()
        with lock:
            alive = sum(r() is not None for r in refs)
            peak[0] = max(peak[0], alive)

    real_parser = batch_mod.parser

    def wrapped_parser():
        ap = real_parser()
        sub = ap._subparsers._group_actions[0].choices["read-tifxyz"]
        real_load = sub.get_default("load")

        def tracked_load(args, views=None, wrap=lambda arr: arr):
            stacks, filled, mesh_data = real_load(args, views, wrap)
            tracked = TrackedDict(stacks)
            with lock:
                refs.append(weakref.ref(tracked))
            check_alive()
            return tracked, filled, mesh_data

        sub.set_defaults(load=tracked_load)
        return ap

    monkeypatch.setattr(batch_mod, "parser", wrapped_parser)
    fake_reader(monkeypatch, on_call=check_alive)

    job = write_job(tmp_path / "jobs.txt", [f"--tifxyz {m} --direction forward" for m in meshes])
    cli.main(["batch", str(job), "--folder", str(tmp_path / "out"), "--zarr", str(scan), "--ckpt", str(ckpt), "--device", "cpu"])

    assert len(refs) == 6
    assert peak[0] <= 2


def test_a_file_written_by_another_line_is_not_taken_for_done(tmp_path, scene, monkeypatch):
    scan, mesh, ckpt, _, _ = scene
    fake_reader(monkeypatch)
    monkeypatch.setattr(infer, "_read_once", lambda m, s, *a: (s[0].astype(np.float32) / 255,) * 2)
    job, out, seen = tmp_path / "jobs.txt", tmp_path / "out", []
    for side in ("forward", "reverse", "forward"):
        run_batch(write_job(job, [f"--direction {side}"]), out, scan, mesh, ckpt)
        seen.append(read_png(out / "01.png"))
    assert not np.array_equal(seen[0], seen[1]) and np.array_equal(seen[0], seen[2])


@pytest.mark.parametrize("lines", [
    ["--out a.png --direction both", "--out a_forward.png"],
    ["--out a.png --direction forward", "--out ./b/../a.png --direction reverse"],
    ["--refine-tifxyz moved", "--refine-tifxyz moved --scale 1.2"],
])
def test_two_lines_cannot_write_the_same_file(tmp_path, scene, monkeypatch, lines):
    scan, mesh, ckpt, _, _ = scene
    state = fake_reader(monkeypatch)
    with pytest.raises(SystemExit, match="same file"):
        run_batch(write_job(tmp_path / "jobs.txt", lines), tmp_path / "out", scan, mesh, ckpt)
    assert state["calls"] == 0


def test_a_folder_never_mixes_two_batch_sizes(tmp_path, scene, monkeypatch):
    """The batch size changes the last digits of a map, so a resume with another one reads every line again."""
    scan, mesh, ckpt, _, _ = scene
    fake_reader(monkeypatch)
    sizes, real = [], infer._read_once
    monkeypatch.setattr(infer, "_read_once", lambda model, stack, overlap, batch_size, *rest: sizes.append(batch_size) or real(model, stack, overlap, batch_size, *rest))
    job, out = write_job(tmp_path / "jobs.txt", ["--direction forward", "--direction forward --move 2"]), tmp_path / "out"
    for size, read in (("6", [6, 6]), ("6", []), ("3", [3, 3])):
        sizes.clear()
        run_batch(job, out, scan, mesh, ckpt, ["--batch-size", size])
        assert sizes == read


def test_a_missing_offset_is_made_again(tmp_path, scene, monkeypatch):
    scan, mesh, ckpt, _, _ = scene
    fake_reader(monkeypatch)
    job, out = write_job(tmp_path / "jobs.txt", ["--direction forward --save-offset"]), tmp_path / "out"
    run_batch(job, out, scan, mesh, ckpt)
    (out / "01_offset.tif").unlink()
    run_batch(job, out, scan, mesh, ckpt)
    assert (out / "01_offset.tif").exists()


def rewrite(f: Path, data: bytes) -> None:
    """New content of the same size, with a later time."""
    ns = f.stat().st_mtime_ns + 2_000_000_000
    f.write_bytes(data)
    os.utime(f, ns=(ns, ns))


@pytest.mark.parametrize("keep", [[], ["--keep"]])
@pytest.mark.parametrize("version, shards", [(2, None), (3, None), (3, (32, 32, 32))])
def test_a_changed_chunk_of_a_local_scan_is_read_again(tmp_path, scene, monkeypatch, keep, version, shards):
    _, mesh, ckpt, vol, _ = scene
    state, scan = fake_reader(monkeypatch), tmp_path / f"v{version}.zarr"
    arr = zarr.open_group(scan, mode="w", zarr_format=version).create_array("0", shape=vol.shape, dtype=vol.dtype, chunks=(16, 16, 16), shards=shards, compressors=None)
    arr[:] = vol
    job, out = write_job(tmp_path / "jobs.txt", ["--direction forward"]), tmp_path / "out"
    run_batch(job, out, scan, mesh, ckpt, keep)
    old = read_png(out / "01.png")
    chunks = {f: f.read_bytes() for f in (scan / "0").rglob("*") if f.is_file() and f.name != "zarr.json" and not f.name.startswith(".")}

    vol[-8:] = 9                                # a chunk the sheet does not touch
    arr[-16:] = vol[-16:]
    if not shards:
        state["calls"] = 0
        run_batch(job, out, scan, mesh, ckpt, keep)
        assert state["calls"] == 0

    arr[32:48, 16:32, 16:32] = 255 - vol[32:48, 16:32, 16:32]
    for f, data in chunks.items():
        if f.read_bytes() != data:
            rewrite(f, f.read_bytes())
    state["calls"] = 0
    run_batch(job, out, scan, mesh, ckpt, keep)
    assert state["calls"] == 1 and not np.array_equal(read_png(out / "01.png"), old)


def test_a_line_left_out_for_a_while_is_not_taken_for_fresh(tmp_path, scene, monkeypatch):
    scan, mesh, ckpt, _, _ = scene
    state, out = fake_reader(monkeypatch), tmp_path / "out"
    both, one = (write_job(tmp_path / f"{len(n)}.txt", n) for n in (["--direction forward --out OUT/a.png".replace("OUT", str(out)), "--direction reverse --out OUT/b.png".replace("OUT", str(out))], ["--direction forward --out OUT/a.png".replace("OUT", str(out))]))
    run_batch(both, out, scan, mesh, ckpt)
    zarr.open_group(scan, mode="r+")["0"][30:50] = 7
    run_batch(one, out, scan, mesh, ckpt)
    state["calls"] = 0
    run_batch(both, out, scan, mesh, ckpt)
    assert state["calls"] == 1


@pytest.mark.parametrize("keep", [[], ["--keep"]])
def test_another_version_of_the_reader_reads_again(tmp_path, scene, monkeypatch, keep):
    scan, mesh, ckpt, _, _ = scene
    state, job, out = fake_reader(monkeypatch), write_job(tmp_path / "jobs.txt", ["--direction forward"]), tmp_path / "out"
    run_batch(job, out, scan, mesh, ckpt, keep)
    old = read_png(out / "01.png")
    real = cli.upsample_mesh
    monkeypatch.setattr(cli, "upsample_mesh", lambda zyx, *rest: real(zyx + 1.5, *rest))        # another sampling grid
    monkeypatch.setattr(batch_mod, "CODE", "another", raising=False)
    state["calls"] = 0
    run_batch(job, out, scan, mesh, ckpt, keep)
    assert state["calls"] == 1 and not np.array_equal(read_png(out / "01.png"), old)


@pytest.mark.parametrize("name", ["x.tif", "z.tif", "meta.json", "mask.tif"])
def test_a_missing_file_of_the_moved_mesh_is_made_again(tmp_path, scene, monkeypatch, name):
    scan, mesh, ckpt, _, _ = scene
    fake_reader(monkeypatch)
    tifffile.imwrite(mesh / "mask.tif", np.full((24, 24), 255, np.uint8))
    job, out = write_job(tmp_path / "jobs.txt", [f"--direction forward --refine-tifxyz {tmp_path / 'moved'}"]), tmp_path / "out"
    run_batch(job, out, scan, mesh, ckpt)
    (tmp_path / "moved" / name).unlink()
    run_batch(job, out, scan, mesh, ckpt)
    assert (tmp_path / "moved" / name).exists()


def test_a_replaced_online_scan_is_downloaded_again(tmp_path, scene, monkeypatch):
    scan, mesh, ckpt, _, _ = scene
    pytest.importorskip("aiohttp")
    monkeypatch.undo()          # the real question to a real server
    state, asked = fake_reader(monkeypatch), []

    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            asked.append(self.path)
            super().do_GET()

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(scan.parent)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    pieces = lambda: [p for p in asked if "/c/" in p]
    try:
        url, job, out = f"http://127.0.0.1:{server.server_port}/{scan.name}", write_job(tmp_path / "jobs.txt", ["--direction forward"]), tmp_path / "out"
        run_batch(job, out, url, mesh, ckpt, ["--keep"])
        first = len(pieces())
        write_job(job, ["--direction forward", "--direction reverse"])
        run_batch(job, out, url, mesh, ckpt, ["--keep"])
        assert first and len(pieces()) == first and state["calls"] == 2         # nothing new: no download
        meta = scan / "0" / "zarr.json"
        os.utime(meta, (2e9, 2e9))
        run_batch(job, out, url, mesh, ckpt, ["--keep"])
        assert len(pieces()) == 2 * first and state["calls"] == 4
    finally:
        server.shutdown()
        server.server_close()


def test_a_server_that_does_not_answer_leaves_nothing_to_reuse(tmp_path, scene, monkeypatch):
    scan, mesh, ckpt, _, _ = scene
    state, root = fake_reader(monkeypatch), zarr.open_group(scan, mode="r")
    monkeypatch.setattr(cli, "open_array", lambda path, level=0: root[str(level)])

    def ask(url):
        raise ConnectionError("getaddrinfo failed")

    monkeypatch.setattr(batch_mod, "ask", ask)
    job = write_job(tmp_path / "jobs.txt", ["--direction forward"])
    for _ in range(2):
        run_batch(job, tmp_path / "out", "https://example.invalid/scan.zarr", mesh, ckpt)
    assert state["calls"] == 2


@pytest.mark.parametrize("line", ["--out OUT/sheet.png", "--out OUT/x/../Sheet.png", "--out OUT/done.json.png --refine-tifxyz OUT/m"])
def test_names_the_batch_needs_are_refused(tmp_path, scene, monkeypatch, line):
    scan, mesh, ckpt, _, _ = scene
    state, out = fake_reader(monkeypatch), tmp_path / "out"
    job = write_job(tmp_path / "jobs.txt", ["--direction forward " + line.replace("OUT", str(out))])
    if "done.json" in line or "Sheet" in line and os.path.normcase("A") == "A":          # other names are fine
        return run_batch(job, out, scan, mesh, ckpt)
    with pytest.raises(SystemExit, match="--out"):
        run_batch(job, out, scan, mesh, ckpt)
    assert state["calls"] == 0


@pytest.mark.parametrize("line", ["--out moved/x.tif --refine-tifxyz moved", "--out moved/./Z.tif --refine-tifxyz MOVED/", "--refine-tifxyz MESH", "--out MESH/x.tif", "--out jobs.txt", "--out model.pt"])
def test_a_reading_never_writes_over_its_own_files(tmp_path, scene, monkeypatch, line):
    scan, mesh, ckpt, _, _ = scene
    if "Z.tif" in line and os.path.normcase("A") == "A":
        pytest.skip("two different files here")
    monkeypatch.chdir(tmp_path)
    state, words = fake_reader(monkeypatch), line.replace("MESH", "mesh")
    before = {f: f.read_bytes() for f in [*mesh.iterdir(), ckpt]}
    with pytest.raises(SystemExit, match="--out"):
        run_batch(write_job(tmp_path / "jobs.txt", [words]), tmp_path / "out", scan, mesh, ckpt)
    assert state["calls"] == 0 and before == {f: f.read_bytes() for f in before}


@pytest.mark.parametrize("name", ["out/01.png", "out/01_offset.tif", "moved/x.tif", "moved/meta.json"])
def test_a_changed_output_is_made_again(tmp_path, scene, monkeypatch, name):
    scan, mesh, ckpt, _, _ = scene
    fake_reader(monkeypatch)
    job, out = write_job(tmp_path / "jobs.txt", [f"--direction forward --save-offset --refine-tifxyz {tmp_path / 'moved'}"]), tmp_path / "out"
    run_batch(job, out, scan, mesh, ckpt)
    f = tmp_path / name
    good = f.read_bytes()
    rewrite(f, good[:-4] + b"oops")
    run_batch(job, out, scan, mesh, ckpt)
    assert f.read_bytes() == good


@pytest.mark.parametrize("line, words", [
    (r"--out C:\tries\a.png --scale 1.2", ["--out", r"C:\tries\a.png", "--scale", "1.2"]),
    (r'--out "C:\my tries\a.png"', ["--out", r"C:\my tries\a.png"]),
    (r'--out="C:\my tries\a.png" --light', [r"--out=C:\my tries\a.png", "--light"]),
    ("--out 'my tries/a#1.png'", ["--out", "my tries/a#1.png"]),
    ("--out \"Sam's/a.png\"", ["--out", "Sam's/a.png"]),
])
def test_quotes_and_backslashes_in_a_line(line, words):
    assert batch_mod.words_of(line) == words


def test_an_open_quote_is_explained():
    with pytest.raises(SystemExit, match="double quotes"):
        batch_mod.words_of("--out Sam's/a.png")


@pytest.mark.parametrize("suffix", ["png", "jpg", "tif"])
def test_names_with_accents_and_spaces(tmp_path, scene, monkeypatch, suffix):
    scan, mesh, ckpt, _, _ = scene
    fake_reader(monkeypatch)
    folder = tmp_path / "prove là"
    job = write_job(tmp_path / "jobs.txt", [f'--direction forward --save-offset --out="{folder}{os.sep}città αβγ.{suffix}"'])
    job.write_bytes(b"\xef\xbb\xbf" + job.read_bytes())        # as Notepad saves it
    run_batch(job, folder, scan, mesh, ckpt)
    assert {f"città αβγ.{suffix}", "città αβγ_offset.tif", "sheet.png"} <= {f.name for f in folder.iterdir()}


class Status(Exception):
    def __init__(self, status):
        self.status = status


@pytest.mark.parametrize("answers, reused", [
    ({"0/zarr.json": {"ETag": "a", "size": 5}}, True),
    ({"0/zarr.json": {"mtime": 5.0}}, True),
    ({"0/zarr.json": {"size": 5}}, False),                          # nothing that tells two versions apart
    ({}, False),                                                    # 404 for all
    ({"0/zarr.json": {"ETag": "a"}, "zarr.json": 403}, False),      # refused is not absent
])
def test_only_a_known_version_of_an_online_scan_is_reused(tmp_path, scene, monkeypatch, answers, reused):
    import fsspec
    scan, mesh, ckpt, _, _ = scene
    monkeypatch.undo()
    monkeypatch.setattr(cli, "transient", lambda e: False)
    state, root = fake_reader(monkeypatch), zarr.open_group(scan, mode="r")
    monkeypatch.setattr(cli, "open_array", lambda path, level=0: root[str(level)])

    class Server:
        def info(self, path):
            got = answers.get(path.split("scan.zarr/")[1], 404)
            if isinstance(got, int):
                raise FileNotFoundError(path) from Status(got)
            return got

    monkeypatch.setattr(fsspec.core, "url_to_fs", lambda url: (Server(), url))
    job = write_job(tmp_path / "jobs.txt", ["--direction forward"])
    for _ in range(2):
        run_batch(job, tmp_path / "out", "https://example.invalid/scan.zarr", mesh, ckpt, ["--keep"])
    assert state["calls"] == (1 if reused else 2)


def test_one_batch_at_a_time_works_in_a_folder(tmp_path, scene, monkeypatch):
    import subprocess
    import sys
    scan, mesh, ckpt, _, _ = scene
    state, job, out = fake_reader(monkeypatch), write_job(tmp_path / "jobs.txt", ["--direction forward"]), tmp_path / "out"
    code = "import os, sys; from reader_v5.batch import lock; f = open(sys.argv[1], 'a'); lock(f); print('held', flush=True); sys.stdin.read(); os._exit(1)"
    out.mkdir()
    other = subprocess.Popen([sys.executable, "-c", code, str(out / "batch.lock")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    try:
        assert other.stdout.readline().strip() == "held"
        with pytest.raises(SystemExit, match="another batch"):
            run_batch(job, out, scan, mesh, ckpt)
        assert state["calls"] == 0 and not (out / "done.json").exists()
    finally:
        other.communicate()         # it ends at once, without letting go of anything, as in a crash
    run_batch(job, out, scan, mesh, ckpt)
    assert state["calls"] == 1


@pytest.mark.parametrize("sv", [False, True])
def test_a_note_next_to_the_data_changes_nothing(tmp_path, scene, monkeypatch, sv):
    scan, mesh, ckpt, vol, _ = scene
    state, job, out = fake_reader(monkeypatch), write_job(tmp_path / "jobs.txt", ["--direction forward"]), tmp_path / "out"
    page = tmp_path / "sv.zarr"
    arr = zarr.create_array(str(page), shape=(21, 64, 64), dtype="u1", chunks=(21, 32, 32))
    arr[:] = vol[:21]
    data = ["--sv", str(page)] if sv else ["--tifxyz", str(mesh), "--zarr", str(scan)]
    call = ["batch", str(job), "--folder", str(out), *data, "--ckpt", str(ckpt), "--device", "cpu"]
    cli.main(call)
    ((page if sv else mesh) / "notes.txt").write_text("mine", encoding="utf-8")
    cli.main(call)
    assert state["calls"] == 1
    if sv:
        rewrite(page / "c" / "0" / "1" / "1", (page / "c" / "0" / "0" / "1").read_bytes())
        cli.main(call)
        assert state["calls"] == 2


def test_the_pieces_the_next_page_needs_are_not_dropped(tmp_path, scene, monkeypatch):
    scan, _, ckpt, _, _ = scene
    fake_reader(monkeypatch)
    root, requested, lock, opened = zarr.open_group(scan, mode="r"), [], threading.Lock(), []

    def slow(path, level=0):
        opened.append(1)
        if len(opened) == 3:            # the third page is late: the second one is read before it asks for anything
            threading.Event().wait(1)
        return CountingArray(root[str(level)], requested, lock)

    monkeypatch.setattr(cli, "open_array", slow)
    meshes = [make_mesh(tmp_path / f"m{i}", z=z) for i, z in enumerate((18.0, 60.0, 18.5))]
    job = write_job(tmp_path / "jobs.txt", [f"--direction forward --tifxyz {m}" for m in meshes])
    cli.main(["batch", str(job), "--folder", str(tmp_path / "out"), "--zarr", "https://example.invalid/scan.zarr", "--ckpt", str(ckpt), "--device", "cpu"])
    assert requested and len(requested) == len(set(requested))


@pytest.mark.parametrize("lines", [
    ["--refine-tifxyz other", "--tifxyz other"],
    ["--tifxyz other", "--refine-tifxyz other"],
    ["--refine-tifxyz new", "--tifxyz new"],            # it does not exist yet
    ["--out other/x.tif", "--tifxyz other"],
    ["--out other/mask.tif", "--tifxyz other"],         # a mask it does not have yet
    ["--out copy.zarr/0/c/0/0/0.png", "--zarr copy.zarr"],
    ["--out second.pt.png", "--ckpt second.pt.png"],
])
def test_a_line_cannot_read_what_another_writes(tmp_path, scene, monkeypatch, lines):
    scan, mesh, ckpt, _, _ = scene
    state = fake_reader(monkeypatch)
    monkeypatch.chdir(tmp_path)
    other = make_mesh(tmp_path / "other", z=18)
    before = {f: f.read_bytes() for f in other.iterdir()}
    with pytest.raises(SystemExit, match="use two calls"):
        run_batch(write_job(tmp_path / "jobs.txt", ["--direction forward " + line for line in lines]), tmp_path / "out", scan, mesh, ckpt)
    assert state["loads"] == state["calls"] == 0 and before == {f: f.read_bytes() for f in other.iterdir()}


@pytest.mark.parametrize("name", ["done.json", "done.part", "sheet.png", "batch.lock"])
@pytest.mark.parametrize("what", ["lines", "checkpoint"])
def test_what_a_batch_reads_is_not_one_of_its_own_files(tmp_path, scene, monkeypatch, name, what):
    scan, mesh, ckpt, _, _ = scene
    state, out = fake_reader(monkeypatch), tmp_path / "out"
    out.mkdir()
    job = write_job(out / name if what == "lines" else tmp_path / "jobs.txt", ["--direction forward"])
    if what == "checkpoint":
        ckpt = out / name
        ckpt.write_bytes(b"weights")
    before = (out / name).read_bytes()
    with pytest.raises(SystemExit, match="batch itself writes"):
        run_batch(job, out, scan, mesh, ckpt)
    assert state["loads"] == state["calls"] == 0 and (out / name).read_bytes() == before


@pytest.mark.parametrize("name", ["out/01.png", "moved/x.tif"])
def test_a_change_that_keeps_size_and_time_is_seen(tmp_path, scene, monkeypatch, name):
    scan, mesh, ckpt, _, _ = scene
    fake_reader(monkeypatch)
    job, f = write_job(tmp_path / "jobs.txt", [f"--direction forward --refine-tifxyz {tmp_path / 'moved'}"]), tmp_path / name
    run_batch(job, tmp_path / "out", scan, mesh, ckpt)
    good, was = f.read_bytes(), f.stat()
    f.write_bytes(good[:-4] + b"oops")
    os.utime(f, ns=(was.st_atime_ns, was.st_mtime_ns))
    run_batch(job, tmp_path / "out", scan, mesh, ckpt)
    assert f.read_bytes() == good


def test_a_mask_added_to_the_moved_mesh_goes_away(tmp_path, scene, monkeypatch):
    scan, mesh, ckpt, _, _ = scene
    fake_reader(monkeypatch)
    job, mask = write_job(tmp_path / "jobs.txt", [f"--direction forward --refine-tifxyz {tmp_path / 'moved'}"]), tmp_path / "moved" / "mask.tif"
    run_batch(job, tmp_path / "out", scan, mesh, ckpt)
    tifffile.imwrite(mask, np.zeros((24, 24), np.uint8))
    run_batch(job, tmp_path / "out", scan, mesh, ckpt)
    assert not mask.exists()


def test_a_relative_name_belongs_to_the_folder_of_the_call(tmp_path, scene, monkeypatch):
    scan, mesh, ckpt, _, _ = scene
    fake_reader(monkeypatch)
    job = write_job(tmp_path / "jobs.txt", ["--direction forward --out page.png"])
    for place in ("a", "b"):
        (tmp_path / place).mkdir()
        monkeypatch.chdir(tmp_path / place)
        run_batch(job, tmp_path / "out", scan, mesh, ckpt)
        assert (tmp_path / place / "page.png").exists()


def test_a_half_replaced_mesh_is_not_read(tmp_path, scene, monkeypatch):
    scan, mesh, ckpt, _, _ = scene
    state = fake_reader(monkeypatch)
    moved, real_replace = make_mesh(tmp_path / "moved", z=18), os.replace
    for m in (mesh, moved):
        tifffile.imwrite(m / "mask.tif", np.full((24, 24), 255, np.uint8))

    def call(*words, name="jobs.txt"):
        run_batch(write_job(tmp_path / name, [" ".join(["--direction forward", *words])]), tmp_path / name[:-4], scan, mesh, ckpt)

    def stop(a, b):
        real_replace(a, b)
        if Path(b) == moved / "x.tif":
            raise KeyboardInterrupt

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(os, "replace", stop)
        call("--refine-tifxyz", str(moved))
    calls = state["calls"]
    with pytest.raises(SystemExit):
        call("--tifxyz", str(moved), name="next.txt")
    with pytest.raises(SystemExit, match="mixes two meshes"):
        cli.load_mesh(moved)
    assert state["calls"] == calls
    call("--refine-tifxyz", str(moved))
    assert cli.load_mesh(moved)[0][0, 0, 0] > 39 and not (moved / "unfinished").exists()
