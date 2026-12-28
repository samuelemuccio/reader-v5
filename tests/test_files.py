"""What the single commands write and refuse to write, with a fake model and a small local scan."""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile
import zarr

from reader_v5 import cli, infer


def make_mesh(folder: Path, z: float = 40.0, scale: float = 0.5) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[8:56:2, 8:56:2].astype(np.float32)
    for k, a in {"x": x, "y": y, "z": np.full_like(x, z)}.items():
        tifffile.imwrite(folder / f"{k}.tif", a)
    (folder / "meta.json").write_text(json.dumps({"scale": [scale, scale]}), encoding="utf-8")
    return folder


@pytest.fixture
def scene(tmp_path):
    rng = np.random.default_rng(7)
    vol0 = rng.integers(1, 255, (80, 64, 64), np.uint8)
    vol1 = rng.integers(1, 255, (40, 32, 32), np.uint8)
    scan = tmp_path / "scan.zarr"
    root = zarr.open_group(scan, mode="w")
    for k, a in (("0", vol0), ("1", vol1)):
        root.create_array(k, shape=a.shape, dtype=a.dtype, chunks=(16, 16, 16))[:] = a
    mesh = make_mesh(tmp_path / "mesh")
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"")
    return scan, mesh, ckpt, vol0, vol1


def read_png(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)


@pytest.fixture
def read(scene, monkeypatch, tmp_path):
    """read(*words) runs read-tifxyz on the scene; read.calls counts the readings."""
    scan, mesh, ckpt, _, _ = scene

    def call(*words):
        cli.main(["read-tifxyz", "--tifxyz", str(mesh), "--zarr", str(scan), "--ckpt", str(ckpt), "--out", str(tmp_path / "a.png"), "--direction", "forward", "--device", "cpu", *map(str, words)])

    def read_once(model, stack, *a):
        call.calls += 1
        return stack.astype(np.float32).mean(0) / 255, stack[0].astype(np.float32) / 255

    call.calls = 0
    monkeypatch.setattr(cli, "load_reader", lambda *a: object())
    monkeypatch.setattr(infer, "_read_once", read_once)
    return call


@pytest.mark.parametrize("line", ["--out moved/x.tif --refine-tifxyz moved", "--refine-tifxyz mesh", "--out mesh/x.tif", "--out model.pt", "--out scan.zarr/0/a.png"])
def test_a_reading_never_writes_over_its_own_files(tmp_path, scene, read, monkeypatch, line):
    _, mesh, ckpt, _, _ = scene
    monkeypatch.chdir(tmp_path)
    before = {f: f.read_bytes() for f in [*mesh.iterdir(), ckpt]}
    with pytest.raises(SystemExit, match="--out"):
        read(*line.split())
    assert not read.calls and before == {f: f.read_bytes() for f in before}


def test_the_moved_mesh_keeps_nothing_of_an_earlier_one(tmp_path, scene, read, monkeypatch):
    mesh = scene[1]
    moved, call = tmp_path / "moved", ["--refine-tifxyz", tmp_path / "moved"]
    mask = np.full((24, 24), 255, np.uint8)
    mask[0] = 0
    tifffile.imwrite(mesh / "mask.tif", mask)
    read(*call)
    assert (~cli.load_mesh(moved)[1]).sum() == 24
    old = {f.name: f.read_bytes() for f in moved.iterdir()}
    (moved / "note.txt").write_text("mine", encoding="utf-8")
    (mesh / "mask.tif").unlink()
    with monkeypatch.context() as m:        # stopped half way: the earlier mesh is still whole
        m.setattr(Path, "write_text", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            read(*call)
    assert {f.name: f.read_bytes() for f in moved.iterdir() if f.name != "note.txt"} == old
    read(*call)
    assert cli.load_mesh(moved)[1].all() and sorted(f.name for f in moved.iterdir()) == ["meta.json", "note.txt", "x.tif", "y.tif", "z.tif"]


@pytest.mark.parametrize("last", ["x.tif", "z.tif", "mask.tif"])
def test_a_half_replaced_mesh_is_not_read(tmp_path, scene, read, monkeypatch, last):
    moved, real_replace = make_mesh(tmp_path / "moved", z=18), os.replace
    for m in (scene[1], moved):
        tifffile.imwrite(m / "mask.tif", np.full((24, 24), 255, np.uint8))

    def stop(a, b):
        real_replace(a, b)
        if Path(b) == moved / last:
            raise KeyboardInterrupt

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(os, "replace", stop)
        read("--refine-tifxyz", moved)
    with pytest.raises(SystemExit, match="mixes two meshes"):
        read("--tifxyz", moved)
    assert read.calls == 1
    read("--refine-tifxyz", moved)
    assert cli.load_mesh(moved)[0][0, 0, 0] > 39 and not (moved / "unfinished").exists()


@pytest.mark.parametrize("suffix", ["png", "jpg", "tif"])
def test_a_map_can_have_accents_in_its_name(tmp_path, read, suffix):
    read("--out", tmp_path / f"città αβγ.{suffix}")
    assert (tmp_path / f"città αβγ.{suffix}").exists()
