"""Many readings in one go, with one model load. Readings, layers and pieces of the scan are shared where the lines allow it."""
from __future__ import annotations

import functools
import hashlib
import itertools
import json
import os
import shlex
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import cv2
import numpy as np
from zarr.storage import LocalStore

from .cli import MESH, check_names, overwritten, parser, persist, real, set_device, to_u8, written
from .network import load_reader

HEX = "[0-9a-f]" * 32         # how the kept files and their folders are called
OWN = ("sheet.png", "done.json", "done.part", "batch.lock")       # what the batch writes next to the maps
AHEAD = 1       # pages prepared while the current one is read
CODE = hashlib.sha256(b"".join(f.read_bytes() for f in sorted(Path(__file__).parent.glob("*.py")))).hexdigest()       # another version of the reader or of its sampling grid keeps nothing
ABOUT = (".zarray", ".zattrs", "zarr.json")       # what a scan says about itself


def stamp(path: str, names=("",)) -> list:
    """Size and time of a file, or of the files with these names in a folder."""
    if not os.path.exists(path):
        raise SystemExit(f"{path} does not exist")
    return [str(Path(path).resolve()), [look(Path(path) / n) for n in names]]


def look(f) -> list | None:
    """Size and time of a file."""
    try:
        s = os.stat(f)
    except OSError:
        return None
    return [s.st_size, s.st_mtime_ns]


def fingerprint(f) -> str | None:
    """What a file holds, None when there is none."""
    try:
        return hashlib.sha256(Path(f).read_bytes()).hexdigest()
    except OSError:
        return None


def ask(url: str) -> dict | None:
    """What a server tells about a file without sending it."""
    import fsspec

    fs, path = fsspec.core.url_to_fs(url)
    try:
        got = persist(lambda: fs.info(path))
    except FileNotFoundError as e:      # fsspec says this for every failure, the cause tells which
        if e.__cause__ is not None and getattr(e.__cause__, "status", None) != 404:
            raise
        return None
    return {k: got[k] for k in ("ETag", "Content-MD5", "Last-Modified", "LastModified", "mtime", "size") if got.get(k) is not None}


def scan_state(path: str, level: int) -> list:
    """The state of a scan as its own description files show it. The pieces of a local scan are watched one by one, see Watched.
    Online, a piece that is replaced while these files stay the same goes unnoticed: asking about every piece would take as long as the download."""
    names = [at + n for at in ("", f"{level}/") for n in ABOUT]
    if "://" not in path:
        if not os.path.exists(path):
            raise SystemExit(f"{path} does not exist")
        return [str(Path(path).resolve()), look(path) if os.path.isfile(path) else None, [look(os.path.join(path, n)) for n in names]]
    try:
        with ThreadPoolExecutor(len(names)) as pool:
            got = list(pool.map(lambda n: ask(f"{path.rstrip('/')}/{n}"), names))
        there = [g for g in got if g is not None]
        if not there or any(not g.keys() - {"size"} for g in there):
            raise ValueError("no ETag and no date")
        return [path, got]
    except Exception as e:
        print(f"{path} does not say which version it is ({type(e).__name__}: {e}): nothing kept from it is used")
        return [path, time.time()]


def digest(what) -> str:
    return hashlib.sha256(json.dumps(what, default=str).encode()).hexdigest()[:32]


class Shelf:
    """Arrays kept in a folder. A file gets its name only when it is complete, so an interruption leaves nothing half written."""

    def __init__(self, folder: Path):
        self.folder = folder

    def __call__(self, what, make) -> np.ndarray:
        f = self.folder / f"{digest(what)}.npy"
        if f.exists():
            try:
                return np.load(f)
            except (ValueError, EOFError, OSError):      # damaged after a power cut
                pass
        a = np.asarray(make())
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{threading.get_ident()}.part")
        with open(tmp, "wb") as out:
            np.save(out, a)
        os.replace(tmp, f)
        return a

    def drop(self, names) -> None:
        for name in names:
            try:
                (self.folder / f"{name}.npy").unlink(missing_ok=True)
            except PermissionError:         # in use, the end of the batch clears it
                pass

    def clear(self) -> None:
        for f in [*self.folder.glob(HEX + ".npy"), *self.folder.glob(HEX + ".*part")]:
            f.unlink()
        if self.folder.exists() and not any(self.folder.iterdir()):
            self.folder.rmdir()


class Kept:
    """A scan whose pieces stay on disk once they are downloaded. used takes the name of every piece that was asked for."""

    def __init__(self, arr, name: list, shelf: Shelf, stop: threading.Event, used: set):
        self.arr, self.name, self.shelf, self.stop, self.used = arr, name, shelf, stop, used
        self.shape, self.dtype, self.chunks = arr.shape, np.dtype(np.uint8), getattr(arr, "chunks", None)

    def __getitem__(self, box) -> np.ndarray:
        if self.stop.is_set():
            raise SystemExit("stopped")
        what = [self.name, [[int(s.start), int(s.stop)] for s in box]]
        self.used.add(digest(what))
        return self.shelf(what, lambda: to_u8(np.asarray(self.arr[box])))


class Watched:
    """A local scan. seen takes the size and time of every file that holds a piece that was asked for."""

    def __init__(self, arr, seen: dict):
        self.arr, self.seen = arr, seen
        self.shape, self.dtype, self.chunks = arr.shape, arr.dtype, getattr(arr, "chunks", None)

    def __getitem__(self, box) -> np.ndarray:
        if isinstance(self.arr.store, LocalStore):        # a zip is one file, which scan_state looks at
            cells = (range(int(s.start) // n, (int(s.stop) - 1) // n + 1) for s, n in zip(box, self.arr.shards or self.arr.chunks))
            for f in (f"{self.arr.path}/{self.arr.metadata.encode_chunk_key(c)}".lstrip("/") for c in itertools.product(*cells)):
                if f not in self.seen:
                    self.seen[f] = look(self.arr.store.root / f)
        return self.arr[box]


def source(a) -> str:
    """Where the grey values come from."""
    return a.sv if a.cmd == "read-sv" else a.zarr


def surface(a, state) -> list:
    """What decides the layers of a page, apart from the views and the pieces of a local scan."""
    if a.cmd == "read-sv":
        return [state(a.sv, 0)]
    return [stamp(a.tifxyz, MESH), state(a.zarr, a.level), a.level, a.upsample, a.move]


def words_of(line: str) -> list[str]:
    """The words of a line. Quotes keep spaces together and a \\ is a part of a Windows path."""
    lex = shlex.shlex(line, posix=True)
    lex.whitespace_split, lex.escape, lex.commenters = True, "", ""
    try:
        return list(lex)
    except ValueError as e:
        raise SystemExit(f"{line}: {e}. Put a path that holds ' between double quotes")


def lines(args, common: list[str]) -> list:
    """The readings the file asks for, each as the options of its own command."""
    out, ap, state = [], parser(), functools.cache(scan_state)      # one answer for all lines
    text = [line.strip() for line in Path(args.file).read_text(encoding="utf-8-sig").splitlines()]
    for i, line in enumerate(t for t in text if t and not t.startswith("#")):
        words = common + words_of(line)
        sv = any(w.split("=")[0] == "--sv" for w in words)
        a = ap.parse_args(["read-sv" if sv else "read-tifxyz", "--out", str(Path(args.folder) / f"{i + 1:02d}.png"), *words])
        check_names(a, args.file)
        a.label = f"{i + 1:02d} {line}"
        out.append(a)
    if not out:
        raise SystemExit(f"{args.file} holds no reading")
    if len(set().union(*map(written, out))) < sum(len(written(a)) for a in out):
        raise SystemExit("two lines write the same file: give them another --out or --refine-tifxyz")
    taken = {real(Path(args.folder) / name): name for name in OWN}
    writer = {name: a for a in out for name in written(a)}
    for a in out:
        if clash := {*written(a)} & {*taken}:
            raise SystemExit(f"line {a.label}: the batch itself writes {taken[clash.pop()]} in this folder, give the line another --out")
        if clash := overwritten(taken, a):
            raise SystemExit(f"line {a.label}: it reads {clash}, which the batch itself writes, give another --folder")
        if clash := overwritten([name for name, b in writer.items() if b is not a], a):
            raise SystemExit(f"line {a.label} reads {clash}, which line {writer[clash].label} writes: use two calls, each with its own file of lines")
    for a in out:
        set_device(a)
        a.surface = surface(a, state)
        a.key = digest([a.surface, CODE, stamp(a.ckpt), written(a), {k: v for k, v in vars(a).items() if k not in ("load", "run", "label", "surface")}])
    return out


def contact_sheet(path: Path, maps: list[tuple[str, Path]], side: int = 640, across: int = 4) -> None:
    """Every map small, with its settings below, all on the same grey scale."""
    cells = []
    for label, f in maps:
        m = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE)
        k = side / max(m.shape)
        m = cv2.resize(m, (max(1, round(m.shape[1] * k)), max(1, round(m.shape[0] * k))), interpolation=cv2.INTER_AREA)
        cell = np.zeros((side + 96, side + 16), np.uint8)
        cell[8 : 8 + m.shape[0], 8 : 8 + m.shape[1]] = m
        for r, at in enumerate(range(0, min(len(label), 280), 70)):
            cv2.putText(cell, label[at : at + 70], (8, side + 28 + 20 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1, cv2.LINE_AA)
        cells.append(cell)
    n = min(across, len(cells))
    cells += [np.zeros_like(cells[0])] * (-len(cells) % n)
    cv2.imencode(".png", np.vstack([np.hstack(cells[i : i + n]) for i in range(0, len(cells), n)]))[1].tofile(path)


def lock(f) -> None:
    """Holds an open file for this process alone. The system lets go of it when the process ends, whatever the reason."""
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)


def batch(args, common: list[str]) -> None:
    folder = Path(args.folder)
    if real(args.file) in {real(folder / name) for name in OWN}:
        raise SystemExit(f"the batch itself writes {args.file}: give the file with the lines another name")
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "batch.lock", "a") as f:
        try:
            lock(f)
        except (BlockingIOError, PermissionError):
            raise SystemExit(f"another batch is working in {folder}: wait for it or give another --folder")
        read_all(args, common, folder)


def read_all(args, common: list[str], folder: Path) -> None:
    t0 = time.time()
    everything = lines(args, common)
    record = folder / "done.json"
    before = json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}
    done, pieces = before.get("maps", {}), before.get("pieces", {})       # pieces: for each page the files of the local scan it was sampled from
    for a in {digest(a.surface): a for a in everything}.values():
        page = digest(a.surface)
        if page not in pieces or any(look(os.path.join(source(a), f)) != was for f, was in pieces[page].items()):
            pieces.pop(page, None)
            done = {k: v for k, v in done.items() if v[2] != page}
    todo = [a for a in everything if not (a.key in done and all(fingerprint(f) == was for files in done[a.key][:2] for f, was in files.items()))]
    pages: dict[str, list] = {}         # lines that share a page follow each other: its layers are sampled once, then dropped
    for a in sorted(todo, key=lambda a: [b.surface[0] for b in todo].index(a.surface[0])):
        pages.setdefault(digest(a.surface), []).append(a)
    print(f"{len(everything)} readings, {len(everything) - len(todo)} already done, {len(pages)} pages to sample")
    work = folder / "work"
    scan = lambda a: Shelf(work / digest(a.surface[1:3]))         # one for each scan: surfaces that lie close together need mostly the same pieces
    readings = lambda a: Shelf(work / digest(a.surface[0]) / digest(a.surface))
    stop = threading.Event()
    used = {name: set() for name in pages}          # the pieces of the scan each page asked for

    def save_record() -> None:
        tmp = record.with_suffix(".part")
        tmp.write_text(json.dumps({"maps": done, "pieces": pieces}, indent=1), encoding="utf-8")
        os.replace(tmp, record)

    def load(group: list) -> tuple:
        a, name, seen = group[0], digest(group[0].surface), {}
        wrap = lambda arr: Watched(arr, seen) if "://" not in source(a) else arr if a.cmd == "read-sv" else Kept(arr, a.surface[1:3], scan(a), stop, used[name])
        page = a.load(a, [v for b in group for v in b.view], wrap)
        return page, {v: hashlib.sha256(np.ascontiguousarray(s)).hexdigest() for v, s in page[0].items()}, seen

    failed, model, loaded = set(), None, None
    pool, waiting, order = ThreadPoolExecutor(1), {}, list(pages)
    try:
        for i, name in enumerate(order):
            for n in order[i : i + 1 + AHEAD]:
                if n not in waiting:
                    waiting[n] = pool.submit(load, pages[n])
            for a in pages[name]:
                stale = [k for k, (maps, others, _) in done.items() if {*written(a)} & {*map(real, [*maps, *others])}]
                if stale:       # these files are about to change
                    for k in stale:
                        del done[k]
                    save_record()
                try:
                    if loaded != (a.ckpt, a.device, a.plain):
                        set_device(a)
                        model, loaded = load_reader(a.ckpt, a.device, not a.plain), (a.ckpt, a.device, a.plain)
                    page, layers, seen = waiting[name].result()
                    what = [CODE, stamp(a.ckpt), a.voxel_um, a.scale, a.overlap, a.batch_size, a.device, a.light, a.plain]
                    a.run(a, page, model, lambda part, make: readings(a)([layers[part[0]], what, part], make))
                except (Exception, SystemExit) as e:
                    failed.add(a.key)
                    print(f"FAILED {a.label}: {type(e).__name__}: {e}")
                    continue
                done[a.key] = [{str(f.resolve()): fingerprint(f) for f in files} for files in (a.maps, a.others)] + [name]
                pieces[name] = {**seen, **pieces.get(name, {})}       # the first look counts, earlier lines were read from it
                save_record()
            waiting[name] = page = None        # the layers of a finished page leave the memory
            fine = lambda n: not args.keep and not failed.intersection(b.key for b in pages[n])
            if fine(name):
                readings(pages[name][0]).clear()
            if i and fine(order[i - 1]):        # the pieces stay for one page more, the next surface is often the next turn of the scroll
                wait([waiting[n] for n in order[i + 1 : i + 1 + AHEAD]])        # the next page has asked for all it needs
                old = used.pop(order[i - 1])
                scan(pages[order[i - 1]][0]).drop(old.difference(*used.values()))
    finally:
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
    maps = [(a.label + (" " + Path(f).stem.rpartition("_")[2] if len(done[a.key][0]) > 1 else ""), Path(f)) for a in everything if a.key in done for f in done[a.key][0]]
    if maps:
        contact_sheet(folder / "sheet.png", maps)
        print(f"wrote {folder / 'sheet.png'} ({time.time() - t0:.0f} s)")
    if failed:
        raise SystemExit(f"{len(failed)} readings failed; the same call tries them again")
    if not args.keep:
        for d in [*work.glob(f"{HEX}/{HEX}"), *work.glob(HEX)]:       # also what an earlier --keep left
            Shelf(d).clear()
