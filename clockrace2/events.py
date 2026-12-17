"""Official inputs, split sizes and visible history for ClockRace 2."""
import csv
import ctypes as ct
import gc
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
sys.path[:0] = [str(SRC / ".cache/pylib_tgb"), str(SRC / "experiments/tgb")]
from safe_tgb import _Unpickler

# Public name, training events, validation events, nodes and edge types.
DATA = {
    "flight": ("tgbl-flight", 47043612, 10099015, 18143, 1),
    "forum": ("thgl-forum", 16630396, 3563658, 152816, 2),
    "myket": ("thgl-myket", 37542951, 8044922, 1530835, 2),
    "review": ("tgbl-review", 3413837, 730784, 352637, 1),
}
TEST_SIZE = {"flight": 10026943, "forum": 3563653, "myket": 8044915, "review": 728919}
TASKS = (None, None, "review", "forum", "myket", None, "flight")
BATCH = 200
DAY = 86400
FIELDS = ("one_step", "three_step", "forward", "peak", "support", "background")
COMPILER = [
    "g++",
    "-std=c++20",
    "-O3",
    "-march=native",
    "-ffp-contract=off",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-fPIC",
    "-shared",
]


def files(name, root):
    key = DATA[name][0]
    suffix = "_v2" if key.startswith("tgbl-") else ""
    folder = root / key.replace("-", "_")
    return (folder, folder / (key + "_edgelist" + suffix + ".csv"),
            {split: folder / (key + "_" + split + "_ns" + suffix + ".pkl") for split in ("val","test")})


def compile_lib(stem):
    src = Path(__file__).with_name(stem + ".cpp")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "kernel.so"
        subprocess.run([*COMPILER, str(src), "-o", str(path)], check=True)
        return ct.CDLL(str(path))


def descriptors(a, j, c, bound):
    events = hashlib.sha256()
    candidates = hashlib.sha256()
    limits = hashlib.sha256()
    for pos in range(0, len(j), 40000):
        sl = slice(pos, pos + 40000)
        i = j[sl]
        events.update(
            np.column_stack([i, a["ts"][i], a["src"][i], a["rel"][i], c[sl, 0]]).astype("<i8").tobytes()
        )
        candidates.update(c[sl].astype("<i4", copy=False).tobytes())
        limits.update(bound[sl].astype("<i8", copy=False).tobytes())
    return dict(
        events_sha256=events.hexdigest(),
        candidates_sha256=candidates.hexdigest(),
        bounds_sha256=limits.hexdigest(),
    )


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cutoff(times, pos, start):
    """Exclusive history bound for each query. start is the first row in this split."""
    pos = np.asarray(pos, dtype=np.int64)
    if np.any(pos < start) or np.any(pos >= len(times)):
        raise ValueError("outside split")
    return np.minimum(
        start + (pos - start) // BATCH * BATCH, np.searchsorted(times, times[pos], side="left")
    )


def type_table(path, ids, n):
    # Only IDs with a prefix mapping are meaningful. No future membership is disclosed.
    out = np.full(n, -1, np.int16)
    with path.open("rb") as f:
        next(f)
        for line in f:
            raw_id, kind = map(int, line.split(b","))
            if raw_id in ids:
                out[ids[raw_id]] = kind
    if np.any(out[: len(ids)] < 0):
        raise ValueError("incomplete types")
    return out


def prefix(stream, name, size, n, rels):
    """Reproduce the installed TGB row maps using just a fixed number of records."""
    typed = DATA[name][0].startswith("thgl-")
    src = np.empty(size, np.int32)
    dst = np.empty_like(src)
    ts = np.empty(size, np.int64)
    rel = np.zeros(size, np.int16)
    weight = np.empty(size, np.float64) if name == "review" else None
    ids = {}
    digest = hashlib.sha256(stream.readline())
    for i in range(size):
        row = stream.readline()
        if not row:
            raise ValueError("short prefix")
        digest.update(row)
        t, a, b, w, *_ = row.rstrip().split(b",", 4)
        if b'"' in a or b'"' in b:
            raise ValueError("quoted node")
        if typed:
            a, b = int(a), int(b)
            rel[i] = int(w)
        ts[i] = int(t)
        src[i] = ids.setdefault(a, len(ids))
        dst[i] = ids.setdefault(b, len(ids))
        if weight is not None:
            weight[i] = float(w) or 1.0
        if (i + 1) % 5000000 == 0:
            print("prefix", name, i + 1, flush=True)
    if max(int(src.max()), int(dst.max())) >= n or min(int(src.min()), int(dst.min())) < 0:
        raise ValueError("invalid node")
    if rel.min() < 0 or rel.max() >= rels or np.any(ts[1:] < ts[:-1]):
        raise ValueError("invalid relation or chronology")
    arrays = dict(src=src, dst=dst, ts=ts, rel=rel)
    if weight is not None:
        arrays["weight"] = np.log2(weight)
        if not np.all(np.isfinite(arrays["weight"])):
            raise ValueError("invalid weight")
    return arrays, ids, digest.hexdigest()


AIR_SHA = "18ad4803e4dd292a42345ef64f714d48b648a9736f0441280fc7ea2ce9cdaa76"


def airport(rows, ids, n):
    # Only categorical equality and the predeclared type scale are used.
    country, region = {}, {}
    ports = np.zeros((n, 5), np.float64)
    scale = {"heliport": 1, "small_airport": 2, "medium_airport": 3, "large_airport": 4}
    for code, kind, _, area, lon, lat in rows:
        key = code.encode()
        if key not in ids or not area or not lon or not lat:
            continue
        region.setdefault(area, 1 + len(region))
        nation = area.split("-")[0]
        country.setdefault(nation, 1 + len(country))
        ports[ids[key]] = [float(lon), float(lat), country[nation], region[area], scale.get(kind, 1)]
    if not np.all(np.isfinite(ports)) or np.any(np.abs(ports[:, :2]) > [180, 90]):
        raise ValueError("unusable coordinates")
    return ports


class FlightInput:
    """Remember only the equality key of each historical service in this pass."""
    def __init__(self, src, n, size):
        self.src = src
        self.n = n
        self.aux = np.zeros(5*n + size, np.float64)
        self.row = -1

    def readline(self):
        raw = self.src.readline()
        if self.row >= 0:
            service = raw.split(b",", 4)[3]
            if service.strip():
                token = hashlib.blake2b(service, digest_size=6).digest()
                self.aux[5*self.n + self.row] = int.from_bytes(token, "little") + 1
        self.row += 1
        return raw

    def finish(self, table, ids):
        with table.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != AIR_SHA:
                raise ValueError("wrong airport table")
        with table.open(newline="") as f:
            rows = csv.reader(f)
            next(rows)
            self.aux[:5*self.n] = airport(rows, ids, self.n).ravel()
        return self.aux


def rivals(dataset, split, a, start, n, f):
    from tgb.linkproppred.negative_sampler import NegativeEdgeSampler
    from tgb.linkproppred.thg_negative_sampler import THGNegativeEdgeSampler

    typed = dataset.startswith("thgl-")
    sampler = (THGNegativeEdgeSampler(dataset, 0, n-1, np.empty(0, np.int16)) if typed
               else NegativeEdgeSampler(dataset, 0, n-1))
    sampler.eval_set[split] = _Unpickler(f).load()
    width = max(map(len, sampler.eval_set[split].values()))
    if not 0 < width <= 4096:
        raise ValueError("negative width")
    size = len(a["ts"]) - start
    c = np.full((size, width+1), -1, np.int32)
    c[:, 0] = a["dst"][start:]
    for i in range(0, size, 4096):
        sl = slice(start+i, min(start+i+4096, start+size))
        s, d, t, r = (a[k][sl].astype(np.int64) for k in ("src", "dst", "ts", "rel"))
        rows = sampler.query_batch(s, d, t, *([r] if typed else []), split_mode=split)
        if len(rows) != len(s):
            raise ValueError("missing official query")
        for j, row in enumerate(rows):
            c[i+j, 1:len(row)+1] = row
    if np.any(c[:, 1] < 0) or c.min() < -1 or c.max() >= n:
        raise ValueError("invalid candidate")
    return c, len(sampler.eval_set[split])


def inputs(name, edges, negative_file, start, size, split, *, airports=None, expected_prefix=None):
    if split not in ("val", "test"):
        raise ValueError("split")
    dataset, train, val, n, roles = DATA[name]
    if ((split == "val" and (start != train or size != val)) or
            (split == "test" and start != train+val) or size <= 0):
        raise ValueError("split boundary")
    source = FlightInput(edges, n, start+size) if name == "flight" else edges
    a, ids, checksum = prefix(source, name, start+size, n, roles)
    if expected_prefix is not None and checksum != expected_prefix:
        raise ValueError("changed prefix")
    aux = source.finish(airports, ids) if name == "flight" else None
    del ids, source
    gc.collect()
    print(name, "bounded edge stream prepared", flush=True)
    c, keys = rivals(dataset, split, a, start, n, negative_file)
    gc.collect()
    ix = np.arange(start, start+size, dtype=np.int64)
    bound = cutoff(a["ts"], ix, start)
    if (not np.array_equal(a["dst"][ix], c[:, 0]) or bound[0] <= 0
            or np.any(a["ts"][bound-1] >= a["ts"][ix]) or np.any(bound[1:] < bound[:-1])
            or np.any(bound > start + (ix-start)//200*200)):
        raise ValueError("visibility")
    meta = descriptors(a, ix, c, bound)
    meta.update(official_keys=keys, prefix_sha256=checksum, width=c.shape[1]-1,
                queries=len(ix), scored_candidates=sum(int((c[i:i+10000]>=0).sum())
                                                        for i in range(0, size, 10000)))
    return (a, aux, ix, c, bound), meta


def stops(t, j, bound, step):
    """Exclusive snapshot index. Even an earlier wall-time boundary can land inside the current batch."""
    stamp = t[j] // step * step
    stop = np.minimum(np.searchsorted(t, stamp), bound)
    if np.any(np.diff(stop) < 0) or np.any(stop > bound) or np.any(stamp > t[j]):
        raise ValueError("snapshot timing")
    return stamp, stop


def walk(lib, name, a, n, j, c, bound, step, path=None):
    if name not in ("myket", "review") or step <= 0:
        raise ValueError("invalid graph")
    w = a["weight"] if name == "review" else np.zeros(1, np.float64)
    t = a["ts"]
    if (
        len(t) >= 2**31
        or len(j) >= 2**31
        or j.ndim != 1
        or bound.shape != j.shape
        or c.ndim != 2
        or len(j) != len(c)
    ):
        raise ValueError("shape")
    if j.min() < 0 or j.max() >= len(t) or c.max() >= n or bound.min() < 0 or np.any(bound > j):
        raise ValueError("graph lookup")
    if any(a[k].shape != t.shape or a[k].min() < 0 or a[k].max() >= n for k in ("src", "dst")):
        raise ValueError("invalid address")
    if name == "review" and w.shape != t.shape:
        raise ValueError("review weights")
    stamp, stop = stops(t, j, bound, step)
    values = [
        np.ascontiguousarray(v, dtype=d)
        for v, d in zip(
            [a["src"], a["dst"], t, w, j, c, stamp, stop],
            [np.int32, np.int32, np.int64, np.float64, np.int64, np.int32, np.int64, np.int64],
        )
    ]
    shape = (*c.shape, len(FIELDS))
    out = (
        np.empty(shape, np.float32)
        if path is None
        else np.lib.format.open_memmap(path, mode="w+", shape=shape, dtype=np.float32)
    )
    stats = np.zeros(7, np.int64)
    lib.paths.argtypes = [ct.c_int32] * 5 + [ct.c_void_p] * 10 + [ct.c_int32]
    lib.paths.restype = ct.c_int
    code = lib.paths(
        int(name == "review"),
        n,
        len(t),
        len(j),
        c.shape[1],
        *[x.ctypes.data for x in (*values, out, stats)],
        int(path is not None),
    )
    if code or stats[6] != stop[-1]:
        raise ValueError(f"walk failed {code}")
    if path is not None:
        out.flush()
    info = dict(
        zip(
            (
                "snapshots",
                "active_pairs_summed",
                "messages",
                "two_step_products",
                "candidate_lookups",
                "two_step_rows",
                "last_position",
            ),
            map(int, stats),
        )
    )
    info.update(
        step_s=step,
        delayed_snapshots_for_queries=int((stop < np.searchsorted(t, stamp)).sum()),
        snapshot_digest=hashlib.sha256(
            np.column_stack([stamp, stop]).astype("<i8").tobytes()
        ).hexdigest(),
    )
    return out, info
