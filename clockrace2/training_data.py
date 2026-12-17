"""Training rivals, disclosure boundaries and simultaneous outcomes for the two fits."""
import ctypes as ct
import gc

import numpy as np
import torch

from events import DATA, DAY, files, prefix, type_table, FlightInput, cutoff, compile_lib, walk
from stream import Stream
import timing_history as history

# Stratified blocks and number of training alternatives.
SIZES = {"flight": (10000, 20), "forum": (3500, 100), "myket": (10000, 20), "review": (3500, 100)}
TYPES = {"myket": (206939, 206939), "forum": (136511, 16305)}


def positions(train, blocks, rng):
    # Uniform stratification limits gradients but never truncates the retained stream.
    bins = np.linspace(1, train // 200, blocks + 1, dtype=np.int64)
    if np.any(np.diff(bins) < 1):
        raise ValueError("insufficient blocks")
    return (rng.integers(bins[:-1], bins[1:])[:, None] * 200 + np.arange(200)).ravel()


def role_pools(name, a, n):
    present = 1 + int(max(a["src"].max(), a["dst"].max()))
    kinds = a["types"][:present]
    if np.any(kinds < 0):
        raise ValueError("untyped training node")
    pools = {}
    cache = {}
    for rel, count in enumerate(TYPES[name]):
        ty = np.unique(kinds[a["dst"][a["rel"] == rel]])
        if len(ty) != 1:
            raise ValueError("relation does not determine type")
        key = int(ty[0])
        if key not in cache:
            nodes = np.flatnonzero(kinds == key).astype(np.int32)
            if len(nodes) > count or (len(nodes) < count and present >= n):
                raise ValueError("static role population mismatch")
            # Undisclosed addresses have identical state. A single unused
            # training address represents each draw from that part of the role.
            cache[key] = np.pad(nodes, (0, count - len(nodes)), constant_values=present)
        if len(cache[key]) != count:
            raise ValueError("inconsistent population")
        pools[rel] = cache[key]
    return pools


def typed_draw(rng, pools, r, y, K):
    out = np.empty((len(r), K), np.int32)
    for rel, pool in pools.items():
        j = np.flatnonzero(r == rel)
        if not len(j):
            continue
        v = pool[rng.integers(len(pool), size=(len(j), K))]
        for _ in range(32):
            collision = v == y[j, None]
            if not collision.any():
                break
            v[collision] = pool[rng.integers(len(pool), size=int(collision.sum()))]
        else:
            raise ValueError("positive collision in training")
        out[j] = v
    return out


class History:
    """Chronological distinct partners, k/2 satiation or historical competitors."""

    def __init__(self, a, n):
        self.n = n
        keys, first = np.unique(a["src"].astype(np.int64) * n + a["dst"], return_index=True)
        self.keys = keys
        self.first = first
        src = keys // n
        order = np.lexsort((first, src))
        self.dst = (keys % n)[order].astype(np.int32)
        self.stride = len(a["ts"]) + 1
        self.left = np.searchsorted(src, np.arange(n + 1))
        self.seq = (src * self.stride + first)[order]
        self.rank = np.empty(len(order), np.int32)
        self.rank[order] = (np.arange(len(order)) - self.left[src[order]]).astype(np.int32)

    def locate(self, s, c, bound):
        q = s * self.n + c
        j = np.minimum(np.searchsorted(self.keys, q), len(self.keys) - 1)
        return np.where((self.keys[j] == q) & (self.first[j] < bound), self.rank[j], -1)

    def draw(self, rng, s, c, bound, K):
        # Distinct eligible addresses. Shuffle order inside the history subset.
        lo = self.left[s]
        end = np.searchsorted(self.seq, s * self.stride + bound)
        where = self.locate(s, c, bound)
        count = end - lo - (where >= 0)
        if np.any(count < 0):
            raise ValueError("negative history")
        h = K // 2
        keep = np.arange(h) < np.minimum(count, h)[:, None]
        # Include every visible partner on short rows. Apply Floyd sampling otherwise.
        chosen = np.broadcast_to(np.arange(h), (len(s), h)).copy()
        ix = np.flatnonzero(count > h)
        if len(ix):
            for k in range(h):
                last = count[ix] - h + k
                pick = rng.integers(last + 1)
                duplicate = (chosen[ix, :k] == pick[:, None]).any(axis=1)
                chosen[ix, k] = np.where(duplicate, last, pick)
        actual = chosen + ((where[:, None] >= 0) & (chosen >= where[:, None]))
        hist = self.dst[np.where(keep, lo[:, None] + actual, 0)]
        out = rng.integers(self.n, size=(len(s), K), dtype=np.int32)
        out[:, :h] = np.where(keep, hist, out[:, :h])
        use = np.zeros_like(out, dtype=bool)
        use[:, :h] = keep
        # Uniform outside-history negatives. The TRAIN approximation draws with
        # replacement, like the underlying flights and transfers training races.
        row, col = np.nonzero(~use)
        for _ in range(40):
            drawn = out[row, col]
            bad = (drawn == c[row]) | (self.locate(s[row], drawn, bound[row]) >= 0)
            if not np.any(bad):
                break
            row, col = row[bad], col[bad]
            out[row, col] = rng.integers(self.n, size=len(row), dtype=np.int32)
        # A high-degree source may exhaust the pool, always avoid the answer.
        collision = out == c[:, None]
        while np.any(collision):
            out[collision] = rng.integers(self.n, size=collision.sum(), dtype=np.int32)
            collision = out == c[:, None]
        return out


def draw(name, a, n, j, K, rng):
    rivals = np.empty((len(j), K + 1), np.int32)
    rivals[:, 0] = a["dst"][j]
    if name in TYPES:
        pools = role_pools(name, a, n)
    else:
        hist = History(a, n)
    for i in range(0, len(j), 10000):
        sl = slice(i, i + 10000)
        q = j[sl]
        s, y, r = (a[k][q].astype(np.int64) for k in ("src", "dst", "rel"))
        if name in TYPES:
            rivals[sl, 1:] = typed_draw(rng, pools, r, y, K)
        else:
            rivals[sl, 1:] = hist.draw(rng, s, y, cutoff(a["ts"], q, 0), K)
        if np.any(rivals[sl, 1:] == y[:, None]) or np.any(rivals[sl] < 0) or np.any(rivals[sl] >= n):
            raise ValueError("invalid training competitor")
    return rivals


def claims(lib, n, a, j, c):
    length = len(a["ts"])
    if length >= 2**31 or length == 0 or len(j) == 0 or n * (int(a["rel"].max()) + 1) >= 2**31:
        raise ValueError("unsafe key shape")
    if (
        len(j) != len(c)
        or c.ndim != 2
        or c.shape[1] < 2
        or j.ndim != 1
        or j.min() < 0
        or j.max() >= length
    ):
        raise ValueError("question layout")
    arrays = [
        np.ascontiguousarray(y, dtype=z)
        for y, z in zip(
            (a["src"], a["dst"], a["ts"], a["rel"], j, c),
            (np.int32, np.int32, np.int64, np.int16, np.int64, np.int32),
            strict=True,
        )
    ]
    if not all(x.shape == (length,) for x in arrays[:4]) or np.any(a["ts"][1:] < a["ts"][:-1]):
        raise ValueError("invalid timeline")
    if any(v.min() < 0 or v.max() >= n for v in arrays[:2]) or a["rel"].min() < 0:
        raise ValueError("invalid role")
    mask = np.ones(c.shape, bool)
    counts = np.zeros(3, np.int64)
    fn = lib.supervise
    fn.argtypes = [ct.c_int32] * 4 + [ct.c_void_p] * 8
    fn.restype = ct.c_int
    code = fn(n, length, len(j), c.shape[1], *[x.ctypes.data for x in (*arrays, mask, counts)])
    if code or not mask[:, 0].all() or (~mask).sum() != counts[2]:
        raise ValueError(f"invalid outcomes {code}")
    return mask, counts


def check(a, j, c, mask):
    affected = np.flatnonzero(~mask.all(axis=1))
    steps = np.r_[np.linspace(0, len(j) - 1, 50, dtype=int), affected[:16], affected[-16:]]
    for i in np.unique(steps):
        q = j[i]
        t = a["ts"][q]
        sl = slice(*[a["ts"].searchsorted(t, side=side) for side in ("left", "right")])
        ok = (a["src"][sl] == a["src"][q]) & (a["rel"][sl] == a["rel"][q])
        actual = a["dst"][sl][ok]
        if not np.array_equal(~np.isin(c[i, 1:], actual), mask[i, 1:]):
            raise ValueError("wrong exposure label")
    return int(len(affected))


def questions(name, root):
    key, train, _, n, roles = DATA[name]
    folder, edges, _ = files(name, root)
    with edges.open("rb") as f:
        source = FlightInput(f, n, train) if name == "flight" else f
        a, ids, _ = prefix(source, name, train, n, roles)
        aux = source.finish(folder/"airport_node_feat_v2.csv", ids) if name == "flight" else None
    if name in TYPES:
        a["types"] = type_table(folder/(key + "_nodetype.csv"), ids, n)
    del ids, source
    rng = np.random.default_rng(20261216)
    blocks, k = SIZES[name]
    ix = positions(train, blocks, rng)
    c = draw(name, a, n, ix, k, rng)
    limits = cutoff(a["ts"], ix, 0)
    return a, aux, ix, c, limits


@torch.inference_mode()
def prepare(name, arrays, anchors, folder):
    """Use a disk-backed training set. All five seeds receive the same draws."""
    a, aux, ix, c, bound = arrays
    n = DATA[name][3]
    labels, counts = claims(compile_lib("supervision"), n, a, ix, c)
    check(a, ix, c, labels)
    print("Other true outcomes excluded in stage two", counts[2], flush=True)

    def allocate(key, dtype, *shape):
        return np.lib.format.open_memmap(folder / (key+".npy"), mode="w+", dtype=dtype, shape=shape)

    x = allocate("counts_and_times", np.float16, *c.shape, 56)
    g = allocate("sender", np.float16, len(ix), 16)
    extra = allocate("context", np.uint8, *c.shape, 24)
    scores = [allocate("anchor_"+str(seed), np.float32, *c.shape) for seed in range(len(anchors))]
    step = 400 if c.shape[1] > 100 else 1600
    reader = history.Reader(name, a, n)
    with Stream(name, a, 0, aux) as streams:
        for i in range(0, len(ix), step):
            sl = slice(i, min(i+step,len(ix)))
            j = ix[sl]
            x[sl], g[sl], extra[sl] = streams.read(j, c[sl], bound[sl])
            s, r, t = (a[k][j].astype(np.int64) for k in ("src", "rel", "ts"))
            dst = c[sl].astype(np.int64)
            old = reader.read(s, r, dst, t, bound[sl])
            features = tuple(map(torch.from_numpy, (s, r, dst, old)))
            for seed, base in enumerate(anchors):
                scores[seed][sl] = history.score(base, name, *features).numpy()
    del reader, streams
    for v in (x, g, extra, *scores):
        v.flush()
    gc.collect()
    w = None
    if name in ("review","myket"):
        step = 14*DAY if name == "review" else DAY
        w, _ = walk(compile_lib("walk"), name, a, n, ix, c, bound, step, folder/"graph.npy")
    return x, g, a["rel"][ix].astype(np.int64), scores, w, extra, labels
