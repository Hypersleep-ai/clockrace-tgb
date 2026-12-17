"""Two persistent event readers with a common, strictly earlier release boundary."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from events import COMPILER, DATA, TASKS, cutoff


@lru_cache(maxsize=5)
def library(mode):
    source = Path(__file__).with_suffix(".cpp")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "kernels.so"
        subprocess.run([*COMPILER, "-DLINK_BANK="+str(mode), str(source), "-o", str(path)], check=True)
        lib = ct.CDLL(str(path))
    ptr, number = ct.c_void_p, ct.c_int32
    lib.begin_link.argtypes = [number]*3 + [ptr]*6
    lib.begin_link.restype = ptr
    lib.advance_link.argtypes = [ptr, number, number] + [ptr]*5
    lib.advance_link.restype = number
    lib.end_link.argtypes = [ptr]
    lib.end_link.restype = None
    return lib


def checked(x, dtype, shape):
    if (not isinstance(x, np.ndarray) or x.dtype != dtype or x.shape != shape
            or not x.flags.c_contiguous or not x.flags.aligned):
        raise ValueError("unexpected kernel input layout")
    return x


class Bank:
    def __init__(self, mode, task, n, arrays, aux):
        self._lib = library(mode)
        self.work = np.zeros(16, np.int64)
        self._arrays = (*arrays, aux, self.work)
        self._handle = self._lib.begin_link(task, n, len(arrays[0]), *[a.ctypes.data for a in self._arrays])
        if not self._handle:
            raise RuntimeError("bank allocation")

    def read(self, ix, stop, candidates, out, shared):
        if not self._handle:
            raise ValueError("closed stream")
        code = self._lib.advance_link(self._handle, *candidates.shape,
                                      *[z.ctypes.data for z in (ix, stop, candidates, out, shared)])
        if code or self.work[0] != stop[-1]:
            raise RuntimeError(f"history cursor ({code})")

    def close(self):
        if self._handle:
            self._lib.end_link(self._handle)
            self._handle = None


class Stream:
    def __init__(self, name, data, start, aux=None):
        if name not in ("flight", "forum", "review", "myket"):
            raise ValueError("stream")
        _, _, _, self.n, roles = DATA[name]
        count = len(data["ts"])
        if not 0 <= start < count < 2**31:
            raise ValueError("start")
        dtypes = (np.int32, np.int32, np.int64, np.int16)
        parts = [checked(data[k], d, (count,)) for k, d in zip(("src", "dst", "ts", "rel"), dtypes)]
        s, d, self.t, r = parts
        if (min(s.min(), d.min(), r.min()) < 0 or max(s.max(), d.max()) >= self.n or r.max() >= roles
                or self.t[0] < 0 or np.any(self.t[1:] < self.t[:-1])):
            raise ValueError("address, relation or time")
        if (name == "review") != ("weight" in data) or (name == "flight") != (aux is not None):
            raise ValueError("unexpected auxiliary inputs")
        values = checked(data["weight"], np.float64, (count,)) if name == "review" else np.zeros(1, np.float64)
        side = checked(aux, np.float64, (self.n*5 + count,)) if name == "flight" else values
        if not np.isfinite(side).all():
            raise ValueError("invalid auxiliary value")
        self.start = start
        self.last = start - 1
        self.task = TASKS.index(name)
        self.clocks = Bank(0, self.task, self.n, parts, values)
        try:
            self.extra = Bank(self.task, self.task, self.n, parts, side)
        except BaseException:
            self.clocks.close()
            raise

    def read(self, ix, candidates, bound):
        m = len(ix)
        checked(ix, np.int64, (m,))
        checked(bound, np.int64, (m,))
        if (not m or ix[0] <= self.last or not np.all(ix[1:] > ix[:-1]) or ix[-1] >= len(self.t)
                or not np.array_equal(bound, cutoff(self.t, ix, self.start))):
            raise ValueError("wrong chronology or visibility")
        if (candidates.ndim != 2 or not 1 <= candidates.shape[1] <= 4097
                or candidates.min() < -1 or candidates.max() >= self.n):
            raise ValueError("candidate address")
        checked(candidates, np.int32, (m, candidates.shape[1]))
        x = np.empty((*candidates.shape, 56), np.float16)
        g = np.empty((m, 16), np.float16)
        other = np.empty((*candidates.shape, 24), np.uint8)
        self.clocks.read(ix, bound, candidates, x, g)
        self.extra.read(ix, bound, candidates, other, g)
        self.last = int(ix[-1])
        return x, g, other

    def activity(self):
        return dict(clock=self.clocks.work.tolist(), context=self.extra.work.tolist())

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.clocks.close()
        self.extra.close()
