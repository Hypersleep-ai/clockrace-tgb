"""Evaluate the existing link models with an extra boundary on visible history."""

import numpy as np
import torch

import race_link_thg as thg
import race_link_thg_v2 as thg2
import race_link_coin_v4 as coin
import race_link_flight as flight
import race_link_v4 as wiki
import race_link_review_v7 as review

THG = {"github", "forum", "myket"}
review.v4.OPT.update(identity="none", pop_residual=True)
review.SAT.update(on=True, H=0.5)


class Positions:
    """Map real timestamps to exclusive stream positions and clip at each query's disclosure bound.

    Exposes the searchsorted interface of the timestamp vector in the submitted memories.
    Compress repeats to avoid doing a full event-array search for each lag of each candidate.
    """

    def __init__(self, t):
        self.size = len(t)
        start = np.r_[0, np.flatnonzero(t[1:] != t[:-1]) + 1]
        self.times = t[start]
        self.start = np.r_[start, len(t)]
        self.bound = None

    def __len__(self):
        return self.size

    def searchsorted(self, v, side="left", sorter=None):
        if sorter is not None or self.bound is None:
            raise ValueError("unbound time lookup")
        x = np.asarray(v)
        if len(x) != len(self.bound):
            raise ValueError("misaligned history limits")
        ix = self.start[self.times.searchsorted(x, side=side)]
        return np.minimum(ix, self.bound.reshape((len(x),) + (1,) * (x.ndim - 1)))

    def __array_function__(self, func, types, args, kwargs):
        if func is np.searchsorted:
            return self.searchsorted(*args[1:], **kwargs)
        return NotImplemented


def directory(mem, n, pairs, both):
    """First occurrence indices, including ties split between two disclosure blocks."""
    first = pairs.comp[pairs.start] & ((1 << pairs.nbits) - 1)
    src, dst = divmod(pairs.u, n)
    order = np.lexsort((first, src))
    mem.first_t = pairs.t[pairs.start]
    mem.h_src = src[order]
    mem.h_dst = dst[order]
    mem.h_first = mem.first_t[order]
    mem.h_lo = np.searchsorted(mem.h_src, np.arange(n + 1))
    mem.h_key = mem.h_src * (len(mem.ut) + 1) + first[order]
    if both:
        order = np.lexsort((first, dst))
        mem.g_first = mem.first_t[order]
        mem.g_lo = np.searchsorted(dst[order], np.arange(n + 1))
        mem.g_key = dst[order] * (len(mem.ut) + 1) + first[order]


class Typed(thg2.Memory):
    def __init__(self, s, d, t, r, n, forum):
        self.n, self.typed = n, True
        self.reverse = self.src_clocks = forum
        self.ut = Positions(t)
        ix = np.arange(len(t), dtype=np.int64)
        bits = (len(t) + 1).bit_length()

        def slots(k, clocks=True):
            return thg.Slots(k, ix, t, bits, clocks)

        self.fam = dict(
            pair=slots(s * n + d),
            dst=slots(d),
            src=slots(s, forum),
            pair_r=slots((r * n + s) * n + d),
            dst_r=slots(r * n + d),
            src_r=slots(r * n + s, False),
        )


class Flight(flight.Memory):
    def __init__(self, s, d, t, n):
        self.n = n
        self.ut = Positions(t)
        ix = np.arange(len(t), dtype=np.int64)
        bits = (len(t) + 1).bit_length()

        def slots(k):
            return flight.Slots(k, ix, t, bits)

        self.fam = dict(pair=slots(s * n + d), dst=slots(d), src=slots(s))
        directory(self, n, self.fam["pair"], False)


class Coin(coin.Memory):
    def __init__(self, s, d, t, n, amt):
        self.n = n
        self.paths = 3
        self.transitions = self.flow = self.amounts = self.novelty = True
        self.ut = Positions(t)
        ix = np.arange(len(t), dtype=np.int64)
        bits = (len(t) + 1).bit_length()
        self.fam = dict(
            pair=coin.Slots(s * n + d, ix, t, bits, amount=amt),
            dst=coin.Slots(d, ix, t, bits, payload=s, amount=amt),
            src=coin.Slots(s, ix, t, bits, payload=d, amount=amt),
        )
        # Close a transition with the newest strictly earlier event, even inside
        # a tie spanning a batch. Publish it only at the closing event's position.
        prior = self.ut.start[self.ut.times.searchsorted(t)]
        for kind, other in (("fl", "dst"), ("tr", "src")):
            bank = self.fam[other]
            j, found = bank.slot(s)
            prev = np.searchsorted(bank.comp, (j.astype(np.int64) << bits) | prior) - 1
            keep = found & (prev >= bank.start[j])
            x = bank.payload[prev[keep]]
            c = d[keep]
            k = ix[keep]
            stamp = t[keep]
            self.fam[kind + "s"] = coin.Slots((s[keep] * n + x) * n + c, k, stamp, bits)
            self.fam[kind + "g"] = coin.Slots(x * n + c, k, stamp, bits)
            del j, found, prev, keep, x, c, k, stamp
        directory(self, n, self.fam["pair"], True)

    def pair_cols(self, key, S, QR, T):
        # Original v4 counted events strictly after the last pair *timestamp*.
        # With positional keys rank(t)+1 becomes upper_bound(t), clipped too.
        cnt, dt, clk, first = self.fam["pair"].read(key, QR, T)
        has = cnt > 0
        gap = np.where(cnt > 1, (T - dt - first) / np.maximum(cnt - 1, 1), coin.NO_EVENT_DT)
        rel = np.where(cnt > 1, np.log1p(dt) - np.log1p(gap), 0.0)
        last_after = self.ut.searchsorted(T - dt, side="right")
        bank = self.fam["src"]
        since = np.where(has, bank.count(S, QR) - bank.count(S, last_after), 0)
        cols = [np.log1p(clk), np.log1p(cnt)[..., None], has[..., None], coin.slog(dt)[..., None]]
        cols.extend(self.window("pair", key, T, L) for L in coin.LAGS)
        return cols + [coin.slog(gap)[..., None], rel[..., None], np.log1p(since)[..., None]]


class Reader:
    def __init__(self, name, arr, n):
        self.name, self.arr, self.n = name, arr, n
        self.next = 0
        if name == "wiki":
            self.mem = wiki.Memory(n, 1000)
        elif name == "review":
            self.mem = review.v2.CausalState(n)
        else:
            s, d, t = (np.asarray(arr[k], np.int64) for k in ("src", "dst", "ts"))
            if name in THG:
                self.mem = Typed(s, d, t, arr["rel"].astype(np.int64), n, name == "forum")
            elif name == "flight":
                self.mem = Flight(s, d, t, n)
            elif name == "coin":
                self.mem = Coin(s, d, t, n, coin.amount_code(arr["weight"]))
            else:
                raise ValueError(name)

    def _advance(self, limit):
        if limit < self.next:
            raise ValueError("nonmonotone commit")
        for a in range(self.next, limit, 50000):
            sl = slice(a, min(a + 50000, limit))
            d = self.arr["dst"][sl].astype(np.int64)
            self.mem.add(
                self.arr["src"][sl],
                d - 8227 if self.name == "wiki" else d,
                self.arr["ts"][sl].astype(float),
            )
        self.next = limit

    def read(self, s, r, c, t, bound):
        if self.name in THG or self.name in ("flight", "coin"):
            self.mem.ut.bound = bound
            if self.name in THG:
                return self.mem.features(s, r, c, t)
            return self.mem.features(s, c, t)
        # Shared prefix for contiguous queries. Reveal no new observation when
        # their times differ inside the same block except previously closed ties.
        cuts = np.r_[0, np.flatnonzero(bound[1:] != bound[:-1]) + 1, len(s)]
        pieces = []
        for start, end in zip(cuts[:-1], cuts[1:]):
            self._advance(int(bound[start]))
            sl = slice(start, end)
            tt = t[sl].astype(float)
            if self.name == "wiki":
                all_pages = self.mem.features(s[sl], tt)
                pieces.append(all_pages[np.arange(len(tt))[:, None], c[sl] - 8227])
            else:
                pieces.append(self.mem.features(s[sl], c[sl], tt))
        return np.concatenate(pieces, axis=0)


def model(name, n, rels):
    if name in THG:
        return thg.Model(49 if name == "forum" else 34, rels, 64, 8)
    if name == "wiki":
        return wiki.Readout(
            2 * len(wiki.CLOCKS) + 6 + len(wiki.POP_TAUS) + 1 + 2 * len(wiki.COV_TAUS) + 2, 64, n, 1000, 0
        )
    if name == "review":
        return review.Model(n, 16, 64)
    if name == "flight":
        return flight.Model(40, 64)
    if name == "coin":
        return coin.Model(128, 64)
    raise ValueError(name)


def score(m, name, s, r, c, x):
    if name in THG:
        return m(r, x)
    if name == "wiki":
        # Index the trained bias by page instead of assuming any candidate order.
        if m.U.shape[1]:
            raise ValueError("unexpected identity width")
        return m.mlp(m.norm(x)).squeeze(-1) + m.bias[c - 8227]
    if name == "review":
        return m(s, c, x)
    return m(x)


def ranks(score, valid):
    if not np.all(np.isfinite(score[valid])):
        raise FloatingPointError("nonfinite valid score")
    x = score[:, 1:]
    y = score[:, :1]
    return 1 / (1 + 0.5 * (((x > y) & valid[:, 1:]).sum(1) + ((x >= y) & valid[:, 1:]).sum(1)))
