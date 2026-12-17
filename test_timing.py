"""Run with python -m unittest test_timing. No dataset or stored weights needed."""

import unittest
import numpy as np
import torch

import timing
from timing import history as h


def prefix(name, a, end, s, r, c, t, n):
    """Use the published predictors on a physically shortened stream."""
    u, v, times, kinds = (a[k][:end] for k in ("src", "dst", "ts", "rel"))
    if name in h.THG:
        forum = name == "forum"
        m = h.thg2.Memory(u, v, times, kinds, n, typed=True, reverse=forum, src_clocks=forum)
        return m.features(s, r, c, t)
    if name == "flight":
        return h.flight.Memory(u, v, times, n).features(s, c, t)
    if name == "coin":
        amt = h.coin.amount_code(a["weight"][:end])
        return h.coin.Memory(u, v, times, n, 3, True, True, amt, True).features(s, c, t)
    if name == "wiki":
        m = h.wiki.Memory(n, 1000)
        m.add(u, v - 8227, times.astype(float))
        return m.features(s, t.astype(float))[np.arange(len(t))[:, None], c - 8227]
    m = h.review.v2.CausalState(n)
    m.history(u, v, times.astype(float))
    m.advance(t[0])
    return m.features(s, c, t.astype(float))


class TestTiming(unittest.TestCase):
    def test_schedules(self):
        for entry in timing.SPLITS:
            with self.subTest(entry=entry):
                commands = timing.fit_commands(entry, "example")
                self.assertEqual(len(commands), 5)
                for cmd in commands:
                    self.assertNotIn("--score-test", cmd)
                    self.assertEqual(cmd[-1], "example")
                    self.assertTrue((timing.SRC / cmd[0]).is_file())

    def test_cutoff(self):
        torch.set_num_threads(1)
        for entry in timing.SPLITS:
            with self.subTest(entry=entry):
                rng = np.random.default_rng(42)
                name = entry.split("-")[1]
                offset = 8227 if name == "wiki" else 0
                a = dict(src=rng.integers(0, 8, 440), dst=offset + rng.integers(0, 8, 440),
                         ts=np.arange(440) // 3 * 600, rel=rng.integers(0, 2, 440),
                         weight=rng.uniform(-2, 2, 440))
                pos = np.array([217, 218, 219, 223, 277, 416, 417, 422])
                limit = timing.bounds(a["ts"], pos, 17)
                self.assertEqual(limit.tolist(), [216, 216, 217, 217, 217, 217, 417, 417])
                s, t, r = (a[k][pos] for k in ("src", "ts", "rel"))
                c = np.tile(np.arange(9), (len(s), 1)) + offset
                x = h.Reader(name, a, 10).read(s, r, c, t, limit)
                for i, end in enumerate(limit):
                    z = slice(i, i + 1)
                    ref = prefix(name, a, int(end), s[z], r[z], c[z], t[z], 10)
                    np.testing.assert_allclose(x[z], ref, rtol=2e-6, atol=2e-6)
                for k in ("src", "dst", "rel", "weight"):
                    a[k][217:] = a[k][217:][::-1]
                other = h.Reader(name, a, 10).read(s[:6], r[:6], c[:6], t[:6], limit[:6])
                np.testing.assert_array_equal(other, x[:6])
                m = h.model(name, 10, 2).eval()
                inputs = tuple(map(torch.from_numpy, (s, r, c, x)))
                y = h.score(m, name, *inputs)
                flipped = h.score(m, name, inputs[0], inputs[1], inputs[2].flip(1), inputs[3].flip(1))
                torch.testing.assert_close(y, flipped.flip(1), rtol=2e-5, atol=2e-6)

    def test_ties_and_padding(self):
        scores = np.array([[4, 4, 0, 9], [1, 2, 3, 0], [4, 2, 3, 0]])
        valid = np.tile([True, True, True, False], (3, 1))
        np.testing.assert_allclose(h.ranks(scores, valid), [2 / 3, 1 / 3, 1])
