"""Synthetic tests. No benchmark inputs or model files are required."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from events import DATA, cutoff, compile_lib
from model import Predictor
from run import history, save, load
from stream import Stream
from training_data import claims


def sample(name):
    size = 425
    _, _, _, n, roles = DATA[name]
    ix = np.arange(11, size, dtype=np.int64)
    t = np.arange(size, dtype=np.int64)//3 + 86400
    a = dict(src=np.arange(size, dtype=np.int32)%3, dst=3+np.arange(size,dtype=np.int32)%5,
             ts=t, rel=np.arange(size,dtype=np.int16)%roles)
    if name == "review":
        a["weight"] = np.ones(size,np.float64)
    aux = np.zeros(5*n+size, np.float64) if name == "flight" else None
    c = np.column_stack((a["dst"][ix], np.full(len(ix),8,np.int32)))
    return a, aux, ix, c, cutoff(t,ix,11)


class TestModels(unittest.TestCase):
    def test_tied_edge_and_later_question(self):
        for name in DATA:
            a, aux, ix, c, stop = sample(name)
            self.assertEqual(list(stop[[0,199,200,201,202]]), [9,11,210,210,211])
            with Stream(name,a,11,aux) as reader:
                first = reader.read(ix,c,stop)
            # Replace every outcome in the first prediction block. None can affect its evidence.
            a["dst"][11:] = 0
            with Stream(name,a,11,aux) as reader:
                second = reader.read(ix[:200],c[:200],stop[:200])
            for before, after in zip(first,second):
                np.testing.assert_array_equal(before[:200],after)

    def test_other_true_outcome(self):
        a = dict(src=np.array([0,0,0]), dst=np.array([1,2,1]), ts=np.array([1,1,2]), rel=np.zeros(3))
        m, _ = claims(compile_lib("supervision"),3,a,np.array([0,2]),np.array([[1,2],[1,2]]))
        self.assertEqual(m.tolist(), [[True,False],[True,True]])

    def test_round_trip(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        for name in DATA:
            with tempfile.TemporaryDirectory() as d:
                p = Path(d)
                anchor = history.model(name, *DATA[name][-2:]).eval()
                pair = anchor, Predictor(name)
                save(p, name, [pair]*5)
                restored = load(name,p,p)
                for x,y in zip(pair, restored[0]):
                    for key,v in x.state_dict().items():
                        self.assertTrue(torch.equal(y.state_dict()[key],v))


if __name__ == "__main__":
    unittest.main()
