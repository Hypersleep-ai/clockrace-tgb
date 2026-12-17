"""Run five fixed predictors on one chronological stream. Only aggregate outputs leave the job."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from statistics import mean, stdev
import time

import numpy as np
import torch

import timing_history as original
from events import DATA, compile_lib
from events import DAY, walk
from stream import Stream


def graph(name, a, ix, c, bound):
    if name not in ("review", "myket"):
        return None, {}
    step = DAY if name == "review" else 21600
    return walk(compile_lib("walk"), name, a, DATA[name][3], ix, c, bound, step)


def verify_mrr(evaluator, values, active, rr, checks):
    for i in checks:
        score = evaluator.eval({"y_pred_pos": values[i, :1],
                                "y_pred_neg": values[i, 1:][active[i, 1:]][None],
                                "eval_metric": ["mrr"]})["mrr"]
        if not abs(float(score)-rr[i]) <= 1.e-6:
            raise ValueError("official scorer mismatch")


@torch.inference_mode()
def one(pair, name, inputs, features):
    old, member = pair
    s, r, c, x = inputs
    z, g, w, valid, extra = features
    if old.training or member.training or not torch.is_inference_mode_enabled():
        raise ValueError("expected frozen parameters")
    prior = original.score(old, name, s, r, c, x)
    values = member(z, g, r, prior, w, valid, extra)
    if values.shape != c.shape or values.dtype != torch.float32:
        raise ValueError("invalid issued scores")
    return values.numpy()


def predict(name, arrays, models, threads=4):
    from tgb.linkproppred.evaluate import Evaluator

    if not 1 <= threads <= 4 or len(models) != 5:
        raise ValueError("a complete five-run submission is required")
    a, aux, ix, candidates, bound = arrays
    n = DATA[name][3]
    if (len(ix) < 50 or ix[-1]+1 != len(a["ts"]) or not np.all(np.diff(ix) == 1)
            or len(candidates) != len(ix) or not np.array_equal(a["dst"][ix], candidates[:, 0])):
        raise ValueError("incomplete or mislabelled questions")
    t0 = time.monotonic()
    size = len(ix)
    width = candidates.shape[1]
    evaluator = Evaluator(name=DATA[name][0])
    checks = np.linspace(0, size-1, num=50, dtype=int)
    accum = np.zeros(5, np.float64)
    digests = [sha256() for _ in models]
    seen = tested = offered = 0
    print(name, "preparing history", size, width, flush=True)
    w, evidence = graph(name, a, ix, candidates, bound)
    elapsed = {"graph": time.monotonic()-t0}
    print(name, "graph ready", round(elapsed["graph"], 1), flush=True)
    reader = original.Reader(name, a, n)
    elapsed["history"] = time.monotonic()-t0
    block = 1600 if name in ("flight", "myket") else 400
    progress = 0
    with Stream(name, a, int(ix[0]), aux) as streams, ThreadPoolExecutor(threads) as workers:
        for i in range(0, size, block):
            sl = slice(i, min(i+block, size))
            j, limits, offered_ids = ix[sl], bound[sl], candidates[sl]
            s, r, t = (a[k][j].astype(np.int64) for k in ("src", "rel", "ts"))
            active = offered_ids >= 0
            c = np.where(active, offered_ids, 0).astype(np.int64)
            z, g, other = streams.read(j, offered_ids, limits)
            prior = reader.read(s, r, c, t, limits)
            inputs = tuple(torch.from_numpy(v) for v in (s, r, c, prior))
            features = (torch.from_numpy(z).float(), torch.from_numpy(g).float(),
                        None if w is None else torch.from_numpy(w[sl]), torch.from_numpy(active),
                        torch.from_numpy(other))
            audit = checks[(checks >= i) & (checks < sl.stop)]-i
            jobs = [workers.submit(one, pair, name, inputs, features) for pair in models]
            for k, future in enumerate(jobs):
                scores = future.result()
                rr = original.ranks(scores, active)
                verify_mrr(evaluator, scores, active, rr, audit)
                accum[k] += rr.sum()
                digests[k].update(rr.astype("<f8", copy=False).tobytes())
                tested += len(audit)
            seen += len(j)
            offered += int(active.sum())
            if seen >= progress:
                print(name, "issued", seen, "of", size, "elapsed", round(time.monotonic()-t0, 1), flush=True)
                progress = seen+max(block, size//40)
        work = streams.activity()
    if seen != size or tested != 250:
        raise ValueError("incomplete evaluation")
    scores = (accum / seen).tolist()
    return dict(queries=seen, candidates=offered, batch=200, mrr_by_seed=scores,
                mean_mrr=mean(scores), sample_sd=stdev(scores), official_checks=tested,
                rank_sha256=[digest.hexdigest() for digest in digests], activity=work,
                graph=evidence, seconds_to=elapsed, wall_s=time.monotonic()-t0)
