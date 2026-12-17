"""Replay the five submitted link predictors with a feedback delay of 200 events."""

import argparse
import gc
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
OUT = SRC / "experiments/results/tgb"
PYTGB = SRC / ".cache/pylib_tgb"
sys.path[:0] = [str(PYTGB), str(SRC / "experiments/tgb")]

import numpy as np
import torch
import safe_tgb
import timing_history as history

# Dataset version -> train, validation, test, nodes, relations in py-tgb 2.3.0.
SPLITS = {
    "tgbl-wiki-v2": (110232, 23621, 23621, 9227, 1),
    "tgbl-review-v2": (3413837, 730784, 728919, 352637, 1),
    "tgbl-coin-v2": (15966659, 3421416, 3421411, 638486, 1),
    "tgbl-flight-v2": (47043612, 10099015, 10026943, 18143, 1),
    "thgl-github": (12249711, 2624934, 2624932, 5856765, 14),
    "thgl-myket": (37542951, 8044922, 8044915, 1530835, 2),
    "thgl-forum": (16630396, 3563658, 3563653, 152816, 2),
}


def bounds(times, positions, start):
    """Exclusive history bound. A tie stays hidden even when it spans two batches."""
    batch = start + (positions - start) // 200 * 200
    return np.minimum(batch, np.searchsorted(times, times[positions], side="left"))


def fit_commands(entry, root):
    """Reuse the original five recipes, without their final test evaluation."""
    lines = (ROOT / "entries" / entry / "run_five_seeds.sh").read_text().splitlines()
    recipes = [shlex.split(line)[1:] for line in lines if line.startswith("python experiments/tgb/")]
    if len(recipes) != 5:
        raise ValueError("expected five seed commands")
    for seed, cmd in enumerate(recipes):
        if (cmd[cmd.index("--tag") + 1] != f"{entry}_s{seed}"
                or cmd[cmd.index("--seed") + 1] != str(seed)
                or cmd[-2:] != ["--root", "$TGB_ROOT"] or cmd.count("--score-test") != 1):
            raise ValueError("unrecognized training command")
        cmd.remove("--score-test")
        cmd[-1] = root
    return recipes


def fit(entry, folder):
    from tgb.utils.info import PROJ_DIR

    OUT.mkdir(parents=True, exist_ok=True)
    root = os.path.relpath(folder, PROJ_DIR)
    recipes = fit_commands(entry, root)
    for seed in range(5):
        for suffix in ("json", "pt"):
            if (OUT / f"{entry}_s{seed}.{suffix}").exists():
                raise FileExistsError("existing seed outputs, run without --fit or use a clean copy")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(PYTGB), os.getenv("PYTHONPATH", ""))),
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    # Match the first step of run_five_seeds.sh in a separate process to free the arrays.
    prepare = ("import sys; from tgb.linkproppred.dataset import LinkPropPredDataset; "
               "LinkPropPredDataset(name=sys.argv[1], root=sys.argv[2])")
    subprocess.run([sys.executable, "-c", prepare, entry.removesuffix("-v2"), root],
                   cwd=SRC, env=env, check=True)
    for cmd in recipes:
        subprocess.run([sys.executable, *cmd], cwd=SRC, env=env, check=True)


def events(stream, name, size, n, rels):
    """Read just the required rows in file order using the official ID conventions."""
    src = np.empty(size, np.int32)
    dst = np.empty_like(src)
    ts = np.empty(size, np.int64)
    rel = np.zeros(size, np.int16)
    weight = np.empty(size, np.float64) if name == "coin" else None
    ids = {}
    next(stream)
    for i in range(size):
        row = stream.readline()
        if not row:
            raise ValueError("short edge list")
        if name == "wiki":
            a, b, t, _ = row.split(b",", 3)
            src[i], dst[i], ts[i] = int(a), int(b) + 8227, int(float(t))
        else:
            t, a, b, w, *_ = row.rstrip().split(b",", 4)
            if b'"' in a or b'"' in b:
                raise ValueError("unexpected quoted node")
            if name in history.THG:
                a, b = int(a), int(b)
                rel[i] = int(w)
            ts[i] = int(t)
            src[i] = ids.setdefault(a, len(ids))
            dst[i] = ids.setdefault(b, len(ids))
            if weight is not None:
                weight[i] = float(w) or 1.0
    if max(src.max(), dst.max()) >= n or min(src.min(), dst.min()) < 0:
        raise ValueError("invalid node")
    if rel.min() < 0 or rel.max() >= rels or np.any(ts[1:] < ts[:-1]):
        raise ValueError("invalid relation or chronology")
    arrays = dict(src=src, dst=dst, ts=ts, rel=rel)
    if weight is not None:
        arrays["weight"] = np.log2(weight)
        if not np.all(np.isfinite(arrays["weight"])):
            raise ValueError("invalid weight")
    return arrays


def negatives(path, dataset, split, a, start, n):
    """Resolve the official negative set for every row, including duplicate keys."""
    from tgb.linkproppred.negative_sampler import NegativeEdgeSampler
    from tgb.linkproppred.thg_negative_sampler import THGNegativeEdgeSampler

    typed = dataset.startswith("thgl-")
    # THG query_batch looks up the pre-filtered (time, source, type) lists directly.
    sampler = (THGNegativeEdgeSampler(dataset, 0, n - 1, np.empty(0, np.int16)) if typed
               else NegativeEdgeSampler(dataset, 0, n - 1))
    sampler.eval_set[split] = safe_tgb.load_pkl(path)
    width = max(map(len, sampler.eval_set[split].values()))
    if not 0 < width <= 4096:
        raise ValueError("unexpected negative width")
    size = len(a["ts"]) - start
    neg = np.full((size, width), -1, np.int32)
    for i in range(0, size, 4096):
        sl = slice(start + i, start + min(i + 4096, size))
        s, d, t, r = (a[k][sl].astype(np.int64) for k in ("src", "dst", "ts", "rel"))
        rows = sampler.query_batch(s, d, t, *([r] if typed else []), split_mode=split)
        if len(rows) != len(s):
            raise ValueError("missing official row")
        for j, row in enumerate(rows):
            neg[i + j, :len(row)] = row
    if neg.min() < -1 or neg.max() >= n or np.any(neg[:, 0] < 0):
        raise ValueError("invalid negative IDs")
    return neg


@torch.inference_mode()
def evaluate(name, a, start, n, models, evaluator):
    memory = history.Reader(name, a, n)
    step = 200 if name == "wiki" else (1600 if name in ("github", "myket", "flight") else 400)
    size = len(a["ts"]) - start
    totals = np.zeros(len(models), dtype=np.float64)
    withheld = 0
    for i in range(0, size, step):
        sl = slice(i, min(i + step, size))
        pos = np.arange(start + i, start + sl.stop)
        s, y, t, r = (a[k][pos].astype(np.int64) for k in ("src", "dst", "ts", "rel"))
        c = np.column_stack((y, a["neg"][sl]))
        valid = c >= 0
        c = np.where(valid, c, 8227 if name == "wiki" else 0)
        limit = bounds(a["ts"], pos, start)
        withheld += int(np.sum(limit < np.searchsorted(a["ts"], t)))
        x = memory.read(s, r, c, t, limit)
        feed = tuple(map(torch.from_numpy, (s, r, c, x)))
        for k, model in enumerate(models):
            scores = history.score(model, name, *feed).numpy()
            rr = history.ranks(scores, valid)
            if i == 0:
                for v, mask, rank in zip(scores[:50], valid[:50], rr[:50]):
                    ref = evaluator.eval({"y_pred_pos": v[:1], "y_pred_neg": v[1:][mask[1:]][None],
                                          "eval_metric": ["mrr"]})["mrr"]
                    if abs(float(ref) - rank) > 1e-6:
                        raise ValueError("Evaluator disagreement")
            totals[k] += rr.sum()
    return totals / size, withheld


def run(entry, folder, split):
    from tgb.linkproppred.evaluate import Evaluator

    if split not in ("val", "test"):
        raise ValueError("unknown split")
    torch.set_num_threads(1)
    dataset = entry.removesuffix("-v2")
    name = dataset.split("-")[1]
    train, val, test, n, rels = SPLITS[entry]
    start, count = (train, val) if split == "val" else (train + val, test)
    directory = folder / dataset.replace("-", "_")
    version = "_v2" if entry.endswith("-v2") else ""
    models = []
    for seed in range(5):
        path = OUT / f"{entry}_s{seed}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"{path.name} missing. Use --fit on a clean copy first.")
        m = history.model(name, n, rels)
        m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        models.append(m.requires_grad_(False).eval())
    with (directory / f"{dataset}_edgelist{version}.csv").open("rb") as stream:
        a = events(stream, name, start + count, n, rels)
    if a["ts"][start] <= a["ts"][start - 1]:
        raise ValueError("unexpected split boundary")
    a["neg"] = negatives(directory / f"{dataset}_{split}_ns{version}.pkl", dataset, split, a, start, n)
    gc.collect()
    scores, hidden = evaluate(name, a, start, n, models, Evaluator(name=dataset))
    return dict(dataset=entry, split=split, batch=200, queries=count, queries_withheld_history=hidden,
                mrr_by_seed=scores.tolist(), mean_mrr=float(scores.mean()), sample_sd=float(scores.std(ddof=1)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SPLITS)
    parser.add_argument("--data", type=Path, default=SRC / "data/tgb/root",
                        help="Directory containing tgbl_wiki, tgbl_review, etc.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fit", action="store_true", help="Download and fit five seeds before validation")
    mode.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    folder = args.data.resolve()
    if args.fit:
        fit(args.dataset, folder)
    print(json.dumps(run(args.dataset, folder, args.split), indent=2, allow_nan=False))
