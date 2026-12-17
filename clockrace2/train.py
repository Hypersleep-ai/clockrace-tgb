"""Reproduce the two additional training stages from the five original predictors."""
import argparse
import gc
from pathlib import Path
import tempfile

import numpy as np
import torch

from events import DATA, HERE, SRC
from model import Duel, DelayedCascade, Predictor, DEPTH, short, objective
from run import ENTRIES, load, save, history
from training_data import questions, prepare

EPOCHS = ((0.002, 0.0), (0.0009, 0.0), (0.00032, 0.4))
RATES = ((0.0017, 0.0), (0.0008, 0.15), (0.00026, 0.6))


def batches(corpus, seed, epoch):
    """Shuffle groups, then batches within each group. Preserve the final fractional batch."""
    x, g, r, scores, w, extra, labels = corpus
    n, width = x.shape[:2]
    batch = max(8, 16384 // width)
    tile = 32 * batch
    rng = np.random.default_rng(seed + 17831 * (1 + epoch))
    groups = np.arange(0, n, tile)
    rng.shuffle(groups)
    for start in groups:
        end = min(start + tile, n)
        offsets = np.arange(0, end-start, batch)
        rng.shuffle(offsets)
        for offset in offsets:
            sl = slice(start+offset, min(start+offset+batch, end))
            a = torch.from_numpy(scores[seed][sl])
            features = (torch.from_numpy(x[sl]).float(), torch.from_numpy(g[sl]).float(),
                        torch.from_numpy(r[sl]), a, None if w is None else torch.from_numpy(w[sl]),
                        torch.ones_like(a, dtype=torch.bool))
            yield features, torch.from_numpy(extra[sl]), torch.from_numpy(labels[sl])


def fit(model, corpus, seed, second):
    schedule = RATES if second else EPOCHS
    heads = ("context", "residual", "stack") if second else ("counter", "fresh", "corrected")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=schedule[0][0], weight_decay=0.002)
    for ep,(lr,focus) in enumerate(schedule):
        model.train()
        for group in opt.param_groups:
            group["lr"] = lr
        seen = 0
        for features, extra, labels in batches(corpus, seed, ep):
            pred = model(*features, extra) if second else model(*features)
            valid = labels if second else features[-1]
            loss = sum(objective(pred[k], valid, focus) for k in heads)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training objective")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0, error_if_nonfinite=True)
            opt.step()
            seen += len(valid)
        if seen != len(corpus[0]):
            raise ValueError("incomplete epoch")
        print("seed", seed, "stage", 1+int(second), "epoch", ep+1, "examples", seen, flush=True)
    return model.requires_grad_(False).eval()


def fit_seed(name, corpus, seed):
    n = DATA[name][-1]
    torch.manual_seed(seed)
    first = fit(Duel(name,n), corpus, seed, False)

    def second(thin):
        torch.manual_seed(seed)
        # Reconstruct the frozen lower model before constructing either upper model.
        lower = Duel(name, n)
        lower.load_state_dict(first.state_dict())
        top = DelayedCascade(name, n, lower)
        return fit(short(top) if thin else top, corpus, seed, True)

    parts = {"base": first, "full": second(False)}
    if name in DEPTH:
        parts["thin"] = second(True)
    member = Predictor(name)
    weights = {part+"."+k:v for part,m in parts.items() for k,v in m.state_dict().items()}
    member.load_state_dict({k:weights[k] for k in member.state_dict()}, strict=True)
    return member


def original(name, entry, folder):
    anchors = []
    for i in range(5):
        a = history.model(name, *DATA[name][-2:])
        path = folder / f"{entry}_s{i}.pt"
        a.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        anchors.append(a.requires_grad_(False).eval())
    return anchors


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=ENTRIES)
    p.add_argument("--data", type=Path, default=SRC/"data/tgb/root")
    p.add_argument("--weights", type=Path, default=HERE/"weights")
    p.add_argument("--anchors", type=Path, help="Use the original five locally fitted .pt files")
    p.add_argument("--out", type=Path, required=True, help="New folder for refitted weights and manifest")
    p.add_argument("--scratch", type=Path, required=True, help="Existing local disk directory for the training arrays")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    name = ENTRIES[args.dataset]
    if args.out.exists():
        p.error("--out must be a new directory")
    bases = (original(name, args.dataset, args.anchors) if args.anchors else
             [pair[0] for pair in load(name, args.weights, HERE/"manifests")])
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory:
        corpus = prepare(name, questions(name,args.data.resolve()), bases, Path(directory))
        pairs = [(m, fit_seed(name, corpus, i)) for i,m in enumerate(bases)]
        del corpus
        gc.collect()
    args.out.mkdir(parents=True)
    save(args.out, name, pairs)
