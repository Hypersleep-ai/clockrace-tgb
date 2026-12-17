"""Evaluate the five released ClockRace 2 models. The default split is validation."""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from events import DATA, TEST_SIZE, HERE, SRC, files, inputs, sha
import timing_history as history
from model import Predictor
from predict import predict
from check_tgb import installed

ENTRIES = {d[0] + ("-v2" if d[0].startswith("tgbl-") else ""): k for k,d in DATA.items()}
ZEROS = {"es.weight", "ed.weight", "bd.weight"}


def tensors(name, pair):
    anchor, member = pair
    arrays = {}
    for part, module in (("anchor", anchor), ("model", member)):
        for key, tensor in module.state_dict().items():
            if ".acquired." in key:
                if not torch.equal(tensor, member.base.state_dict()[key.split(".acquired.", 1)[1]]):
                    raise ValueError("the two fitted stages must use the same frozen first stage")
                continue
            if name == "review" and part == "anchor" and key in ZEROS:
                if tensor.count_nonzero().item():
                    raise ValueError("Review uses no identity embeddings")
                continue
            arrays[part+"."+key] = tensor
    return arrays


def describe(value):
    return dict(shape=list(value.shape), dtype=value.dtype.str,
                sha256=hashlib.sha256(value.tobytes(order="C")).hexdigest())


def save(folder, name, pairs):
    """Write just the numeric inference arrays and their schema."""
    path = folder / f"clockrace2-{name}.npz"
    arrays = {}
    if len(pairs) != 5:
        raise ValueError("expected five matched pairs")
    for seed, pair in enumerate(pairs):
        for key, tensor in tensors(name, pair).items():
            a = tensor.detach().cpu().contiguous().numpy().copy(order="C")
            if a.dtype.str not in ("<f4", "<i8") or not np.isfinite(a).all():
                raise ValueError(key)
            arrays[f"s{seed}.{key}"] = a
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)
    doc = dict(file=path.name, bytes=path.stat().st_size, sha256=sha(path), stream=name,
               tensors={k:describe(v) for k,v in sorted(arrays.items())})
    with path.with_suffix(".json").open("x") as f:
        json.dump(doc, f, separators=(",", ":"), sort_keys=True)
        f.write("\n")


@torch.no_grad()
def load(name, directory, manifests):
    """Validate the entire asset before deserializing. No Python objects are allowed."""
    file = f"clockrace2-{name}.npz"
    p = directory / file
    doc = json.loads((manifests / (file[:-4]+".json")).read_bytes())
    if doc["stream"] != name or doc["file"] != file or p.stat().st_size != doc["bytes"] or sha(p) != doc["sha256"]:
        raise ValueError("use the weights matching the manifest")
    n, roles = DATA[name][-2:]
    pairs = [(history.model(name,n,roles).requires_grad_(False).eval(), Predictor(name)) for _ in range(5)]
    expected = {f"s{i}.{k}": t for i,pair in enumerate(pairs) for k,t in tensors(name, pair).items()}
    with np.load(p, allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(expected) or sorted(doc["tensors"]) != sorted(expected):
            raise ValueError("wrong number or names of parameters")
        for key, target in expected.items():
            value = archive[key]
            if (value.shape != tuple(target.shape) or value.dtype != target.numpy().dtype
                    or describe(value) != doc["tensors"][key] or not np.isfinite(value).all()):
                raise ValueError("invalid tensor "+key)
            target.copy_(torch.from_numpy(value))
    return pairs


def evaluate(entry, root, split, weights, manifests):
    if split not in ("val", "test"):
        raise ValueError("invalid split")
    version, _ = installed()
    name = ENTRIES[entry]
    _, train, val, _, _ = DATA[name]
    start, count = (train,val) if split == "val" else (train+val,TEST_SIZE[name])
    pairs = load(name, weights, manifests)
    folder, edges, negative = files(name, root)
    with edges.open("rb") as f, negative[split].open("rb") as g:
        arrays, meta = inputs(name, f, g, start, count, split, airports=folder/"airport_node_feat_v2.csv")
    gc.collect()
    out = predict(name, arrays, pairs)
    if out["queries"] != count or out["candidates"] != meta["scored_candidates"]:
        raise ValueError("incomplete scoring")
    return dict(dataset=entry, split=split, tgb=version, **{k:out[k] for k in (
        "queries", "candidates", "batch", "mrr_by_seed", "mean_mrr", "sample_sd", "official_checks", "rank_sha256")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=ENTRIES)
    p.add_argument("--data", type=Path, default=SRC/"data/tgb/root")
    p.add_argument("--weights", type=Path, default=HERE/"weights")
    p.add_argument("--manifests", type=Path, default=HERE/"manifests")
    p.add_argument("--split", choices=("val","test"), default="val")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps(evaluate(args.dataset, args.data.resolve(), args.split, args.weights, args.manifests),
                     indent=2, allow_nan=False))
