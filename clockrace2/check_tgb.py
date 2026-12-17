"""Identify the distribution that owns the imported TGB evaluator and samplers."""
import base64
import hashlib
from importlib.metadata import distributions
from pathlib import Path


def installed():
    from tgb.linkproppred import evaluate, negative_sampler, thg_negative_sampler

    files = [Path(m.__file__).resolve() for m in (evaluate, negative_sampler, thg_negative_sampler)]
    root = files[0].parents[2]
    dist, = distributions(path=[str(root)], name="py-tgb")
    if dist.version != "2.3.0" or not dist.files:
        raise ValueError("wrong evaluator release")
    hashes = {}
    manifest = {str(f): f.hash for f in dist.files}
    for path in files:
        key = path.relative_to(root).as_posix()
        check = manifest[key]
        digest = hashlib.sha256(path.read_bytes())
        if (check is None or check.mode != "sha256"
                or base64.urlsafe_b64encode(digest.digest()).decode().rstrip("=") != check.value):
            raise ValueError("changed evaluator code")
        hashes[key] = digest.hexdigest()
    return dist.version, hashes
