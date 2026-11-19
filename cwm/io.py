"""Hashes and artifacts. Every artifact is written to a temporary sibling and renamed into place, so an interrupted
run never leaves a partial file that a later run would take as done."""
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np


def _atomic(path, write, once=False):
    path = Path(path)
    if once and path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def state_sha256(module):
    """Hash of a module's weights, independent of the file that stored them."""
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        x = value.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str(x.dtype).encode())
        h.update(np.asarray(x.shape, dtype=np.int64).tobytes()); h.update(x.numpy().tobytes())
    return h.hexdigest()


def save(value, path):
    """torch.save that refuses to overwrite: models and features are written once."""
    import torch
    stream = io.BytesIO()
    torch.save(value, stream)
    _atomic(path, lambda f: f.write(stream.getvalue()), once=True)


def load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def savez(path, **arrays):
    """np.savez_compressed, atomically."""
    _atomic(path, lambda f: np.savez_compressed(f, **arrays))


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(value, path):
    _atomic(path, lambda f: f.write((json.dumps(value, indent=2) + "\n").encode()))
