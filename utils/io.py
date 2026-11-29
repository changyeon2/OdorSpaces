import json
import os
import tempfile

import numpy as np


def _atomic_write(path, mode, write_fn):
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, mode) as f:
            write_fn(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def atomic_json_dump(payload, path):
    _atomic_write(path, "w", lambda f: json.dump(payload, f, indent=4))


def atomic_npy_dump(array, path):
    _atomic_write(path, "wb", lambda f: np.save(f, array))


def atomic_torch_save(obj, path):
    import torch

    _atomic_write(path, "wb", lambda f: torch.save(obj, f))
