"""Load the HTRU1 Batched Dataset (Morello et al. 2014; Zenodo 3205409).

The files are Python pickles. A pickle can run arbitrary code when opened, so
this reader refuses everything except the few NumPy types the files need.
"""
import io
import pickle
from pathlib import Path

import numpy as np

TRAIN = [f"data_batch_{i}" for i in range(1, 6)]
TEST = ["test_batch"]

_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("_codecs", "encode"),
}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"blocked: {module}.{name}")
        return super().find_class(module.replace("numpy.core", "numpy._core"), name)


def read_batch(path):
    return SafeUnpickler(io.BytesIO(Path(path).read_bytes()), encoding="latin1").load()


def load(root="data/htru1/htru1-batches-py"):
    """Return (images, is_pulsar, names); images are (n, 3, 32, 32) uint8."""
    images, labels, names = [], [], []
    for name in TRAIN + TEST:
        batch = read_batch(Path(root) / name)
        images.append(np.asarray(batch["data"], dtype=np.uint8).reshape(-1, 3, 32, 32))
        labels += [int(v) == 0 for v in batch["labels"]]  # in the files, 0 means pulsar
        names += [str(n) for n in batch["filenames"]]
    return np.concatenate(images), np.array(labels), np.array(names)
