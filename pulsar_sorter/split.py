"""Split HTRU1 so lookalike plots never straddle training and testing.

HTRU1 has about two plots per real pulsar (1,194 from 521 sources) but does not
say which plots share a source. Plots that are nearly identical in all three
panels, ignoring pulse phase, are treated as one group. This catches obvious
repeats; it cannot prove that no source is shared.
"""
import numpy as np
from scipy.sparse.csgraph import connected_components


def _rows(m):
    m = m.reshape(len(m), -1).astype(np.float64)
    m = m - m.mean(1, keepdims=True)
    return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)


def lookalike_groups(images, threshold=0.97):
    surface = _rows(images[:, 0])
    alike = surface @ surface.T > threshold
    for c in (1, 2):
        f = np.fft.fft(_rows(images[:, c].mean(1)), axis=1)
        best = np.stack([np.fft.ifft(v * f.conj(), axis=1).real.max(1) for v in f])
        alike &= best > threshold
    return connected_components(alike, directed=False)[1]


def make_split(images, y, seed=0, fractions=(0.6, 0.2, 0.2)):
    """Return an array of 'train' / 'val' / 'test' labels."""
    rng = np.random.default_rng(seed)
    out = np.empty(len(y), dtype="<U5")
    names = np.array(["train", "val", "test"])
    _, dup = np.unique(images.reshape(len(images), -1), axis=0, return_inverse=True)
    for cls in (True, False):
        idx = np.flatnonzero(y == cls)
        groups = lookalike_groups(images[idx]) if cls else np.unique(dup[idx], return_inverse=True)[1]
        sizes = np.bincount(groups)
        order = rng.permutation(len(sizes))
        # Fill whichever part is furthest below its target, largest groups first.
        order = order[np.argsort(-sizes[order], kind="stable")]
        target, have = np.array(fractions) * len(idx), np.zeros(3)
        where = np.empty(len(sizes), int)
        for g in order:
            where[g] = np.argmax((target - have) / target)
            have[where[g]] += sizes[g]
        out[idx] = names[where[groups]]
    return out
