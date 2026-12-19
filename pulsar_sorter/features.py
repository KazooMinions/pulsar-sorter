"""A few physically motivated numbers per candidate, for the simple baseline."""
import numpy as np

PER_PANEL = ["peak", "skew", "kurtosis", "width", "spread", "row_match", "rows_lit", "worst_third"]
NAMES = [f"{p}_{n}" for p in ("freq", "time") for n in PER_PANEL] + ["profile_agreement"]


def _unit(a):
    a = a - a.mean(-1, keepdims=True)
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-6)


def extract(x):
    """x: normalised panels (n, 2, 32, 32) -> (n, 17) features."""
    cols, profiles = [], []
    for p in range(2):
        rows = x[:, p]
        prof = rows.mean(1)
        profiles.append(prof)
        z = (prof - prof.mean(1, keepdims=True)) / (prof.std(1, keepdims=True) + 1e-6)
        noise = np.median(np.abs(prof - np.median(prof, 1, keepdims=True)), 1) + 1e-3
        match = (_unit(rows) * _unit(prof)[:, None]).sum(-1)
        # Signal strength in the top, middle and bottom third: a real pulsar is
        # usually on throughout, a burst of interference often is not.
        on = z > 1.5
        thirds = np.stack([
            (rows[:, a:b].mean(1) * on).sum(1) / (on.sum(1) + 1e-6)
            for a, b in ((0, 11), (11, 22), (22, 32))], 1)
        cols += [(prof.max(1) - np.median(prof, 1)) / noise, (z ** 3).mean(1),
                 (z ** 4).mean(1), (z > z.max(1, keepdims=True) / 2).mean(1),
                 prof.std(1), match.mean(1), (match > 0.3).mean(1), thirds.min(1)]
    cols.append((_unit(profiles[0]) * _unit(profiles[1])).sum(1))
    return np.stack(cols, 1).astype(np.float32)
