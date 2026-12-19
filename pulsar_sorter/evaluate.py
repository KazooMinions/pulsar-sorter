"""Scores that matter when real pulsars are rare."""
import numpy as np
from sklearn.metrics import average_precision_score


def threshold_for_recall(y, p, recall):
    """Highest score cut that still keeps this fraction of pulsars."""
    s = np.sort(p[y])
    return s[int(np.floor((1 - recall) * len(s)))]


def report(y_val, p_val, y, p, recall=0.98, boots=500, seed=0):
    """Choose the cut on validation data, then measure it once on test data."""
    cut = threshold_for_recall(y_val, p_val, recall)

    def stats(i):
        yy, pp = y[i], p[i]
        hit = pp >= cut
        return [average_precision_score(yy, pp), hit[yy].mean(), hit[~yy].mean()]
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    b = np.array([stats(np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
                  for _ in range(boots)])
    lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    mid = stats(np.arange(len(y)))
    keys = ["average_precision", "recall", "false_positive_rate"]
    out = {k: {"value": float(m), "low": float(l), "high": float(h)}
           for k, m, l, h in zip(keys, mid, lo, hi)}
    out.update(cut=float(cut), pulsars=int(y.sum()), missed=int((p[y] < cut).sum()),
               non_pulsars=int((~y).sum()), false_alarms=int((p[~y] >= cut).sum()))
    return out
