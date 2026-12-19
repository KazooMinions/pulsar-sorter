"""The model inside the learning loop, and how it chooses what to ask about.

A forest on the physical features is used rather than the network: on held-out
HTRU1 the two kinds of model score about the same, and this retrains in a second.
"""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from . import features, panels


def fit(f, y, weight=None, seed=0):
    return ExtraTreesClassifier(300, min_samples_leaf=2, class_weight="balanced_subsample",
                                n_jobs=4, random_state=seed).fit(f, y, sample_weight=weight)


def score(model, f):
    return model.predict_proba(f)[:, list(model.classes_).index(True)]


def choose(p, n, rng, explore=0.2):
    """Pick n items to label: mostly the least certain, plus a few at random.

    The random ones matter: they can reveal mistakes the model is sure about.
    """
    n = min(n, len(p))
    k = int(round(n * (1 - explore)))
    picked = np.argsort(np.abs(p - 0.5), kind="stable")[:k]
    rest = np.setdiff1d(np.arange(len(p)), picked)
    return np.concatenate([picked, rng.choice(rest, n - k, replace=False)])


def with_wrong_harmonics(x, y, copies=(2, 3), keep_neg=0.15, seed=0):
    """Add copies of candidates as they look when folded at a wrong period.

    Both classes get the copies, so several peaks alone do not mean 'pulsar'.
    """
    rng = np.random.default_rng(seed)
    use = y | (rng.random(len(y)) < keep_neg)
    xs, ys = [x], [y]
    for k in copies:
        tiled = np.tile(x[use], (1, 1, 1, k))
        xs.append(panels.normalise(tiled.reshape(*tiled.shape[:3], 32, k).mean(-1)))
        ys.append(y[use])
    return np.concatenate(xs), np.concatenate(ys)


def featurise(x):
    return features.extract(panels.normalise(x))
