"""Does the machine learn faster when it chooses what to ask?

Three ways to grow from the same 200 labels, scored on the same untouched test set:
  asks      a person labels what the model is least sure about (plus 20% random)
  random    a person labels random candidates
  itself    nobody labels; the model trains on its own most confident guesses
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from pulsar_sorter import learner

START, STEP, ROUNDS, SEEDS = 200, 50, 12, 10
d = np.load("data/htru1_ready.npz")
f, y, part = d["f"], d["y"], d["part"]
pool, test = np.flatnonzero(part == "train"), np.flatnonzero(part == "test")
fp, yp, ft, yt = f[pool], y[pool], f[test], y[test]
curves = {k: [] for k in ("asks", "random", "itself")}
found = {k: [] for k in curves}
for seed in range(SEEDS):
    rng0 = np.random.default_rng(seed)
    while True:
        start = rng0.choice(len(pool), START, replace=False)
        if yp[start].sum() >= 2:
            break
    for how in curves:
        rng = np.random.default_rng(1000 + seed)
        have, labels, ap = start.copy(), yp[start].copy(), []
        for r in range(ROUNDS + 1):
            m = learner.fit(fp[have], labels, seed=seed)
            ap.append(average_precision_score(yt, learner.score(m, ft)))
            if r == ROUNDS:
                break
            rest = np.setdiff1d(np.arange(len(pool)), have)
            p = learner.score(m, fp[rest])
            if how == "asks":
                new = learner.choose(p, STEP, rng)
                lab = yp[rest[new]]
            elif how == "random":
                new = rng.choice(len(rest), STEP, replace=False)
                lab = yp[rest[new]]
            else:
                o = np.argsort(p)
                new = np.r_[o[-STEP // 5:], o[: STEP - STEP // 5]]
                lab = np.r_[np.ones(STEP // 5, bool), np.zeros(STEP - STEP // 5, bool)]
            have, labels = np.r_[have, rest[new]], np.r_[labels, lab]
        curves[how].append(ap)
        found[how].append(int(yp[have].sum()))
    print(seed, {k: round(v[-1][-1], 3) for k, v in curves.items()}, flush=True)
full = average_precision_score(yt, learner.score(learner.fit(fp, yp), ft))
out = {"start": START, "step": STEP, "rounds": ROUNDS, "seeds": SEEDS, "pool": len(pool),
       "all_labels_ap": full, "curves": curves, "pulsars_in_labels": found}
Path("results/learning.json").write_text(json.dumps(out))
for k, v in curves.items():
    v = np.array(v)
    print(k, "mean AP by round", v.mean(0).round(3), "sd at end", v[:, -1].std(ddof=1).round(3),
          "pulsars in labels", np.mean(found[k]))
print("all", len(pool), "labels:", round(full, 4))
a, b = np.array(curves["asks"])[:, -1], np.array(curves["random"])[:, -1]
print("asks beats random in", int((a > b).sum()), "of", SEEDS, "runs")
