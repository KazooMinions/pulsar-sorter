"""Compare three models on held-out HTRU1: a simple baseline, a small network, and
the forest the learning loop uses (trained with wrong-period copies)."""
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from pulsar_sorter import cnn, evaluate, features, htru1, learner, panels, split

out = Path("models")
out.mkdir(exist_ok=True)
images, y, names = htru1.load()
part = split.make_split(images, y)
x = panels.normalise(panels.from_htru1(images))
f = features.extract(x)
tr, va, te = (part == k for k in ("train", "val", "test"))
np.savez_compressed("data/htru1_ready.npz", x=x.astype(np.float16), f=f, y=y, part=part, names=names)
for k in ("train", "val", "test"):
    print(f"{k:5s} {y[part == k].sum():4d} pulsars  {(~y[part == k]).sum():5d} non-pulsars")

results = {}
t = time.time()
base = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, class_weight="balanced",
                                      random_state=0).fit(f[tr], y[tr])
pb = base.predict_proba(f)[:, 1]
results["baseline"] = evaluate.report(y[va], pb[va], y[te], pb[te])
print(f"baseline {time.time() - t:.0f}s")
t = time.time()
net = cnn.train(x[tr], y[tr])
pn = cnn.predict(net, x)
results["network"] = evaluate.report(y[va], pn[va], y[te], pn[te])
print(f"network {time.time() - t:.0f}s")
xh, yh = learner.with_wrong_harmonics(x[tr], y[tr])
ps = learner.score(learner.fit(features.extract(xh), yh), f)
results["sorter"] = evaluate.report(y[va], ps[va], y[te], ps[te])
with open(out / "baseline.pkl", "wb") as fh:
    pickle.dump(base, fh)
torch.save(net.cpu().state_dict(), out / "network.pt")
Path("results").mkdir(exist_ok=True)
Path("results/holdout.json").write_text(json.dumps(results, indent=1))
for k, r in results.items():
    print(k, {a: (tuple(round(v, 4) for v in b.values()) if isinstance(b, dict) else round(b, 4)) for a, b in r.items()})
