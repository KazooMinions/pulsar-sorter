"""Pulsar sorter: sort plots, answer its questions, let it learn.

  python sorter.py sort PLOTS...     score plots and check them against known pulsars
  python sorter.py review            label the plots it is least sure about
  python sorter.py learn             retrain with your labels; kept only if not worse
  python sorter.py known --ra 09:45:36 --dec=-13:41:02 --period-ms 342.16 --dm 12.6
"""
import argparse
import hashlib
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from pulsar_sorter import catalogue, evaluate, features, header, learner, panels

MODEL, MINE = Path("models/sorter.pkl"), Path("mine")
STORE = MINE / "plots.json"
MY_WEIGHT = 10  # one of your labels counts as this many HTRU1 ones (a guess, not tuned)
SLACK = 0.005   # how much worse on HTRU1 a new version may be and still be kept


def load_store():
    return json.loads(STORE.read_text()) if STORE.exists() else {}


def save_store(s):
    MINE.mkdir(exist_ok=True)
    tmp = STORE.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1))
    tmp.replace(STORE)


def load_model():
    if not MODEL.exists():
        sys.exit("No model yet. Run: python sorter.py learn")
    return pickle.loads(MODEL.read_bytes())


def my_panels(store, keys):
    return np.array([store[k]["panels"] for k in keys], dtype=np.float32).reshape(-1, 2, 32, 32)


def held_back(entry, key):
    """One source in five is kept for checking, never for training.

    Plots from the same position stay together, so repeats cannot leak across.
    """
    info = entry["header"]
    where = f"{info['ra'][:5]} {info['dec'][:6]}" if info.get("ra") and info.get("dec") else key
    return int(hashlib.sha256(where.encode()).hexdigest(), 16) % 5 == 0


def describe(m):
    text = f"{m.pulsar.name}, {m.separation * 60:.0f}' away"
    if m.verdict == "known, wrong period":
        return f"KNOWN {text}, folded at {m.fold} of its true period ({m.pulsar.period * 1000:.2f} ms)"
    if m.verdict == "known":
        return f"KNOWN {text}"
    if m.verdict == "possible":
        return f"possibly {text} (period fits, no DM to compare)"
    return f"near {text}, " + (f"DM {m.pulsar.dm:g}" if m.pulsar.dm is not None else "DM not listed")


def cmd_sort(args):
    model, store = load_model(), load_store()
    cat = catalogue.load() if Path("data/psrcat.db").exists() else None
    files = []
    for p in map(Path, args.plots):
        files += sorted(q for q in p.rglob("*") if q.suffix.lower() in (".png", ".jpg", ".jpeg")) \
            if p.is_dir() else [p]
    rows = []
    for path in files:
        key = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        info = header.read(path) if header.available() else {"kind": "prepfold"}
        entry = {"path": str(path.resolve()), "header": info, "label": store.get(key, {}).get("label")}
        score = None
        if info["kind"] == "prepfold":
            try:
                entry["panels"] = panels.from_prepfold(path).round(1).ravel().tolist()
            except ValueError as err:
                print(f"skipped {path.name}: {err}")
                continue
            x = panels.normalise(np.array(entry["panels"]).reshape(1, 2, 32, 32))
            score = float(learner.score(model["forest"], features.extract(x))[0])
        store[key] = entry
        found = catalogue.check(cat, catalogue.angle(info["ra"], True), catalogue.angle(info["dec"]),
                                info.get("period"), info.get("dm")) \
            if cat and info.get("ra") and info.get("dec") else []
        rows.append((score, path, info, found))
    save_store(store)
    for score, path, info, found in sorted(rows, key=lambda r: -1 if r[0] is None else -r[0]):
        if score is None:
            print(f"\n{path.name}\n  single-pulse plot: not scored, catalogue check only")
        else:
            print(f"\n{path.name}\n  {'LOOK' if score >= model['cut'] else 'junk'}  "
                  f"score {score:.2f} (cut {model['cut']:.2f})")
        period = f"{info['period'] * 1000:.4f} ms" if info.get("period") else "-"
        print(f"  read: period {period}, DM {info.get('dm') or '-'}, "
              f"position {info.get('ra') or '-'} {info.get('dec') or '-'}")
        if info.get("unsure"):
            print(f"  two reads disagreed on: {', '.join(info['unsure'])} (check by eye, then use 'known')")
        if found:
            print("  " + describe(found[0]))
        elif cat and info.get("ra") and info.get("dec"):
            print("  no known pulsar within 1 degree")
        else:
            print("  not checked against known pulsars (no position or no catalogue)")


def cmd_review(args):
    model, store = load_model(), load_store()
    keys = [k for k, e in store.items() if e["label"] is None and "panels" in e]
    if not keys:
        sys.exit("Nothing to review. Add plots with: python sorter.py sort FOLDER")
    p = learner.score(model["forest"], features.extract(panels.normalise(my_panels(store, keys))))
    picks = learner.choose(p, args.count, np.random.default_rng())
    for i in picks:
        e = store[keys[i]]
        print(f"\n{Path(e['path']).name}")  # the score is hidden so it cannot sway you
        if not args.no_open:
            subprocess.run(["open", e["path"]], check=False)
        while True:
            a = input("  [p]ulsar, [n]ot a pulsar, [s]kip, [q]uit: ").strip().lower()[:1]
            if a in ("p", "n", "s", "q"):
                break
        if a == "q":
            break
        if a in "pn":
            e["label"] = a == "p"
            save_store(store)
            print(f"  the model had said {p[i]:.2f}")
    print(f"\n{sum(e['label'] is not None for e in store.values())} labelled in total. "
          "Next: python sorter.py learn")


def cmd_learn(args):
    d = np.load("data/htru1_ready.npz")
    x, y, part = d["x"].astype(np.float32), d["y"], d["part"]
    tr, va = part == "train", part == "val"
    store = load_store()
    keys = [k for k, e in store.items() if e["label"] is not None and "panels" in e]
    keep = np.array([held_back(store[k], k) for k in keys], dtype=bool)
    xm = panels.normalise(my_panels(store, keys))
    ym = np.array([store[k]["label"] for k in keys], dtype=bool)
    xh, yh = learner.with_wrong_harmonics(x[tr], y[tr])
    f = np.concatenate([features.extract(xh), features.extract(xm[~keep])])
    labels = np.concatenate([yh, ym[~keep]])
    weight = np.r_[np.ones(len(yh)), np.full((~keep).sum(), MY_WEIGHT)]
    forest = learner.fit(f, labels, weight)

    def check(m):
        pv = learner.score(m, d["f"][va])
        mine = None
        if keep.any():
            mine = float(((learner.score(m, features.extract(xm[keep])) - ym[keep]) ** 2).mean())
        return pv, float(average_precision_score(y[va], pv)), mine
    pv, htru, mine = check(forest)
    version = 1
    if MODEL.exists():
        old = load_model()
        _, old_htru, old_mine = check(old["forest"])
        print(f"HTRU1 check:    old {old_htru:.4f}  new {htru:.4f}  (higher is better)")
        if mine is not None:
            print(f"your held-back: old {old_mine:.4f}  new {mine:.4f}  (error, lower is better)")
        if htru < old_htru - SLACK or (mine is not None and mine > old_mine):
            print("New version is worse, so the old one stays.")
            return
        version = old["version"] + 1
    cut = float(evaluate.threshold_for_recall(y[va], pv, 0.98))
    MODEL.parent.mkdir(exist_ok=True)
    MODEL.write_bytes(pickle.dumps({"forest": forest, "cut": cut, "version": version,
                                    "my_labels": int((~keep).sum())}))
    print(f"Saved version {version}: {int((~keep).sum())} of your labels used, {int(keep.sum())} held back.")


def cmd_known(args):
    found = catalogue.check(catalogue.load(), catalogue.angle(args.ra, True), catalogue.angle(args.dec),
                            args.period_ms and args.period_ms / 1000, args.dm)
    print("\n".join(describe(m) + ("; DM agrees" if m.dm_agrees else "") for m in found)
          or "no known pulsar within 1 degree")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sort"); s.add_argument("plots", nargs="+"); s.set_defaults(run=cmd_sort)
    s = sub.add_parser("review"); s.add_argument("--count", type=int, default=20)
    s.add_argument("--no-open", action="store_true"); s.set_defaults(run=cmd_review)
    s = sub.add_parser("learn"); s.set_defaults(run=cmd_learn)
    s = sub.add_parser("known"); s.add_argument("--ra", required=True); s.add_argument("--dec", required=True)
    s.add_argument("--period-ms", type=float); s.add_argument("--dm", type=float); s.set_defaults(run=cmd_known)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
