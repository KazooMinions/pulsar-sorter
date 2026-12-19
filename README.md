# Pulsar sorter

Sorts pulsar candidate plots, asks a person about the ones it is unsure of, and
learns from the answers. It also checks whether a candidate is a pulsar we
already know, including one **folded at the wrong period**.

```
prepfold_0945-1341.png
  LOOK  score 0.74 (cut 0.16)
  read: period 342.1624 ms, DM 12.588, position 09:45:36.2630 -13:41:02.6700
  KNOWN B0942-13, 21' away, folded at 3/5 of its true period (570.26 ms)
```

## Can it just teach itself?

No, and that was the first experiment. Starting from the same 200 labelled plots:

![Learning curves](results/learning.png)

| How it grew from 200 to 800 examples | Average precision on unseen plots |
|---|---|
| A person labels what the model is least sure about | 0.940 → **0.974** |
| A person labels random plots | 0.940 → 0.953 |
| The model trains on its own confident guesses | 0.940 → 0.941 |
| *For reference: all 35,999 labels* | *0.978* |

Means of 10 runs. Asking beat random labelling in all 10. Average precision runs
from 0 to 1 and, unlike accuracy, is not flattered by 98% of plots being junk.

So the loop is: **sort → it asks → you answer → it retrains → the new version is
kept only if it is not worse**.

## Use it

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python get_data.py            # HTRU1 (183 MB) and the ATNF catalogue
python train.py               # prepares the data, compares models
python sorter.py learn        # builds version 1
```

Then, as often as you like:

```bash
python sorter.py sort plots/  # score a folder and check against known pulsars
python sorter.py review       # label what it is least sure about
python sorter.py learn        # retrain
```

## How it works

1. **Read the plot.** It finds the frequency-phase and time-phase panels of a
   PRESTO `prepfold` image and shrinks one turn of each to 32 x 32. HTRU1 has the
   same two panels, which is what lets it learn from HTRU1.
2. **Measure.** 17 numbers: how sharp the pulse is, whether it is there in every
   row, whether both panels agree.
3. **Score** with a forest of decision trees, trained partly on copies of plots as
   they would look folded at 2 or 3 times too long a period.
4. **Check the catalogue** for a known pulsar within 1 degree with a matching DM
   and a period related by a simple fraction (up to 8/8).

## Results on held-out HTRU1

239 pulsars and 11,761 non-pulsars. Each cut was set on separate validation data
to keep 98% of pulsars. Ranges are 95% bootstrap intervals.

| Model | Average precision | Pulsars missed | False alarms |
|---|---|---|---|
| 17 numbers + boosted trees | 0.966 (0.947–0.982) | 2 | 126 |
| Small neural network on the panels | 0.971 (0.953–0.985) | 0 | 188 |
| **17 numbers + forest + wrong-period copies (used)** | **0.980 (0.969–0.990)** | **1** | **116** |

The ranges overlap, so this does not show that one is truly better. The forest is
used because it does at least as well and retrains in seconds.

## What this does not show yet

- **It has been tried on one real prepfold plot.** The scores above are for HTRU1,
  a different telescope and survey. Expect worse on your own plots until you have
  labelled some.
- HTRU1 does not say which plots show the same pulsar. Lookalikes are kept on one
  side of the split, but some repeats probably still cross it, which would make
  the scores look slightly better than they are.
- The score ranks plots. It is not the probability of being a pulsar.
- Single-pulse plots are only checked against the catalogue, not scored.
- Reading the header text needs macOS with Xcode command line tools. Each header is
  read twice and disagreements are reported, but check the "read:" line. Elsewhere,
  use `python sorter.py known --ra ... --dec=... --period-ms ... --dm ...`.
- One of your labels counts as much as 10 from HTRU1. That number is a guess.

## Credit

- HTRU1 Batched Dataset: [Zenodo 3205409](https://zenodo.org/records/3205409), from
  Morello et al. 2014, [SPINN](https://arxiv.org/abs/1406.3627), and Keith et al. 2010,
  [the HTRU survey](https://arxiv.org/abs/1006.5744).
- [ATNF Pulsar Catalogue](https://www.atnf.csiro.au/research/pulsar/psrcat/), Manchester et al. 2005.
- [PRESTO](https://github.com/scottransom/presto), which makes the plots.
- Earlier work on the same problem: [PICS](https://arxiv.org/abs/1309.0776) reads these panels
  with neural networks, and [SGAN](https://arxiv.org/abs/2010.07457) learns from few labels.

No survey plots or downloaded data are included in this repository.

## Licence

The code is under the [MIT licence](LICENSE). The HTRU1 data and the ATNF catalogue
are downloaded separately and keep their own terms.
