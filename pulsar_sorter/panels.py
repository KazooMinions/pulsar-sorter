"""Turn a prepfold plot image into the two small panels the models read.

Both HTRU1 and prepfold plots contain frequency-vs-phase and time-vs-phase
panels, so those two are the common language between the training data and your
own plots. Panels are stored as float arrays of shape (2, 32, 32):
    [0] frequency (rows) vs phase (columns)
    [1] time (rows) vs phase (columns)
with bright = strong signal, covering one turn of phase.
"""
import numpy as np
from PIL import Image

SIZE = 32

# Panel boxes as fractions of the image (left, top, right, bottom), measured on
# a standard 725 x 543 prepfold plot. Edges are then snapped to the drawn frame.
# The phase axis shows two turns; the time panel's right edge is shared with the
# chi-squared curve, so it has no solid line and is not snapped.
TIME_BOX = (34 / 725, 157 / 543, 189 / 725, 493 / 543)
FREQ_BOX = (314 / 725, 157 / 543, 476 / 725, 373 / 543)


def _snap(dark, guess, axis, lo, hi, reach):
    """Move a guessed edge to the nearest solid drawn line, if there is one."""
    best, best_score = None, 0
    for pos in range(max(0, guess - reach), min(dark.shape[1 - axis], guess + reach + 1)):
        line = dark[lo:hi, pos] if axis == 0 else dark[pos, lo:hi]
        score = line.mean() - 0.02 * abs(pos - guess)
        if line.mean() > 0.8 and score > best_score:
            best, best_score = pos, score
    return best


def _crop(gray, box, snap_right):
    h, w = gray.shape
    dark = gray < 110
    left, top, right, bottom = (round(box[0] * w), round(box[1] * h),
                                round(box[2] * w), round(box[3] * h))
    reach = max(3, w // 60)
    found = [_snap(dark, left, 0, top + 5, bottom - 5, reach),
             _snap(dark, top, 1, left + 5, right - 5, reach),
             _snap(dark, right, 0, top + 5, bottom - 5, reach) if snap_right else right,
             _snap(dark, bottom, 1, left + 5, right - 5, reach)]
    if any(v is None for v in found):
        raise ValueError("this does not look like a standard prepfold plot "
                         "(could not find the panel frames)")
    left, top, right, bottom = found
    inner = gray[top + 2:bottom - 1, left + 2:right - 1]
    return inner[:, : inner.shape[1] // 2]  # first of the two turns


def from_prepfold(path):
    """Read a prepfold plot image and return a (2, 32, 32) float array."""
    img = Image.open(path)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    out = []
    for box, snap_right in ((FREQ_BOX, True), (TIME_BOX, False)):
        crop = 255 - _crop(gray, box, snap_right)  # prepfold draws strong as dark
        out.append(np.asarray(Image.fromarray(crop).resize((SIZE, SIZE), Image.BOX)))
    return np.stack(out)


def from_htru1(images):
    """Keep the two shared panels of HTRU1 images: (n, 3, 32, 32) -> (n, 2, 32, 32)."""
    return images[:, 1:3].astype(np.float32)


def normalise(x):
    """Remove each row's baseline and scale each panel to unit spread.

    Rows with no variation (missing frequency channels, blank padding) become 0.
    """
    x = np.asarray(x, dtype=np.float32)
    flat = x.std(-1, keepdims=True) < 1e-3
    x = np.where(flat, 0, x - np.median(x, -1, keepdims=True))
    x = x / (x.std((-2, -1), keepdims=True) + 1e-6)
    return np.clip(x, -6, 6).astype(np.float32)
