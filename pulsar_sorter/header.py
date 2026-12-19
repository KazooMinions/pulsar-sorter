"""Read period, DM and position from the text at the top of a plot (macOS only).

Uses the text recogniser built into macOS through a small Swift helper. It can
misread characters, so callers should always show what was read.
"""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

SOURCE = Path(__file__).parent.parent / "tools" / "read_text.swift"
HELPER = SOURCE.parent.parent / "data" / "read_text"
NUM = r"([-+]?[\dBOolIłS][\dBOolIłS.]*)"
FIX = str.maketrans({"B": "8", "O": "0", "o": "0", "l": "1", "I": "1", "ł": "1", "S": "5"})


def available():
    return HELPER.exists() or shutil.which("swiftc") is not None


def _text(img):
    if not HELPER.exists():
        HELPER.parent.mkdir(exist_ok=True)
        subprocess.run(["swiftc", "-O", "-o", str(HELPER), str(SOURCE)], check=True, capture_output=True)
    with tempfile.NamedTemporaryFile(suffix=".png") as fh:
        img.resize((img.width * 4, img.height * 4), Image.BICUBIC).save(fh.name)
        run = subprocess.run([str(HELPER), fh.name], check=True, capture_output=True, text=True)
    return "\n".join(line.split("\t")[-1] for line in run.stdout.splitlines())


def _number(pattern, text):
    m = re.search(pattern, text)
    try:
        return float(m.group(1).translate(FIX)) if m else None
    except ValueError:
        return None


def _coordinate(name, text):
    # The recogniser sometimes garbles the "=" or puts the value on the next line,
    # so skip ahead to the digits, but never past another label.
    m = re.search(name + r"\s*\(?J?2000[^\n]*?(?:\n\W*?)?([-+−–]?\d\d:\d\d:\d\d(?:\.\d+)?)", text)
    return m and m.group(1).replace("−", "-").replace("–", "-")


def parse(text, right_column=""):
    """Pull the fields out of recognised text. Period is returned in seconds."""
    ms = r"\(ms\)\s*\W\s*" + NUM
    period = _number(ms, right_column) or _number(ms, text)  # right column = barycentric
    return {"kind": "single pulse" if "Single pulse" in text else "prepfold",
            "ra": _coordinate("RA", text), "dec": _coordinate("DEC", text),
            "period": period and period / 1000,
            "dm": _number(r"\(DM\)\s*\W\s*" + NUM, text)}


def merge(reads):
    """Combine several reads. If they disagree on a field, report it as unsure."""
    out, unsure = {}, []
    for key in ("ra", "dec", "period", "dm"):
        values = {r[key] for r in reads if r[key] is not None}
        out[key] = values.pop() if len(values) == 1 else None
        if values and out[key] is None:
            unsure.append(key)
    out["kind"] = "single pulse" if any(r["kind"] == "single pulse" for r in reads) else "prepfold"
    out["unsure"] = unsure
    return out


def read(path):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    bottom = int(0.29 * h)
    right = _text(img.crop((int(0.75 * w), 0, w, bottom)))
    return merge([parse(_text(img.crop((left, 0, w, bottom))), right) for left in (0, int(0.27 * w))])
