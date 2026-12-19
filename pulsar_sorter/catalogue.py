"""Is this candidate a pulsar we already know, perhaps folded at the wrong period?"""
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

MAX_SEPARATION = 1.0  # degrees; wider than the 350 MHz beam, since bright pulsars leak in
PERIOD_TOLERANCE = 1e-3
MAX_HARMONIC = 8


@dataclass
class Pulsar:
    name: str
    ra: float
    dec: float
    period: float | None
    dm: float | None


@dataclass
class Match:
    pulsar: Pulsar
    separation: float  # degrees
    fold: Fraction | None  # candidate period / true period
    dm_agrees: bool | None

    @property
    def verdict(self):
        if self.fold is None or self.dm_agrees is False:
            return "nearby"
        if self.dm_agrees is None:
            return "possible"
        return "known" if self.fold == 1 else "known, wrong period"


def angle(text, hours=False):
    parts = [float(p) for p in text.strip().lstrip("+-").split(":")]
    value = sum(p / 60 ** i for i, p in enumerate(parts)) * (15 if hours else 1)
    return -value if text.strip().startswith("-") else value


def _from_ecliptic(lon, lat):
    e, l, b = (math.radians(v) for v in (23.4392911, lon, lat))
    dec = math.asin(math.sin(b) * math.cos(e) + math.cos(b) * math.sin(e) * math.sin(l))
    ra = math.atan2(math.sin(l) * math.cos(e) - math.tan(b) * math.sin(e), math.cos(l))
    return math.degrees(ra) % 360, math.degrees(dec)


def load(path="data/psrcat.db"):
    pulsars, rec = [], {}
    for line in Path(path).read_text(errors="replace").splitlines() + ["@"]:
        if line.startswith("@"):
            if "RAJ" in rec and "DECJ" in rec:
                ra, dec = angle(rec["RAJ"], True), angle(rec["DECJ"])
            elif "ELONG" in rec and "ELAT" in rec:
                ra, dec = _from_ecliptic(float(rec["ELONG"]), float(rec["ELAT"]))
            else:
                rec = {}
                continue
            period = float(rec["P0"]) if "P0" in rec else 1 / float(rec["F0"]) if "F0" in rec else None
            name = rec.get("PSRB") or rec.get("PSRJ", "?")
            pulsars.append(Pulsar(name, ra, dec, period, float(rec["DM"]) if "DM" in rec else None))
            rec = {}
        elif line[:1] not in ("#", ""):
            f = line.split()
            if len(f) > 1:
                rec.setdefault(f[0], f[1])
    return pulsars


def separation(ra1, dec1, ra2, dec2):
    a, b, d = (math.radians(v) for v in (dec1, dec2, ra1 - ra2))
    h = math.sin((a - b) / 2) ** 2 + math.cos(a) * math.cos(b) * math.sin(d / 2) ** 2
    return math.degrees(2 * math.asin(min(1, math.sqrt(h))))


def harmonic(candidate, true):
    """Candidate period as a simple fraction of the true period, or None."""
    ratio = candidate / true
    options = {Fraction(n, m) for n in range(1, MAX_HARMONIC + 1) for m in range(1, MAX_HARMONIC + 1)}
    best = min(options, key=lambda q: abs(ratio / float(q) - 1))
    return best if abs(ratio / float(best) - 1) < PERIOD_TOLERANCE else None


def check(pulsars, ra, dec, period=None, dm=None):
    """Known pulsars near a position, best explanation first. period is in seconds."""
    out = []
    for p in pulsars:
        sep = separation(ra, dec, p.ra, p.dec)
        if sep > MAX_SEPARATION:
            continue
        fold = harmonic(period, p.period) if period and p.period else None
        agrees = None if dm is None or p.dm is None else abs(dm - p.dm) <= max(1.5, 0.05 * p.dm)
        out.append(Match(p, sep, fold, agrees))
    rank = {"known": 0, "known, wrong period": 1, "possible": 2, "nearby": 3}
    return sorted(out, key=lambda m: (rank[m.verdict], m.dm_agrees is not True, m.separation))
