import pickle

import numpy as np
import pytest
from fractions import Fraction
from PIL import Image, ImageDraw

from pulsar_sorter import catalogue, features, header, htru1, learner, panels, split

B0942 = catalogue.Pulsar("B0942-13", 146.1204, -13.9114, 0.5702641727555902, 12.497)


def draw_plot(path, pulses, size=(725, 543)):
    """A stand-in for a prepfold plot: two framed panels with dark vertical pulses."""
    img = Image.new("L", (725, 543), 255)
    rng = np.random.default_rng(0)
    for (l, t, r, b), solid in (((314, 157, 476, 373), True), ((34, 157, 189, 493), False)):
        a = rng.normal(190, 15, (b - t, r - l))
        for turn in (0, 1):
            for ph in pulses:
                c = int((turn + ph) * (r - l) / 2)
                a[:, c:c + 4] -= 90
        img.paste(Image.fromarray(a.clip(120, 255).astype("uint8")), (l, t))
        ImageDraw.Draw(img).rectangle((l, t, r, b), outline=0)
    img.resize(size).convert("RGBA").save(path)


def test_harmonic_of_real_example():
    m = catalogue.check([B0942], 146.4011, -13.6841, 0.3421624, 12.588)[0]
    assert m.fold == Fraction(3, 5) and m.verdict == "known, wrong period"


def test_wrong_dm_or_period_is_not_called_known():
    assert catalogue.check([B0942], 146.4, -13.68, 0.3421624, 80.0)[0].verdict == "nearby"
    assert catalogue.check([B0942], 146.4, -13.68, 0.3333, 12.5)[0].verdict == "nearby"
    assert catalogue.check([B0942], 150.0, -13.68, 0.5702, 12.5) == []


def test_negative_declination_near_zero():
    assert catalogue.angle("-00:30:00") == -0.5


def test_header_parsing_repairs_misread_digits():
    got = header.parse("RAJ2000 = 09:45:36.2630\nDECJ2000 • -13:41:02.6700\n"
                       "Dispersion Measure (DM) = 12.5BB\nPtopo (ms) = 342.1767(25)", "Pbary (ms) = 342.1624(25)")
    assert got == {"kind": "prepfold", "ra": "09:45:36.2630", "dec": "-13:41:02.6700",
                   "period": pytest.approx(0.3421624), "dm": 12.588}


def test_garbled_equals_sign_still_gives_position():
    got = header.parse("RAJ2000¿Ạạ&¿$09:45:36.2630\nDECJ2000ạẠạ$ -13:41:02.6700")
    assert (got["ra"], got["dec"]) == ("09:45:36.2630", "-13:41:02.6700")


def test_position_on_the_next_line_but_never_from_another_field():
    got = header.parse("Single pulse results\nRA (J2000):\n16:11:46.5414\nDEC (J2000):\n-13:41:47.2532")
    assert (got["ra"], got["dec"]) == ("16:11:46.5414", "-13:41:47.2532")
    assert header.parse("RAJ2000 = ??\nDECJ2000 = -13:41:02")["ra"] is None


def test_disagreeing_reads_are_reported_not_guessed():
    a = header.parse("RAJ2000 = 09:45:36\nDECJ2000 = -13:41:02")
    b = header.parse("DECJ2000 = 13:41:02")
    got = header.merge([a, b])
    assert got["ra"] == "09:45:36" and got["dec"] is None and got["unsure"] == ["dec"]


@pytest.mark.parametrize("size", [(725, 543), (1450, 1086)])
def test_panels_find_pulses(tmp_path, size):
    draw_plot(tmp_path / "a.png", [0.25, 0.75], size)
    prof = panels.normalise(panels.from_prepfold(tmp_path / "a.png")).mean(1)
    for p in prof:
        top = np.sort(np.argsort(p)[-2:])
        assert abs(top[0] - 8) <= 2 and abs(top[1] - 24) <= 2


def test_non_plot_is_rejected(tmp_path):
    Image.new("L", (725, 543), 255).save(tmp_path / "blank.png")
    with pytest.raises(ValueError):
        panels.from_prepfold(tmp_path / "blank.png")


def test_blank_rows_do_not_break_features():
    x = np.random.default_rng(0).normal(size=(3, 2, 32, 32)).astype("f4")
    x[0, 0, :4] = 0
    x[1] = 0
    assert np.isfinite(features.extract(panels.normalise(x))).all()


def test_chooser_returns_distinct_items_and_handles_small_pools():
    rng = np.random.default_rng(0)
    for n in (1, 3, 100):
        got = learner.choose(rng.random(n), 20, rng)
        assert len(got) == len(set(got)) == min(20, n)


def test_lookalikes_stay_on_one_side():
    rng = np.random.default_rng(0)
    base = rng.integers(30, 220, (40, 3, 32, 32), dtype=np.uint8)
    images = np.concatenate([base, np.roll(base, 5, axis=3)])
    images[40:, 0] = base[:, 0]
    part = split.make_split(images, np.ones(80, bool))
    assert (part[:40] == part[40:]).all()


def test_pickles_cannot_run_code(tmp_path):
    class Evil:
        def __reduce__(self):
            return (print, ("ran",))
    (tmp_path / "x").write_bytes(pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError):
        htru1.read_batch(tmp_path / "x")
