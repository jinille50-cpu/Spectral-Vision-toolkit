import dataclasses
import math
from pathlib import Path

import pytest

from optics.models import load_profile
from optics.spectral import compute_spectral, nm_to_shift, shift_to_nm

ROOT = Path(__file__).resolve().parents[1]
PROF = load_profile(ROOT / "profiles" / "system1_532_kymera193i_ixon888.json")


def test_shift_conversion_roundtrip():
    lam = shift_to_nm(532, 1000)
    assert float(lam) == pytest.approx(1e7 / (1e7 / 532 - 1000))
    assert float(nm_to_shift(532, lam)) == pytest.approx(1000)


def test_center_and_range():
    r = compute_spectral(532, PROF.spectrometer, PROF.detector)
    assert r.center_nm == pytest.approx(float(shift_to_nm(532, PROF.spectrometer.center_shift_cm)))
    lo, hi = r.range_shift_cm
    assert lo < PROF.spectrometer.center_shift_cm < hi
    # 범위 ≈ 픽셀당 간격 × (픽셀 수 − 1)
    assert hi - lo == pytest.approx(r.cm_per_pixel_mean * 1023)


def test_dispersion_littrow():
    # δ=0: dλ/dx = d·cosβ/(m·f), sinβ = mλ/(2d)
    r = compute_spectral(532, PROF.spectrometer, PROF.detector)
    d = 1e6 / 1200
    beta = math.asin(r.center_nm / (2 * d))
    assert r.dispersion_nm_per_mm == pytest.approx(d * math.cos(beta) / 193)
    assert r.cm_per_pixel_center == pytest.approx(r.dispersion_nm_per_mm * 0.013 * 1e7 / r.center_nm ** 2)


def test_resolution_slit_vs_pixel():
    r = compute_spectral(532, PROF.spectrometer, PROF.detector)   # 슬릿 50 µm > 2×13 µm
    assert r.resolution_limit == "슬릿"
    assert r.resolution_cm == pytest.approx(r.cm_per_pixel_center * 50 / 13)
    narrow = dataclasses.replace(PROF.spectrometer, slit_width_um=10)
    r2 = compute_spectral(532, narrow, PROF.detector)
    assert r2.resolution_limit == "픽셀"
    assert r2.resolution_cm == pytest.approx(r2.cm_per_pixel_center * 2)


def test_grating_no_solution():
    bad = dataclasses.replace(PROF.spectrometer, grating_lines_per_mm=4000)
    with pytest.raises(ValueError):
        compute_spectral(532, bad, PROF.detector)
