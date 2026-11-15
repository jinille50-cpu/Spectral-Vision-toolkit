from pathlib import Path

import pytest

from optics.collection import (compute_collection, compute_collection_from_profile, default_gaps,
                               stop_and_na, trace_layout, transmission, vignetting)
from optics.models import Filter, Lens, load_catalog, load_profile

ROOT = Path(__file__).resolve().parents[1]
CAT = load_catalog(ROOT / "profiles" / "lens_catalog.json")
PROF = load_profile(ROOT / "profiles" / "system1_532_kymera193i_ixon888.json", CAT)


def lenses(*fs):
    return [CAT.get(f"AC508-{f}-A") for f in fs]


def run(*fs, **kw):
    return compute_collection(lenses(*fs), PROF.spectrometer, PROF.detector, PROF.filters, 532, **kw)


# ---- SPEC 검증 기준 ----
def test_verify_75_150_100_100():
    r = run("075", "150", "100", "100")
    assert r.magnification == pytest.approx(2.0, rel=0.01)
    assert r.field_mm == pytest.approx(6.7, abs=0.1)
    assert r.field_limiter == "센서"


def test_verify_100_100_100_100():
    r = run("100", "100", "100", "100")
    assert r.magnification == pytest.approx(1.0, rel=1e-9)
    assert r.field_mm == pytest.approx(13.3, abs=0.1)


# ---- 개별 계산 ----
def test_default_gaps_4f():
    assert default_gaps([75, 150, 100, 100]) == [75, 225, 250, 200]


def test_4f_image_distance_and_length():
    r = run("100", "100", "100", "100")
    assert r.image_distance_mm == pytest.approx(100)
    assert r.total_length_mm == pytest.approx(800)


def test_pixel_size_binning():
    r = run("075", "150", "100", "100")
    assert r.pixel_on_sample_um[1] == pytest.approx(13 / r.magnification)
    assert r.pixel_on_sample_um[4] == pytest.approx(4 * 13 / r.magnification)


def test_na_and_f_match():
    # 75 mm 렌즈 지름 50.8: 렌즈만 NA = 25.4/74.9; 분광기 F3.6 → 시료 쪽 NA = M/(2·3.6)
    r = run("075", "150", "100", "100")
    assert r.na_lens_only == pytest.approx(25.4 / 74.9)
    assert r.na == pytest.approx(r.magnification / (2 * 3.6), rel=1e-6)
    assert r.stop_name == "분광기 동공"
    assert r.f_match == "넘침"
    # 슬릿 쪽 F수(렌즈만) = 1/(2·NA_lens/M)
    assert r.image_f_number_lens == pytest.approx(r.magnification / (2 * r.na_lens_only))


def test_underfill_when_lens_is_stop():
    # 1인치 렌즈로 바꾸면 렌즈가 조리개 → 격자 모자람
    small = [Lens(id=f"s{i}", f_mm=f, diameter_mm=12.7, ravg=0.005) for i, f in enumerate([100, 100, 100, 100])]
    r = compute_collection(small, PROF.spectrometer, PROF.detector, PROF.filters, 532)
    assert r.f_match == "모자람"
    assert r.stop_name.startswith("L")
    assert r.na == pytest.approx(6.35 / 100)


def test_slit_height_limits_field():
    import dataclasses
    spec = dataclasses.replace(PROF.spectrometer, slit_height_mm=5.0)  # 일부 필드만 바꾼 복사본
    r = compute_collection(lenses("100", "100", "100", "100"), spec, PROF.detector, PROF.filters, 532)
    assert r.field_limiter == "슬릿 높이"
    assert r.field_mm == pytest.approx(5.0)


def test_slit_projection_and_dof():
    r = run("075", "150", "100", "100")
    assert r.slit_width_on_sample_um == pytest.approx(50 / r.magnification)
    expect = 0.532 / r.na ** 2 + 13 / (r.magnification * r.na)
    assert r.depth_of_focus_um == pytest.approx(expect)


def test_transmission():
    ls = lenses("075", "150", "100", "100")
    t = transmission(ls, [Filter("a", 0.9), Filter("b", 0.8)])
    assert t == pytest.approx(0.995 ** 8 * 0.72)


def test_vignetting_center_and_monotonic():
    lay = trace_layout(lenses("100", "100", "100", "100"), default_gaps([100] * 4), PROF.spectrometer, 25.4)
    v = vignetting(lay, [0, 2, 4, 6])
    assert v[0] == pytest.approx(1.0)
    assert all(v[i] >= v[i + 1] for i in range(3))
    assert v[-1] < 1


def test_1inch_worse_than_2inch():
    r = run("075", "150", "100", "100")
    assert all(a <= b + 1e-9 for a, b in zip(r.vignetting_1in, r.vignetting_2in))


def test_relative_signal_formula():
    r = run("075", "150", "100", "100", illumination_efficiency=0.5)
    assert r.relative_signal == pytest.approx(r.na ** 2 * 0.5 * r.vignetting_mean * r.transmission)


def test_from_profile():
    r = compute_collection_from_profile(PROF, CAT)
    assert r.magnification == pytest.approx(2.0, rel=0.01)


def test_virtual_image_rejected():
    with pytest.raises(ValueError):
        trace_layout(lenses("100"), [50], PROF.spectrometer)  # 초점 안쪽 → 허상
