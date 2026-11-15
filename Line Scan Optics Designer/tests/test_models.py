import json
from pathlib import Path

import pytest

from optics.models import (Detector, Filter, Lens, LensCatalog, Profile, Spectrometer,
                           load_catalog, load_profile)

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "profiles" / "system1_532_kymera193i_ixon888.json"
CATALOG = ROOT / "profiles" / "lens_catalog.json"


def test_load_profile_and_catalog():
    cat = load_catalog(CATALOG)
    p = load_profile(PROFILE, cat)
    assert p.laser.wavelength_nm == 532
    assert p.spectrometer.f_number == 3.6
    assert p.detector.pixels_spatial == 1024
    assert p.detector.sensor_spatial_mm == pytest.approx(13.312)
    assert len(p.collection.lenses) == 4
    assert {"AC508-075-A", "AC508-100-A", "AC508-150-A"} <= set(cat.lenses)


def test_catalog_add_remove_save(tmp_path):
    cat = load_catalog(CATALOG)
    cat.add(Lens(id="TEST-200", f_mm=200, diameter_mm=50.8, ravg=0.005))
    with pytest.raises(ValueError):
        cat.add(Lens(id="TEST-200", f_mm=200, diameter_mm=50.8))
    out = tmp_path / "cat.json"
    cat.save(out)
    cat2 = load_catalog(out)
    assert cat2.get("TEST-200").f_mm == 200
    assert "_note" in json.loads(out.read_text(encoding="utf-8"))
    cat2.remove("TEST-200")
    with pytest.raises(KeyError):
        cat2.get("TEST-200")


def test_profile_rejects_unknown_lens():
    cat = LensCatalog([Lens(id="A", f_mm=100, diameter_mm=50.8)])
    d = json.loads(PROFILE.read_text(encoding="utf-8"))
    with pytest.raises(ValueError):
        Profile.from_dict(d).check_lenses(cat)


@pytest.mark.parametrize("bad", [
    ("laser", "wavelength_nm", -1),
    ("laser", "power_w", 0),
    ("spectrometer", "f_number", "3.6"),
    ("spectrometer", "order", 0),
    ("detector", "pixels_spatial", 10.5),
    ("detector", "binning_options", [0]),
    ("sample", "area_mm", [50]),
    ("collection", "gaps_mm", [10, 20]),
    ("laser", "unknown_key", 1),
    ("detector", "readout_s", 0),
    ("scan", "exposure_mode", "fast"),
    ("scan", "line_overhead_s", -1),
    ("scan", "reference_binning", 2.5),
])
def test_profile_validation(bad):
    d = json.loads(PROFILE.read_text(encoding="utf-8"))
    sec, key, val = bad
    d[sec][key] = val
    with pytest.raises(ValueError):
        Profile.from_dict(d)


def test_profile_without_scan_section():
    # "scan"이 없는 프로필도 읽힘 (기본값: 노출 모름, 스텝 = 픽셀, 오버헤드 0)
    d = json.loads(PROFILE.read_text(encoding="utf-8"))
    del d["scan"]
    p = Profile.from_dict(d)
    assert p.scan.exposure_s is None and p.scan.step_um is None and p.scan.line_overhead_s == 0


def test_profile_rejects_unknown_reference_lens():
    d = json.loads(PROFILE.read_text(encoding="utf-8"))
    d["scan"]["reference_lenses"] = ["NO-SUCH-LENS"]
    with pytest.raises(ValueError):
        Profile.from_dict(d).check_lenses(load_catalog(CATALOG))


def test_filter_and_lens_validation():
    with pytest.raises(ValueError):
        Filter("x", 1.5)
    with pytest.raises(ValueError):
        Lens(id="x", f_mm=-50, diameter_mm=25.4)
    with pytest.raises(ValueError):
        Lens(id="x", f_mm=50, diameter_mm=25.4, ravg=1.2)
    with pytest.raises(ValueError):
        Detector(pixels_spectral=10, pixels_spatial=10, pixel_um=13, binning_options=[20])
    with pytest.raises(ValueError):
        Spectrometer(f_number=3.6, focal_length_mm=193, grating_lines_per_mm=1200,
                     slit_width_um=50, deviation_deg=95)


def test_measured_illumination_inputs():
    """익스팬더 렌즈 지름·레이저–갈바노 거리: 실측값 입력 칸 (null 허용, B-012)"""
    d = json.loads(PROFILE.read_text(encoding="utf-8"))
    p = Profile.from_dict(d)
    assert p.illumination.expander_lens_diameters_mm is None and p.illumination.laser_to_galvo_mm is None
    d["illumination"]["expander_lens_diameters_mm"] = [[12.7, 25.4], [None, 25.4]]   # 한쪽만 알아도 됨
    d["illumination"]["laser_to_galvo_mm"] = 400.0
    il = Profile.from_dict(d).illumination
    assert il.expander_lens_diameters_mm[1] == [None, 25.4] and il.laser_to_galvo_mm == 400.0
    for key, bad in (("expander_lens_diameters_mm", [[12.7, 25.4]]),          # 배율은 2개인데 한 줄
                     ("expander_lens_diameters_mm", [[12.7, -1], None]),
                     ("expander_lens_diameters_mm", [12.7, 25.4]),
                     ("laser_to_galvo_mm", 0),
                     ("laser_to_galvo_mm", 100.0)):                           # 익스팬더 길이(100 mm) 이하
        d2 = json.loads(json.dumps(d))    # dict를 통째로 복사하는 간단한 방법
        d2["illumination"][key] = bad
        with pytest.raises(ValueError):
            Profile.from_dict(d2)
