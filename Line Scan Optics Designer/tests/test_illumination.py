import math
from dataclasses import replace
from pathlib import Path

import pytest

from optics.collection import compute_collection, compute_collection_from_profile
from optics.illumination import (clip_circle, clip_rect, compare_expanders, compute_illumination,
                                 compute_illumination_from_profile, fraction_within, full_width,
                                 check_galvo_angle, galvo_angle_limits, galvo_limits_by_setting,
                                 line_profile, q_lens, q_waist, required_galvo_scan, stepped_coverage,
                                 w_of_q)
from optics.models import Illumination, Laser, load_catalog, load_profile

ROOT = Path(__file__).resolve().parents[1]
CAT = load_catalog(ROOT / "profiles" / "lens_catalog.json")
PROF = load_profile(ROOT / "profiles" / "system1_532_kymera193i_ixon888.json", CAT)
CR = compute_collection_from_profile(PROF, CAT)          # 75-150-100-100


def illum(m=None, **kw):   # m=None → 프로필 기본 배율(3배)
    return compute_illumination_from_profile(PROF, CAT, CR, expander=m, **kw)


# ---- 프로필 값 (INBOX 반영) ----
def test_profile_inbox_values():
    assert PROF.laser.beam_diameter_mm == 1.0
    assert PROF.laser.divergence_mrad == 0.0
    assert PROF.illumination.galvo_mirror_mm == [18.0, 10.0]
    assert PROF.illumination.galvo_scan_deg is None      # 30°는 갈바노 스캔각이 아님 → 미정(null)
    assert PROF.illumination.cylindrical_diameter_mm == 25.4
    assert PROF.sample.max_intensity_w_cm2 is None
    # 계산 조건 확정(B-010): 익스팬더 -50 + 150 = 3배(기본), -50 + 100 = 2배, 쓸 만한 가운데 50%
    assert PROF.illumination.expander_magnifications == [3.0, 2.0]
    assert PROF.illumination.expander_lenses_mm == [[-50.0, 150.0], [-50.0, 100.0]]
    assert PROF.illumination.usable_level == 0.5


# ---- 프로필 기본(익스팬더 3배, 갈바노 정지) ----
def test_default_expander_3x():
    r = illum()
    assert r.expander == 3.0 and r.sweep_mm == 0 and r.galvo_optical_full_deg == 0
    assert r.line_length_mm == pytest.approx(4.49, abs=0.01)
    assert r.usable_length_mm == pytest.approx(2.65, abs=0.01)      # 50% 기준


def test_usable_level_setting():
    il = Illumination(expander_magnifications=[3.0], cylindrical_f_mm=50, usable_level="1/e")
    assert il.usable_level_value == pytest.approx(math.exp(-1))
    r = compute_illumination(PROF.laser, il, 74.9, 74.9, 6.65, 25.0, {}, expander=3.0)
    assert r.usable_length_mm == pytest.approx(3.18, abs=0.01)      # 1/e 기준
    with pytest.raises(ValueError):
        Illumination(usable_level=1.5)
    with pytest.raises(ValueError):
        Illumination(usable_level="1/e2")


# ---- 갈바노 각도 역계산 (고정값 없이, 목표 라인 길이 → 필요한 광학 전각) ----
def test_required_galvo_angle_for_target():
    r = illum(3.0)
    assert r.sweep_per_rad_mm == pytest.approx(74.9, rel=1e-6)     # 원통형 렌즈가 갈바노 바로 뒤 → B = f_s
    g = required_galvo_scan(r, 4.0)                                 # 쓸 만한 가운데 4 mm
    assert g["sweep_mm"] == pytest.approx(3.73, abs=0.01)
    assert g["optical_full_deg"] == pytest.approx(math.degrees(g["sweep_mm"] / 74.9))
    assert g["optical_full_deg"] == pytest.approx(2.85, abs=0.01)
    # 그 폭으로 훑으면 가운데 4 mm, 라인(1/e²) 약 6.3 mm (SPEC 기준: 라인 약 6, 가운데 약 4)
    r2 = illum(3.0, sweep_mm=g["sweep_mm"])
    assert r2.usable_length_mm == pytest.approx(4.0, abs=1e-3)
    assert r2.line_length_mm == pytest.approx(6.34, abs=0.01)
    assert r2.galvo_optical_full_deg == pytest.approx(g["optical_full_deg"])


def test_required_galvo_angle_default_target_is_field():
    r = illum(3.0)
    g = required_galvo_scan(r)
    assert g["target_mm"] == pytest.approx(CR.field_mm)
    assert g["optical_full_deg"] == pytest.approx(5.08, abs=0.01)
    assert illum(3.0, sweep_mm=g["sweep_mm"]).usable_length_mm == pytest.approx(CR.field_mm, abs=1e-3)
    # 정지 빔으로 이미 목표보다 길면 훑을 필요 없음
    assert required_galvo_scan(r, 1.0) == {"target_mm": 1.0, "sweep_mm": 0.0, "optical_full_deg": 0.0}


def test_galvo_scan_deg_gives_sweep():
    # 갈바노 각을 알게 되면: 훑기 폭 = B × 광학 전각
    il = Illumination(expander_magnifications=[3.0], cylindrical_f_mm=50, galvo_scan_deg=3.0)
    r = compute_illumination(PROF.laser, il, 74.9, 74.9, 6.65, 25.0, {}, expander=3.0)
    assert r.sweep_mm == pytest.approx(74.9 * math.radians(3.0))
    assert r.galvo_optical_full_deg == pytest.approx(3.0)


# ---- SPEC 검증 기준: 75-150-100-100 라인 약 6 mm, 쓸 만한 가운데 약 4 mm ----
def test_verify_line_75_150_100_100_expander4():
    # 라인 6 mm 는 원통형 렌즈 위치 빔 지름 4 mm (1 mm × 익스팬더 4배)에 해당
    r = illum(4.0)
    assert r.line_length_mm == pytest.approx(6.0, abs=0.1)
    assert r.usable_length_mm == pytest.approx(3.53, abs=0.05)    # 50% 기준
    assert full_width(r.points[-1].wx_mm, 0, math.exp(-1)) == pytest.approx(4.24, abs=0.05)  # 1/e 기준


def test_line_length_geometric():
    # 라인 길이(1/e² 전폭) = D·m·f_s/f_c
    for m in (1, 2, 4):
        assert illum(m).line_length_mm == pytest.approx(1.0 * m * 74.9 / 50, rel=1e-3)


def test_line_length_independent_of_cyl_position():
    il = Illumination(expander_magnifications=[1.0], cylindrical_f_mm=50, galvo_to_sample_lens_mm=200,
                      cyl_to_sample_lens_mm=60)
    r = compute_illumination(PROF.laser, il, 74.9, 74.9, 6.65, 25.0, {}, expander=2)
    assert r.line_length_mm == pytest.approx(2 * 74.9 / 50, rel=1e-3)


# ---- 가우시안 ABCD ----
def test_q_focus_matches_formula():
    lam, w = 532e-6, 2.0
    q = q_lens(q_waist(w, lam), 75.0) + 75.0
    assert w_of_q(q, lam) == pytest.approx(lam * 75 / (math.pi * w), rel=1e-4)


def test_line_width_matches_approx_and_slit_crossing():
    rows, m_cross = compare_expanders(PROF.laser, PROF.illumination, 74.9, 74.9, CR.field_mm,
                                      CR.slit_width_on_sample_um, CR.pixel_on_sample_um,
                                      magnifications=[1, 2, 3, 4])
    for r in rows:
        assert r.line_width_um == pytest.approx(r.line_width_approx_um, rel=1e-3)
    assert rows[0].line_width_um == pytest.approx(50.7, abs=0.1)
    assert m_cross == pytest.approx(2.03, abs=0.01)
    assert [r.narrower_than_slit for r in rows] == [False, False, True, True]


def test_m2_from_divergence():
    las = Laser(wavelength_nm=532, power_w=1, beam_diameter_mm=1.0, divergence_mrad=2.0)
    r = compute_illumination(las, PROF.illumination, 74.9, 74.9, 6.65, 25.0, {})
    # 회절 한계 반각 0.339 mrad, 입력 반각 1 mrad → M² ≈ 2.95, 폭도 그만큼 넓어짐
    assert r.m2 == pytest.approx(1e-3 / (532e-6 / (math.pi * 0.5)), rel=1e-6)
    assert r.line_width_um == pytest.approx(50.73 * r.m2, rel=1e-3)


# ---- 라인 방향 분포 ----
def test_profile_edge_and_fraction():
    r = illum(4.0)
    w = r.points[-1].wx_mm
    assert r.edge_to_center == pytest.approx(math.exp(-2 * (CR.field_mm / 2) ** 2 / w ** 2))
    assert r.fraction_in_field == pytest.approx(math.erf(math.sqrt(2) * CR.field_mm / 2 / w))


def test_triangle_sweep_flattens():
    w = 1.0
    assert float(line_profile(0, w, 4.0)) == pytest.approx(1.0)
    assert full_width(w, 4.0, 0.5) == pytest.approx(4.0, rel=0.01)   # 훑은 폭의 반값 지점 ≈ 끝
    # 숫자 적분과 erf 식이 같은지
    assert fraction_within(1.0, w, 1e-9) == pytest.approx(math.erf(math.sqrt(2)), rel=1e-4)
    assert illum(1.0, sweep_mm=4.0).peak_w_cm2 < illum(1.0).peak_w_cm2


# ---- 세기, 경고 ----
def test_intensity_and_no_warning_when_null():
    r = illum(4.0)
    wx, wy = r.points[-1].wx_mm, r.points[-1].wy_mm
    assert r.peak_w_cm2 == pytest.approx(2 * r.power_on_sample_w / (math.pi * wx * wy) * 100)
    assert r.over_limit is None


def test_over_limit_warning():
    rows, _ = compare_expanders(PROF.laser, PROF.illumination, 74.9, 74.9, 6.65, 25.0, {},
                                max_w_cm2=1000.0, magnifications=[1])
    assert rows[0].over_limit is True


# ---- 클리핑 ----
def test_clip_formulas():
    assert clip_circle(1.0, 1.0, 1.0) == pytest.approx(1 - math.exp(-2), abs=2e-3)
    assert clip_rect(1.0, 1.0, 100, 1.0) == pytest.approx(math.erf(math.sqrt(2)))
    assert clip_circle(1.0, 1.0, 1.0, 0.5) < clip_circle(1.0, 1.0, 1.0)


def test_galvo_clip_grows_with_beam():
    c = [illum(m).clip_galvo for m in (1, 4, 6)]
    assert c[0] == pytest.approx(1.0) and c[0] >= c[1] > c[2]


# ---- 스캔 빈틈, 4f ----
def test_scan_gap():
    assert stepped_coverage(10.0, 5.0) == pytest.approx(1.0, abs=1e-3)
    r = illum(1.0)
    assert r.scan_gap[1]["gap"] is False and r.scan_gap[8]["gap"] is True


def test_telecentric_condition():
    assert illum(1.0).telecentric_ok
    # 원통형 렌즈가 갈바노 바로 뒤: 시료 입사각 = 반각 × (1 − d/f_s)
    il = Illumination(cylindrical_f_mm=50, galvo_scan_deg=30, galvo_to_sample_lens_mm=100)
    r = compute_illumination(PROF.laser, il, 74.9, 74.9, 6.65, 25.0, {})
    assert not r.telecentric_ok
    assert r.telecentric_error_deg == pytest.approx(15 * (1 - 100 / 74.9))
    # 원통형 렌즈가 갈바노에서 f_c(50) 뒤: 스캔 광선이 렌즈 뒤 평행 → 시료에서 안 움직이고(B=0) 각만 생김
    il = Illumination(cylindrical_f_mm=50, galvo_scan_deg=30, galvo_to_sample_lens_mm=175,
                      cyl_to_sample_lens_mm=125)
    r = compute_illumination(PROF.laser, il, 74.9, 74.9, 6.65, 25.0, {})
    assert not r.telecentric_ok
    assert r.sweep_mm == pytest.approx(0.0, abs=1e-9)
    assert r.telecentric_error_deg == pytest.approx(15 * (-50 / 74.9))


def test_illumination_validation():
    with pytest.raises(ValueError):
        Illumination(galvo_mirror_mm=18.0)
    with pytest.raises(ValueError):
        Illumination(galvo_to_sample_lens_mm=50, cyl_to_sample_lens_mm=80)
    with pytest.raises(ValueError):
        Laser(wavelength_nm=532, power_w=1, divergence_mrad=-1)
    Laser(wavelength_nm=532, power_w=1, divergence_mrad=0)   # 0 허용
    # 익스팬더 렌즈 [f1, f2]는 배율과 맞아야 함
    Illumination(expander_magnifications=[3.0], expander_lenses_mm=[[-50.0, 150.0]])
    with pytest.raises(ValueError):
        Illumination(expander_magnifications=[3.0], expander_lenses_mm=[[-50.0, 100.0]])
    with pytest.raises(ValueError):
        Illumination(expander_magnifications=[3.0, 2.0], expander_lenses_mm=[[-50.0, 150.0]])


# ---- 갈바노 사양 (B-011): 반사율, 빔 지름·V/° 설정별 스캔각 제한 ----
def test_profile_galvo_spec():
    il = PROF.illumination
    assert il.galvo_scan_deg is None                     # 30°는 갈바노 값이 아님 → 그대로 null
    assert il.galvo_reflectance == 0.95
    assert (il.galvo_max_beam_mm, il.galvo_max_mech_deg, il.galvo_input_v) == (10.0, 20.0, 10.0)
    assert il.galvo_v_per_deg == 0.5 and il.galvo_v_per_deg_options == [1.0, 0.8, 0.5]
    assert il.galvo_beam_scan_limits == [[7.0, 40.0, 40.0], [8.0, 40.0, 32.0], [10.0, 40.0, 16.0]]


def test_galvo_reflectance_in_power():
    r = illum(3.0)
    assert r.galvo_reflectance == 0.95
    assert r.power_on_sample_w == pytest.approx(3.0 * 0.95 * r.clip_galvo_center * r.clip_cyl_center)
    # replace: dataclass를 복사하면서 일부 필드만 바꿈
    il = replace(PROF.illumination, galvo_reflectance=1.0)
    r1 = compute_illumination(PROF.laser, il, 74.9, 74.9, 6.65, 25.0, {}, expander=3.0)
    assert r.peak_w_cm2 == pytest.approx(0.95 * r1.peak_w_cm2)


def test_galvo_limits_by_beam_diameter():
    il = PROF.illumination                               # V/° 0.5 → 기계 ±20° = 광학 ±40°
    lim = galvo_angle_limits(il, 3.0)
    assert (lim["mech_half_deg"], lim["setting_optical_half_deg"]) == (20.0, 40.0)
    assert (lim["plus_deg"], lim["minus_deg"], lim["symmetric_full_deg"]) == (40.0, 40.0, 80.0)
    assert galvo_angle_limits(il, 7.0)["symmetric_full_deg"] == 80.0
    # 사이 값은 큰 쪽 빔 줄: 7.5 mm → 8 mm 줄(+40/-32)
    lim = galvo_angle_limits(il, 7.5)
    assert (lim["beam_row_mm"], lim["plus_deg"], lim["minus_deg"]) == (8.0, 40.0, 32.0)
    assert (lim["symmetric_full_deg"], lim["offset_full_deg"]) == (64.0, 72.0)
    lim = galvo_angle_limits(il, 9.0)                    # → 10 mm 줄(+40/-16)
    assert (lim["symmetric_full_deg"], lim["offset_full_deg"]) == (32.0, 56.0)
    assert not lim["beam_over_max"]
    assert galvo_angle_limits(il, 12.0)["beam_over_max"]   # 최대 빔 10 mm 초과
    assert galvo_angle_limits(Illumination(), 3.0) is None  # 사양 모르면 제한 없음


def test_galvo_limits_by_v_per_deg_setting():
    # 입력 ±10 V: 1.0 V/° → 기계 ±10° = 광학 ±20°, 0.8 → ±12.5° = ±25°, 0.5 → ±20° = ±40°
    by = galvo_limits_by_setting(PROF.illumination, 3.0)
    assert [by[v]["mech_half_deg"] for v in (1.0, 0.8, 0.5)] == pytest.approx([10.0, 12.5, 20.0])
    assert [by[v]["symmetric_full_deg"] for v in (1.0, 0.8, 0.5)] == pytest.approx([40.0, 50.0, 80.0])
    # 10 mm 빔에 1.0 V/°: + 쪽은 설정(20°), - 쪽은 빔(16°)이 제한
    lim = galvo_angle_limits(PROF.illumination, 10.0, 1.0)
    assert (lim["plus_deg"], lim["minus_deg"], lim["symmetric_full_deg"]) == (20.0, 16.0, 32.0)


def test_galvo_limit_uses_beam_after_expander():
    r = illum(3.0)
    assert r.galvo_beam_mm == pytest.approx(3.0)
    assert r.galvo_limits["symmetric_full_deg"] == 80.0 and r.galvo_over_limit is False
    assert illum(8.0).galvo_limits["beam_row_mm"] == 8.0
    r12 = illum(12.0)
    assert r12.galvo_limits["beam_over_max"] and any("최대 빔" in n for n in r12.notes)


def test_galvo_over_limit_warning():
    # 필요한 각(시야 채움 5.08°)은 제한 80° 안
    r = illum(3.0)
    g = required_galvo_scan(r)
    chk = check_galvo_angle(r, g["optical_full_deg"])
    assert chk["over_limit"] is False and chk["warning"] is None and chk["limit_full_deg"] == 80.0
    # 1.0 V/° 설정(전각 40°)에서 50°를 쓰면 경고
    il = replace(PROF.illumination, galvo_v_per_deg=1.0, galvo_scan_deg=50.0)
    r = compute_illumination(PROF.laser, il, 74.9, 74.9, 6.65, 25.0, {}, expander=3.0)
    assert r.galvo_over_limit is True and any("넘음" in n for n in r.notes)
    # 8 mm 빔(+40/-32): 70°는 대칭(64°)은 넘지만 가운데를 옮기면(72°) 가능
    chk = check_galvo_angle(illum(8.0), 70.0)
    assert chk["over_limit"] is True and chk["within_offset"] is True and "옮기면" in chk["warning"]
    assert check_galvo_angle(illum(8.0), 75.0)["within_offset"] is False
    # 사양을 모르면 판정 없음
    r = compute_illumination(PROF.laser, Illumination(cylindrical_f_mm=50), 74.9, 74.9, 6.65, 25.0, {})
    assert r.galvo_over_limit is None and check_galvo_angle(r, 10.0)["over_limit"] is None


def test_galvo_spec_validation():
    with pytest.raises(ValueError):
        Illumination(galvo_reflectance=1.2)
    with pytest.raises(ValueError):
        Illumination(galvo_v_per_deg=0.7, galvo_v_per_deg_options=[1.0, 0.8, 0.5])
    with pytest.raises(ValueError):
        Illumination(galvo_beam_scan_limits=[[8.0, 40.0, 32.0], [7.0, 40.0, 40.0]])   # 오름차순 아님
    with pytest.raises(ValueError):
        Illumination(galvo_beam_scan_limits=[[7.0, 40.0]])
