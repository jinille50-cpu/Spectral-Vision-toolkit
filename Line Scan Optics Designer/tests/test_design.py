"""조합 하나 묶음 계산(optics/design.py)과 빔 반지름 곡선(beam_envelope) 테스트"""
from pathlib import Path

import pytest

from optics import load_catalog, load_profile, scan_time_table
from optics.collection import compute_collection_from_profile
from optics.design import compute_design
from optics.illumination import beam_envelope, compute_illumination_from_profile

ROOT = Path(__file__).resolve().parent.parent
REF = ["AC508-075-A", "AC508-150-A", "AC508-100-A", "AC508-100-A"]
ALL100 = ["AC508-100-A"] * 4


@pytest.fixture(scope="module")   # module: 이 파일에서 한 번만 만들어 같이 씀
def setup():
    catalog = load_catalog(ROOT / "profiles" / "lens_catalog.json")
    profile = load_profile(ROOT / "profiles" / "system1_532_kymera193i_ixon888.json", catalog)
    return profile, catalog


def test_envelope_matches_points(setup):
    """곡선의 요소 위치 값이 compute_illumination의 각 지점 빔 크기와 같다"""
    profile, catalog = setup
    cr = compute_collection_from_profile(profile, catalog)
    for m in profile.illumination.expander_magnifications:
        ir = compute_illumination_from_profile(profile, catalog, cr, m)
        env = beam_envelope(profile.laser, profile.illumination, catalog.get(REF[0]).f_mm, cr.gaps_mm[0], m)
        assert env["wx_mm"][0] == pytest.approx(ir.points[1].wx_mm)
        assert env["wx_mm"][-1] == pytest.approx(ir.points[-1].wx_mm)
        assert env["wy_mm"][-1] == pytest.approx(ir.points[-1].wy_mm)
        assert env["z_mm"][-1] == pytest.approx(ir.points[-1].z_mm)
        assert dict(env["elements"])["시료"] == pytest.approx(ir.points[-1].z_mm)
        assert (env["z_mm"][1:] >= env["z_mm"][:-1]).all()      # z는 줄어들지 않음


def test_envelope_cyl_away_from_galvo(setup):
    """원통형 렌즈가 갈바노에서 떨어져 있어도 시료 값이 compute_illumination과 같다"""
    profile, catalog = setup
    import copy
    p = copy.deepcopy(profile)
    p.illumination.galvo_to_sample_lens_mm = 90.0
    p.illumination.cyl_to_sample_lens_mm = 60.0
    cr = compute_collection_from_profile(p, catalog)
    ir = compute_illumination_from_profile(p, catalog, cr)
    env = beam_envelope(p.laser, p.illumination, catalog.get(REF[0]).f_mm, cr.gaps_mm[0],
                        p.illumination.expander_magnifications[0])
    assert dict(env["elements"])["원통형 렌즈"] == pytest.approx(30.0)
    assert env["wx_mm"][-1] == pytest.approx(ir.points[-1].wx_mm)
    assert env["wy_mm"][-1] == pytest.approx(ir.points[-1].wy_mm)


def test_design_defaults_match_parts(setup):
    """묶음 계산 값이 각 계산 함수를 따로 부른 값과 같다 (새 계산식이 없다는 확인)"""
    profile, catalog = setup
    d = compute_design(profile, catalog)
    cr = compute_collection_from_profile(profile, catalog)
    ir = compute_illumination_from_profile(profile, catalog, cr)
    assert d.lens_ids == REF and d.expander == 3.0 and d.binning == 8
    assert d.collection.field_mm == pytest.approx(cr.field_mm)
    assert d.illumination.line_length_mm == pytest.approx(ir.line_length_mm)
    row = scan_time_table(profile, catalog, [REF])[0]
    assert d.scan_times[8].total_time_s == pytest.approx(row["total_time_s"])
    assert d.line_length_mm == pytest.approx(row["line_length_mm"])
    assert d.signal_vs_ref == pytest.approx(1.0)           # 기준 조합·기준 binning 자신
    assert d.galvo_fill["optical_full_deg"] == pytest.approx(row["galvo_deg_for_field"])


def test_design_spec_values(setup):
    """SPEC 검증 기준: 75-150-100-100 배율 약 2·시야 약 6.7 mm, 100×4 시야 약 13.3 mm"""
    profile, catalog = setup
    d = compute_design(profile, catalog, REF)
    assert d.collection.magnification == pytest.approx(2.0, abs=0.01)
    assert d.collection.field_mm == pytest.approx(6.65, abs=0.05)
    d2 = compute_design(profile, catalog, ALL100, expander=2.0, binning=4)
    assert d2.collection.field_mm == pytest.approx(13.31, abs=0.05)
    assert d2.expander == 2.0 and d2.binning == 4


def test_design_fill_sweep(setup):
    """갈바노로 시야를 채운 조명: 쓸 만한 가운데가 수집 시야와 같아진다"""
    profile, catalog = setup
    d = compute_design(profile, catalog)
    assert d.illumination.sweep_mm == 0                     # 프로필 갈바노 각 null = 정지
    assert d.illumination_fill is not None
    assert d.illumination_fill.usable_length_mm == pytest.approx(d.collection.field_mm, rel=1e-6)
    assert d.galvo_check["over_limit"] is False


def test_design_aberration_flag(setup):
    profile, catalog = setup
    assert compute_design(profile, catalog, REF).aberration_warning is True      # F/1.80
    d = compute_design(profile, catalog, ALL100)
    assert d.min_f_number == pytest.approx(3.6, abs=0.01) and d.aberration_warning is False


def test_design_unknown_lens(setup):
    profile, catalog = setup
    with pytest.raises(KeyError):
        compute_design(profile, catalog, ["없는 렌즈"] * 4)
