import math
from dataclasses import replace
from pathlib import Path

import pytest

from optics.collection import compute_collection_from_profile
from optics.illumination import compute_illumination_from_profile
from optics.models import load_catalog, load_profile
from optics.scan_time import (compute_scan_time, compute_scan_time_from_profile,
                              effective_line_length, pixel_signal, reference_signal, scan_time_table)

ROOT = Path(__file__).resolve().parents[1]
CAT = load_catalog(ROOT / "profiles" / "lens_catalog.json")
PROF = load_profile(ROOT / "profiles" / "system1_532_kymera193i_ixon888.json", CAT)
CR = compute_collection_from_profile(PROF, CAT)          # 75-150-100-100
C75 = ["AC508-075-A", "AC508-150-A", "AC508-100-A", "AC508-100-A"]
C100 = ["AC508-100-A"] * 4


# ---- 줄 수, 장 수 ----
def test_counts_simple():
    # 50×50 mm, 라인 10 mm, 스텝 50 µm → 5줄 × 1000장
    r = compute_scan_time([50.0, 50.0], 10.0, 50.0, exposure_s=0.1)
    assert (r.n_strips, r.frames_per_strip, r.n_frames) == (5, 1000, 5000)
    assert r.total_time_s == pytest.approx(500.0)


def test_counts_round_up():
    # 나누어 떨어지지 않으면 올림: 50/6.65 = 7.5 → 8줄
    r = compute_scan_time([50.0, 50.0], 6.65, 13.0, exposure_s=1.0)
    assert r.n_strips == 8
    assert r.frames_per_strip == math.ceil(50.0 / 0.013)


def test_area_axes():
    # 가로 = 스캔 방향(장 수), 세로 = 라인 방향(줄 수)
    r = compute_scan_time([20.0, 30.0], 10.0, 100.0, exposure_s=1.0)
    assert (r.n_strips, r.frames_per_strip) == (3, 200)


def test_area_smaller_than_line():
    r = compute_scan_time([1.0, 2.0], 10.0, 100.0, exposure_s=1.0)
    assert (r.n_strips, r.frames_per_strip) == (1, 10)


# ---- 노출 (최소 노출 포함) ----
def test_exposure_clamped_to_min():
    r = compute_scan_time([50.0, 50.0], 10.0, 50.0, exposure_s=0.01, min_exposure_s=0.05)
    assert r.exposure_clamped and r.exposure_s == 0.05
    assert r.total_time_s == pytest.approx(5000 * 0.05)


def test_exposure_above_min_kept():
    r = compute_scan_time([50.0, 50.0], 10.0, 50.0, exposure_s=0.2, min_exposure_s=0.05)
    assert not r.exposure_clamped and r.exposure_s == 0.2


def test_exposure_none_uses_min():
    r = compute_scan_time([50.0, 50.0], 10.0, 50.0, min_exposure_s=0.05)
    assert r.exposure_s == 0.05 and r.total_time_s == pytest.approx(250.0)


def test_exposure_unknown_gives_none():
    r = compute_scan_time([50.0, 50.0], 10.0, 50.0)
    assert r.total_time_s is None and r.n_frames == 5000 and r.notes


def test_bad_inputs():
    with pytest.raises(ValueError):
        compute_scan_time([50.0, 50.0], 0.0, 50.0)
    with pytest.raises(ValueError):
        compute_scan_time([50.0, -1.0], 10.0, 50.0)
    with pytest.raises(ValueError):
        compute_scan_time([50.0, 50.0], 10.0, 50.0, exposure_s=0.0)


# ---- 읽기 시간, 줄 오버헤드 ----
def test_measured_overhead_case():
    # 실측: 0.1 s × 1000장 = 110 s (줄 하나, 오버헤드 10 s)
    r = compute_scan_time([50.0, 10.0], 10.0, 50.0, exposure_s=0.1, min_exposure_s=0.05,
                          readout_s=0.02, line_overhead_s=10.0)
    assert (r.n_strips, r.frames_per_strip) == (1, 1000)
    assert r.frame_time_s == pytest.approx(0.1) and r.total_time_s == pytest.approx(110.0)
    # 줄이 5개면 오버헤드도 5번
    r = compute_scan_time([50.0, 50.0], 10.0, 50.0, exposure_s=0.1, line_overhead_s=10.0)
    assert r.total_time_s == pytest.approx(5 * (1000 * 0.1 + 10.0))


def test_frame_time_is_max_of_exposure_and_readout():
    # 읽기가 노출과 겹침 → 한 장 = max(노출, 읽기)
    r = compute_scan_time([50.0, 50.0], 10.0, 50.0, exposure_s=0.01, readout_s=0.02)
    assert r.frame_time_s == 0.02 and r.total_time_s == pytest.approx(5000 * 0.02)
    r = compute_scan_time([50.0, 50.0], 10.0, 50.0, exposure_s=0.1, readout_s=0.02)
    assert r.frame_time_s == 0.1
    with pytest.raises(ValueError):
        compute_scan_time([50.0, 50.0], 10.0, 50.0, exposure_s=0.1, line_overhead_s=-1.0)


# ---- 프로필 연결 ----
def test_profile_scan_conditions():
    # 계산 조건 확정(B-010)
    assert PROF.detector.min_exposure_s == 0.05 and PROF.detector.readout_s == 0.02
    sc = PROF.scan
    assert sc.exposure_s == 0.1 and sc.step_um is None and sc.line_overhead_s == 10.0
    assert sc.exposure_mode == "same_snr"
    assert sc.reference_lenses == C75 and sc.reference_binning == 8


def test_line_length_limiter():
    ir1 = compute_illumination_from_profile(PROF, CAT, CR, expander=1.0)
    length, lim = effective_line_length(CR, ir1)
    assert lim.startswith("조명") and length == pytest.approx(ir1.usable_length_mm)
    length, lim = effective_line_length(CR)
    assert lim == "수집 시야" and length == pytest.approx(CR.field_mm)


def test_from_profile_binning():
    res = compute_scan_time_from_profile(PROF, CR, exposure_s=1.0)
    assert set(res) == set(PROF.detector.binning_options)
    # 시야 6.65 mm → 8줄, bin1 픽셀 6.49 µm → 7703장
    assert res[1].n_strips == 8
    assert res[1].frames_per_strip == math.ceil(50.0 / (CR.pixel_on_sample_um[1] * 1e-3) - 1e-9)
    # binning 8배 → 장 수 약 1/8
    assert res[8].n_frames == pytest.approx(res[1].n_frames / 8, rel=0.01)
    # 최소 노출 0.05 s보다 길어 원하는 노출 그대로
    assert res[1].exposure_s == 1.0 and not res[1].exposure_clamped


def test_from_profile_defaults():
    # 노출을 안 주면 프로필 기본 노출 0.1 s, 스텝 = 시료 픽셀, 줄마다 10 s
    res = compute_scan_time_from_profile(PROF, CR)
    r = res[8]
    assert r.exposure_s == 0.1 and r.step_um == pytest.approx(CR.pixel_on_sample_um[8])
    assert r.total_time_s == pytest.approx(r.n_strips * (r.frames_per_strip * 0.1 + 10.0))
    # 시야 6.65 mm, bin8: 8줄 × 963장 → 850 s
    assert (r.n_strips, r.frames_per_strip) == (8, 963)
    assert r.total_time_s == pytest.approx(850.4)


def test_from_profile_step_option():
    # 스텝을 직접 주면 binning과 무관하게 그 값
    res = compute_scan_time_from_profile(PROF, CR, step_um=25.0)
    assert res[1].step_um == 25.0 and res[8].frames_per_strip == 2000


def test_from_profile_same_snr():
    # 기준(bin8, 0.1 s) 대비 binning이 줄면 노출이 그만큼 길어짐. 기준보다 신호가 크면 최소 노출에서 멈춤
    ref = reference_signal(PROF, CAT, use_illumination=False)
    assert ref == pytest.approx(pixel_signal(CR, 8))
    res = compute_scan_time_from_profile(PROF, CR, ref_signal=ref)
    assert res[8].exposure_s == pytest.approx(0.1)
    assert res[4].exposure_s == pytest.approx(0.2)
    assert res[1].exposure_s == pytest.approx(0.8)
    res = compute_scan_time_from_profile(PROF, CR, exposure_s=0.06, ref_signal=ref / 2)
    assert res[8].exposure_request_s == pytest.approx(0.03)
    assert res[8].exposure_s == 0.05 and res[8].exposure_clamped


# ---- 조합별 5×5 cm ----
def test_table_5x5cm():
    rows = scan_time_table(PROF, CAT, [C75, C100], binning=1, exposure_s=1.0, use_illumination=False,
                           exposure_mode="same_exposure")
    a, b = rows
    assert a["lenses"] == C75 and a["line_limiter"] == "수집 시야"
    # 75-150-100-100: 시야 6.65 mm → 8줄, 100×4: 시야 13.31 mm → 4줄
    assert (a["n_strips"], b["n_strips"]) == (8, 4)
    # 100×4는 배율 1 → 픽셀 13 µm → 3847장/줄
    assert b["frames_per_strip"] == 3847
    assert b["total_time_s"] == pytest.approx(4 * (3847 * 1.0 + 10.0))   # 줄마다 10 s
    assert b["total_time_s"] < a["total_time_s"]


def test_table_with_illumination_limits_line():
    # 익스팬더 1배: 조명 쓸 만한 가운데(0.88 mm)가 시야보다 짧아 줄 수가 늘어남
    row = scan_time_table(PROF, CAT, [C75], expander=1.0, binning=1, exposure_s=1.0)[0]
    assert row["line_limiter"].startswith("조명")
    assert row["n_strips"] == math.ceil(50.0 / row["line_length_mm"])
    row4 = scan_time_table(PROF, CAT, [C75], expander=4.0, binning=1, exposure_s=1.0)[0]
    assert row4["n_strips"] < row["n_strips"]


def test_table_shows_both_lengths_and_galvo_angle():
    # 기본(익스팬더 3배, bin8): 수집 시야와 조명 쓸 만한 가운데 둘 다, 작은 쪽이 유효 라인 길이
    row = scan_time_table(PROF, CAT, [C75])[0]
    assert row["binning"] == 8
    assert row["field_mm"] == pytest.approx(6.65, abs=0.01)
    assert row["illum_usable_mm"] == pytest.approx(2.65, abs=0.01)
    assert row["line_length_mm"] == row["illum_usable_mm"] and row["line_limiter"].startswith("조명")
    assert row["n_strips"] == 19
    # 쓸 만한 가운데로 시야를 채우는 데 필요한 갈바노 광학 전각
    assert row["galvo_deg_for_field"] == pytest.approx(5.08, abs=0.01)
    # 조명을 안 쓰면 조명 쪽 값은 없음
    row = scan_time_table(PROF, CAT, [C75], use_illumination=False)[0]
    assert row["illum_usable_mm"] is None and row["galvo_deg_for_field"] is None


def test_table_same_snr_default():
    # 기본 모드 = 같은 신호 대 잡음비. 기준 조합·bin8은 0.1 s 그대로
    a, b = scan_time_table(PROF, CAT, [C75, C100])
    assert a["exposure_mode"] == "same_snr"
    assert a["signal_vs_ref"] == pytest.approx(1.0) and a["exposure_s"] == pytest.approx(0.1)
    # 100×4는 신호가 약해 노출이 길어짐 (신호 비에 반비례)
    assert b["signal_vs_ref"] < 1
    assert b["exposure_s"] == pytest.approx(0.1 / b["signal_vs_ref"])
    assert b["total_time_s"] == pytest.approx(b["n_strips"] * (b["frames_per_strip"] * b["exposure_s"] + 10.0))
    # binning 4 → 픽셀 신호 절반 → 노출 2배
    a4 = scan_time_table(PROF, CAT, [C75], binning=4)[0]
    assert a4["signal_vs_ref"] == pytest.approx(0.5) and a4["exposure_s"] == pytest.approx(0.2)


def test_table_same_exposure_mode():
    a, b = scan_time_table(PROF, CAT, [C75, C100], exposure_mode="same_exposure")
    assert a["exposure_s"] == b["exposure_s"] == 0.1
    assert b["signal_vs_ref"] < 1          # 신호 비는 그대로 표시


def test_table_same_snr_not_below_min_exposure():
    # 기준 노출을 0.03 s로 주면 기준 조합은 0.03 s가 필요하지만 최소 노출 0.05 s로 올림
    row = scan_time_table(PROF, CAT, [C75], exposure_s=0.03)[0]
    assert row["exposure_s"] == 0.05 and row["exposure_clamped"]


# ---- 갈바노 사양 (B-011) ----
def test_table_galvo_limit_ok():
    # 시야를 채우는 5.08°는 사용 가능한 80°(빔 3 mm, 0.5 V/°) 안 → 경고 없음
    row = scan_time_table(PROF, CAT, [C75])[0]
    assert row["galvo_limit_full_deg"] == 80.0
    assert row["galvo_over_limit"] is False and row["galvo_warning"] is None
    row = scan_time_table(PROF, CAT, [C75], use_illumination=False)[0]
    assert row["galvo_limit_full_deg"] is None and row["galvo_over_limit"] is None


def test_table_galvo_limit_warning():
    # 제한을 ±2°(전각 4°)로 줄이면 필요한 5.08°가 넘어 경고
    il = replace(PROF.illumination, galvo_beam_scan_limits=[[7.0, 2.0, 2.0]])
    row = scan_time_table(replace(PROF, illumination=il), CAT, [C75])[0]
    assert row["galvo_limit_full_deg"] == 4.0
    assert row["galvo_over_limit"] is True and "넘음" in row["galvo_warning"]


def test_galvo_reflectance_does_not_change_same_snr_time():
    # 반사율은 모든 조합에 똑같이 곱해져 신호 비·노출·시간은 그대로
    il = replace(PROF.illumination, galvo_reflectance=1.0)
    a = scan_time_table(PROF, CAT, [C75, C100])
    b = scan_time_table(replace(PROF, illumination=il), CAT, [C75, C100])
    assert [r["total_time_s"] for r in a] == pytest.approx([r["total_time_s"] for r in b])
