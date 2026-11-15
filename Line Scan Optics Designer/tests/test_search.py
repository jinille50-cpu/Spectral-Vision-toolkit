import time
from pathlib import Path

import numpy as np
import pytest

from optics.collection import compute_collection
from optics.models import Lens, LensCatalog, load_catalog, load_profile
from optics.scan_time import scan_time_table
from optics.search import (enumerate_sequences, min_working_f_number, passes, prefilter, pros_cons,
                           quick_values, score_rows, search_combinations, SearchCancelled)

ROOT = Path(__file__).resolve().parents[1]
CAT = load_catalog(ROOT / "profiles" / "lens_catalog.json")
PROF = load_profile(ROOT / "profiles" / "system1_532_kymera193i_ixon888.json", CAT)
C75 = ["AC508-075-A", "AC508-150-A", "AC508-100-A", "AC508-100-A"]
C100 = ["AC508-100-A"] * 4
LABEL = {"signal": "신호(", "field": "시야(", "resolution": "해상도(", "uniformity": "균일도(",
         "time": "측정 시간("}


def cat_of(*specs):
    """(초점거리, 수량) 목록으로 시험용 재고"""
    return LensCatalog([Lens(id=f"T{i}", f_mm=f, diameter_mm=50.8, ravg=0.005, quantity=q)
                        for i, (f, q) in enumerate(specs)])


def find(rows, ids, expander):
    return next(r for r in rows if r["lenses"] == ids and r["expander"] == expander)


# ---- 나열 (재고 수량) ----
def test_enumerate_respects_quantity():
    # 수량 1/4/3 → 3⁴ = 81개 중 75를 두 번 이상 쓰거나 150을 네 번 쓰는 조합 제외
    idx = enumerate_sequences(CAT)
    ids = list(CAT.lenses)
    seqs = [tuple(ids[i] for i in row) for row in idx]
    assert len(seqs) == len(set(seqs)) == 47
    assert all(s.count("AC508-075-A") <= 1 and s.count("AC508-150-A") <= 3 for s in seqs)
    assert tuple(C75) in seqs and tuple(C100) in seqs
    assert ("AC508-150-A",) * 4 not in seqs


def test_enumerate_without_quantity_and_null_quantity():
    assert len(enumerate_sequences(CAT, use_quantity=False)) == 81
    # 수량이 null이면 제한 없음, 0이면 못 씀
    assert len(enumerate_sequences(cat_of((100, None), (150, 0)))) == 1
    assert len(enumerate_sequences(cat_of((100, None), (150, 1)))) == 1 + 4


# ---- 가지치기 값이 전체 계산과 같은지 ----
@pytest.mark.parametrize("ids", [C75, C100, ["AC508-150-A", "AC508-100-A", "AC508-150-A", "AC508-075-A"]])
def test_quick_values_match_full(ids):
    lenses = [CAT.get(i) for i in ids]
    cr = compute_collection(lenses, PROF.spectrometer, PROF.detector, PROF.filters, 532)
    q = quick_values([[l.f_mm for l in lenses]], PROF.spectrometer, PROF.detector, 8)
    assert q["magnification"][0] == pytest.approx(cr.magnification)
    assert q["total_length_mm"][0] == pytest.approx(cr.total_length_mm)
    assert q["pixel_um"][0] == pytest.approx(cr.pixel_on_sample_um[8])
    assert q["field_upper_mm"][0] >= cr.field_mm * (1 - 1e-9)   # 위쪽 한계


def test_prefilter_never_drops_passing():
    # 가지치기를 한 결과 = 가지치기 없이(조건을 전체 계산 뒤에만 적용) 한 결과
    cons = {"field_mm": {"min": 9}, "pixel_um": {"max": 110}, "total_length_mm": {"max": 900}}
    a = search_combinations(PROF, CAT, cons, expanders=[3.0])
    b = search_combinations(PROF, CAT, expanders=[3.0])
    want = sorted(tuple(r["lenses"]) for r in b["ranked"] if passes(r, cons))
    assert sorted(tuple(r["lenses"]) for r in a["ranked"]) == want
    assert a["counts"]["after_prefilter"] < a["counts"]["sequences"]
    assert a["counts"]["after_prefilter"] >= a["counts"]["passed"] > 0


# ---- 조건 필터 ----
def test_constraints():
    cons = {"field_mm": {"min": 9}, "pixel_um": {"max": 110}, "total_length_mm": {"max": 900}}
    res = search_combinations(PROF, CAT, cons)
    assert res["ranked"]
    for r in res["ranked"]:
        assert r["field_mm"] >= 9 and r["pixel_um"] <= 110 and r["total_length_mm"] <= 900
    # SPEC 예시 조건(시야 9 이상, 픽셀 50 이하, 600 이내)은 지금 재고(binning 8)로는 만족하는 조합 없음
    none = search_combinations(PROF, CAT, {"field_mm": {"min": 9}, "pixel_um": {"max": 50},
                                           "total_length_mm": {"max": 600}})
    assert none["top"] == [] and none["counts"]["passed"] == 0


def test_unknown_constraint_and_weight():
    with pytest.raises(ValueError):
        search_combinations(PROF, CAT, {"no_such": {"min": 1}}, expanders=[3.0])
    with pytest.raises(ValueError):
        search_combinations(PROF, CAT, weights={"no_such": 1}, expanders=[3.0])
    with pytest.raises(ValueError):
        search_combinations(PROF, CAT, weights={"signal": 0}, expanders=[3.0])


# ---- 값이 기존 계산과 같은지 (숫자를 새로 만들지 않음) ----
def test_rows_match_scan_time_table():
    res = search_combinations(PROF, CAT)
    for m in (3.0, 2.0):
        table = scan_time_table(PROF, CAT, [C75, C100], expander=m)
        for ids, t in zip([C75, C100], table):
            r = find(res["ranked"], ids, m)
            assert r["field_mm"] == pytest.approx(t["field_mm"])
            assert r["line_length_mm"] == pytest.approx(t["line_length_mm"])
            assert r["signal_vs_ref"] == pytest.approx(t["signal_vs_ref"])
            assert r["exposure_s"] == pytest.approx(t["exposure_s"])
            assert r["total_time_s"] == pytest.approx(t["total_time_s"])
    r = find(res["ranked"], C75, 3.0)
    assert r["magnification"] == pytest.approx(2.0, rel=0.01)       # SPEC 검증 기준
    assert r["field_mm"] == pytest.approx(6.7, abs=0.1)
    assert find(res["ranked"], C100, 3.0)["field_mm"] == pytest.approx(13.3, abs=0.1)
    assert res["counts"] == {"sequences": 47, "after_prefilter": 47, "evaluated": 47,
                             "rows": 94, "passed": 94}


# ---- 순위 ----
def test_ranking_follows_weights():
    for name, key, higher in (("signal", "signal", True), ("field", "field_mm", True),
                              ("resolution", "pixel_um", False), ("uniformity", "uniformity", True),
                              ("time", "total_time_s", False)):
        res = search_combinations(PROF, CAT, weights={name: 1.0})
        vals = [r[key] for r in res["ranked"]]
        best = max(vals) if higher else min(vals)
        assert res["top"][0][key] == pytest.approx(best)
        assert res["top"][0]["score"] == pytest.approx(1.0)
        scores = [r["score"] for r in res["ranked"]]
        assert scores == sorted(scores, reverse=True)
    assert len(search_combinations(PROF, CAT)["top"]) == 5
    assert len(search_combinations(PROF, CAT, top_n=3)["top"]) == 3


def test_score_rows_values():
    base = {"signal_vs_ref": None, "aberration_warning": False, "min_f_number": 3.0}
    rows = [dict(base, signal=2.0, field_mm=5.0, pixel_um=20.0, uniformity=0.5, total_time_s=100.0,
                 total_length_mm=800.0),
            dict(base, signal=1.0, field_mm=10.0, pixel_um=40.0, uniformity=0.25, total_time_s=400.0,
                 total_length_mm=600.0)]
    out = score_rows(rows, {"signal": 1, "field": 3})
    assert out[0]["field_mm"] == 10.0
    assert out[0]["scores"] == pytest.approx({"signal": 0.5, "field": 1.0, "resolution": 0.5,
                                              "uniformity": 0.5, "time": 0.25})
    assert out[0]["score"] == pytest.approx((0.5 + 3 * 1.0) / 4)
    assert out[1]["score"] == pytest.approx((1.0 + 3 * 0.5) / 4)


# ---- 장단점 문장 ----
def test_pros_cons_text_uses_computed_numbers():
    res = search_combinations(PROF, CAT)
    for r in res["ranked"]:
        s = r["summary"]
        assert s.startswith("장점: ") and " / 단점: " in s
        head, tail = s.split(" / 단점: ")
        for k, v in r["scores"].items():
            if v >= 0.95:
                assert LABEL[k] in head
            assert (LABEL[k] in tail) == (v < 0.7)      # 단점은 점수 0.7 미만인 항목만
            assert not (LABEL[k] in head and LABEL[k] in tail)
        # 문장 속 숫자는 계산값 그대로
        if "시야(" in s:
            assert f"시야({r['field_mm']:.2f} mm)" in s
        if "측정 시간(" in s:
            assert f"측정 시간({r['total_time_s'] / 3600:.2f} h)" in s
        if "신호(" in s:
            assert f"신호(기준 대비 {r['signal_vs_ref']:.2f})" in s
        if "해상도(" in s:
            assert f"해상도(시료 픽셀 {r['pixel_um']:.1f} µm)" in s
        assert ("수차 주의" in s) == r["aberration_warning"]


def test_pros_cons_no_overlap():
    # 가장 나은 항목도 단점 기준 아래면 장점에 넣지 않음
    r = {"scores": {"signal": 0.6, "field": 0.1, "resolution": 0.5, "uniformity": 0.2, "time": 0.3},
         "signal": 1.0, "signal_vs_ref": 0.6, "field_mm": 5.0, "pixel_um": 50.0, "uniformity": 0.1,
         "total_time_s": 3600.0, "aberration_warning": True, "min_f_number": 1.8}
    s = pros_cons(r)
    assert s.startswith("장점: 뚜렷한 것 없음 / 단점: ")
    assert s.endswith("수차 주의(F/1.80)")


# ---- 수차 주의 ----
def test_aberration_warning():
    res = search_combinations(PROF, CAT, expanders=[3.0])
    r75, r100 = find(res["ranked"], C75, 3.0), find(res["ranked"], C100, 3.0)
    # 75-150-100-100: 분광기 F/3.6, 배율 2 → 시료 쪽 F/1.8 → 주의. 100×4: F/3.6 → 주의 아님
    assert r75["min_f_number"] == pytest.approx(1 / (2 * r75["na"]))
    assert r75["min_f_number"] == pytest.approx(1.8, abs=0.02) and r75["aberration_warning"]
    assert r100["min_f_number"] == pytest.approx(3.6, abs=0.02) and not r100["aberration_warning"]
    # 기준값을 바꾸면 표시가 바뀜
    res2 = search_combinations(PROF, CAT, expanders=[3.0], aberration_f_number=4.0)
    assert find(res2["ranked"], C100, 3.0)["aberration_warning"]


def test_min_f_number_per_lens():
    # 100-75-100-150: L1 F = 1/(2NA), L2는 같은 빔에 f가 짧아 F가 더 작음
    ids = ["AC508-100-A", "AC508-075-A", "AC508-100-A", "AC508-150-A"]
    lenses = [CAT.get(i) for i in ids]
    cr = compute_collection(lenses, PROF.spectrometer, PROF.detector, PROF.filters, 532)
    assert min_working_f_number(cr, lenses) == pytest.approx(74.9 / (2 * cr.na * 100.0))


# ---- 조합이 많을 때 ----
def test_large_inventory_prefilter_is_fast():
    # 렌즈 30종(수량 제한 없음) → 30⁴ = 81만 조합의 나열 + 가지치기가 배열 계산으로 금방 끝나는지
    cat = cat_of(*[(30.0 + 10.0 * i, None) for i in range(30)])
    t0 = time.perf_counter()
    idx = enumerate_sequences(cat)
    f = np.array([l.f_mm for l in cat.lenses.values()])
    keep = prefilter(f[idx], PROF.spectrometer, PROF.detector, 8,
                     {"field_mm": {"min": 9}, "pixel_um": {"max": 110}, "total_length_mm": {"max": 600}})
    dt = time.perf_counter() - t0
    assert len(idx) == 30 ** 4
    assert 0 < keep.sum() < len(idx) * 0.05
    assert dt < 10.0


def test_max_evaluate_limits_work():
    res = search_combinations(PROF, CAT, expanders=[3.0], max_evaluate=6)
    assert res["counts"]["evaluated"] == 6 and res["counts"]["rows"] == 6
    assert res["counts"]["after_prefilter"] == 47


def test_progress_callback_and_cancel():
    """진행 알림: 조합마다 (끝난 수, 전체 수)로 불리고, False를 돌려주면 그 자리에서 그만둔다 (B-012)"""
    calls = []
    res = search_combinations(PROF, CAT, expanders=[3.0], max_evaluate=6,
                              progress=lambda done, total: calls.append((done, total)))
    assert calls == [(i, 6) for i in range(1, 7)]
    plain = search_combinations(PROF, CAT, expanders=[3.0], max_evaluate=6)
    assert [r["score"] for r in res["ranked"]] == [r["score"] for r in plain["ranked"]]   # 결과는 같음
    calls.clear()
    with pytest.raises(SearchCancelled):
        search_combinations(PROF, CAT, expanders=[3.0],
                            progress=lambda done, total: calls.append(done) or done < 3)
    assert calls == [1, 2, 3]
