"""대화형 편집 계산(optics/edit.py) 테스트: 위치·간격·삽입·삭제, 간격을 직접 준 계산, 수정안."""
import pytest

from app.main_window import CATALOG_PATH, PROFILE_DIR
from optics import edit, load_catalog, load_profile
from optics.design import compute_design

PROFILE_PATH = PROFILE_DIR / "system1_532_kymera193i_ixon888.json"
GAPS_4F = [74.9, 224.9, 250.0, 200.0]      # 75-150-100-100의 4f 간격


@pytest.fixture(scope="module")
def setup():
    catalog = load_catalog(CATALOG_PATH)
    return load_profile(PROFILE_PATH, catalog), catalog


# ---------- 위치·간격·삽입·삭제 ----------
def test_positions_are_cumulative():
    assert edit.positions(GAPS_4F) == pytest.approx([74.9, 299.8, 549.8, 749.8])


def test_move_lens_keeps_other_lenses_in_place():
    gaps = edit.move_lens(GAPS_4F, 1, 320.0)
    assert edit.positions(gaps) == pytest.approx([74.9, 320.0, 549.8, 749.8])
    assert GAPS_4F[1] == 224.9                                  # 받은 목록은 바꾸지 않는다
    last = edit.move_lens(GAPS_4F, 3, 800.0)                    # 마지막 렌즈는 뒤로 막는 것이 없다
    assert edit.positions(last) == pytest.approx([74.9, 299.8, 549.8, 800.0])


def test_move_lens_stops_at_neighbours():
    assert edit.positions(edit.move_lens(GAPS_4F, 1, 9999.0))[1] == pytest.approx(549.8 - edit.MIN_GAP_MM)
    assert edit.positions(edit.move_lens(GAPS_4F, 1, -5.0))[1] == pytest.approx(74.9 + edit.MIN_GAP_MM)
    assert edit.move_lens(GAPS_4F, 0, 0.0)[0] == pytest.approx(edit.MIN_GAP_MM)


def test_set_gap_shifts_following_lenses():
    gaps = edit.set_gap(GAPS_4F, 1, 300.0)
    assert gaps == [74.9, 300.0, 250.0, 200.0]
    with pytest.raises(ValueError):
        edit.set_gap(GAPS_4F, 1, 0.0)


def test_insert_then_delete_restores_layout():
    ids = ["a", "b", "c", "d"]
    new_ids, gaps, k = edit.insert_lens(ids, GAPS_4F, "x", 400.0)
    assert (new_ids, k) == (["a", "b", "x", "c", "d"], 2)
    assert edit.positions(gaps) == pytest.approx([74.9, 299.8, 400.0, 549.8, 749.8])
    back_ids, back = edit.delete_lens(new_ids, gaps, 2)
    assert back_ids == ids and back == pytest.approx(GAPS_4F)
    end_ids, end_gaps, k = edit.insert_lens(ids, GAPS_4F, "x", 900.0)      # 마지막 렌즈 뒤
    assert k == 4 and end_gaps[-1] == pytest.approx(900.0 - 749.8)
    with pytest.raises(ValueError):
        edit.insert_lens(ids, GAPS_4F, "x", 299.9)              # 다른 렌즈와 겹침
    with pytest.raises(ValueError):
        edit.delete_lens(["a"], [50.0], 0)                      # 하나 남은 렌즈


def test_over_quantity(setup):
    _, catalog = setup
    assert edit.over_quantity(["AC508-100-A"] * 4, catalog) == []
    assert edit.over_quantity(["AC508-075-A", "AC508-075-A"], catalog) == [("AC508-075-A", 2, 1)]


# ---------- 간격을 직접 준 계산 ----------
def test_design_with_explicit_gaps(setup):
    profile, catalog = setup
    base = compute_design(profile, catalog)
    same = compute_design(profile, catalog, gaps_mm=GAPS_4F)
    assert same.collection.field_mm == pytest.approx(base.collection.field_mm)
    assert same.min_f_number == pytest.approx(base.min_f_number)
    moved = compute_design(profile, catalog, gaps_mm=edit.move_lens(GAPS_4F, 3, 780.0))
    assert moved.collection.gaps_mm == pytest.approx([74.9, 224.9, 250.0, 230.2])
    # L3 뒤는 평행광이라 L4를 옮겨도 배율은 그대로, 슬릿만 같이 밀린다
    assert moved.collection.magnification == pytest.approx(base.collection.magnification)
    assert moved.collection.total_length_mm == pytest.approx(base.collection.total_length_mm + 30.2)
    assert moved.min_f_number is None and moved.aberration_warning is None      # 4f가 아니면 계산 안 함
    three = compute_design(profile, catalog, ["AC508-100-A", "AC508-100-A", "AC508-100-A"],
                           gaps_mm=[150.0, 200.0, 250.0])       # 렌즈 수가 4장이 아니어도 계산됨
    assert len(three.layout.apertures) == 4
    with pytest.raises(ValueError):
        compute_design(profile, catalog, gaps_mm=[74.9, 224.9, 250.0])          # 간격 수가 안 맞음


# ---------- 수정안 ----------
def test_proposals_are_computed_values(setup):
    profile, catalog = setup
    ids = profile.collection.lenses
    out = edit.propose_changes(profile, catalog, ids, None, 3.0, 8,
                               {"metric": "field_mm", "mode": "target", "value": 8.0})
    assert out["current"]["field_mm"] == pytest.approx(6.647, abs=1e-3)
    best = out["proposals"][0]
    # 4f 릴레이는 간격을 바꿔도 배율이 그대로라 렌즈 교체만 남는다. 재고 수량(75 mm 1장)도 지킨다
    assert best["lens_ids"][0] == "AC508-100-A" and best["gaps_mm"] is None
    assert not edit.over_quantity(best["lens_ids"], catalog)
    d = compute_design(profile, catalog, best["lens_ids"], best["expander"], 8, best["gaps_mm"])
    assert best["values"]["field_mm"] == pytest.approx(d.collection.field_mm)
    assert f"{d.collection.field_mm:.4g} mm" in best["text"] and "목표 8 mm" in best["text"]
    assert abs(d.collection.field_mm - 8.0) < abs(out["current"]["field_mm"] - 8.0)


def test_proposal_solves_gap_for_target(setup):
    profile, catalog = setup
    gaps = [74.9, 200.0, 250.0, 200.0]                          # 4f가 아닌 간격: 시료→L1을 바꾸면 배율이 바뀐다
    out = edit.propose_changes(profile, catalog, profile.collection.lenses, gaps, 3.0, 8,
                               {"metric": "field_mm", "mode": "target", "value": 7.0})
    best = out["proposals"][0]
    assert best["values"]["field_mm"] == pytest.approx(7.0, abs=0.01)
    assert best["gaps_mm"][1:] == gaps[1:] and best["gaps_mm"][0] != gaps[0]
    heads = [p["text"].split(":")[0].rsplit(" ", 4)[0] for p in out["proposals"]]
    assert len(set(heads)) == len(heads)                        # 바꾸는 곳마다 하나씩만


def test_no_proposal_when_nothing_improves(setup):
    profile, catalog = setup
    # 라인 폭은 가장 짧은 L1(75 mm)과 가장 큰 익스팬더(3배)에서 이미 가장 가늘다 → 지어내지 않고 빈 목록
    out = edit.propose_changes(profile, catalog, profile.collection.lenses, None, 3.0, 8,
                               {"metric": "line_width_um", "mode": "decrease"})
    assert out["proposals"] == [] and out["tried"] > 10
    wider = edit.propose_changes(profile, catalog, profile.collection.lenses, None, 3.0, 8,
                                 {"metric": "line_width_um", "mode": "increase"})
    assert all(p["values"]["line_width_um"] > wider["current"]["line_width_um"] for p in wider["proposals"])
    with pytest.raises(ValueError):
        edit.propose_changes(profile, catalog, profile.collection.lenses, None, 3.0, 8,
                             {"metric": "field_mm", "mode": "target", "value": None})
