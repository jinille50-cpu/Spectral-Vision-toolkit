"""화면(app/) 테스트: 표 내용, CSV, 그림 4종, 메인 창 동작. 화면 없이(offscreen) 돌린다.
파일 저장은 임시 폴더(tmp_path)에만 한다. profiles/ 안의 파일은 건드리지 않는다."""
import csv
import os
import shutil
import time
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")       # Qt를 불러오기 전에 정해야 함
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

import matplotlib   # noqa: E402

matplotlib.use("Agg")      # 창 없이 그림만 그리는 방식

import pytest   # noqa: E402
from matplotlib.backend_bases import MouseEvent   # noqa: E402
from matplotlib.figure import Figure   # noqa: E402
from PySide6 import QtWidgets   # noqa: E402

import app.main_window as main_window   # noqa: E402
from app import llm, tables   # noqa: E402
from app.figures import FIGURES, setup_matplotlib   # noqa: E402
from app.main_window import CATALOG_PATH, PROFILE_DIR, MainWindow, create_app   # noqa: E402
from optics import edit, load_catalog, load_profile, search_combinations   # noqa: E402
from optics.design import compute_design   # noqa: E402

PROFILE_PATH = PROFILE_DIR / "system1_532_kymera193i_ixon888.json"


@pytest.fixture(scope="module")
def setup():
    catalog = load_catalog(CATALOG_PATH)
    profile = load_profile(PROFILE_PATH, catalog)
    return profile, catalog, compute_design(profile, catalog)


@pytest.fixture(scope="module")
def qapp():
    # QApplication은 프로그램에 하나만 있어야 한다. 이미 있으면 그것을 쓴다
    return QtWidgets.QApplication.instance() or create_app([])


class FakeLLM:
    """Ollama 대신 쓰는 가짜: check()는 ok, chat()은 정해 둔 글(또는 함수가 만든 글)을 돌려준다"""
    url, model = "http://fake", "fake-model"

    def __init__(self, answer="", ok=True):
        self.answer, self.ok, self.calls = answer, ok, []

    def check(self):
        return self.ok, "가짜 연결됨" if self.ok else "가짜 서버 없음"

    def chat(self, system, user, json_mode=False, max_tokens=400):
        self.calls.append(user)
        return self.answer(user) if callable(self.answer) else self.answer


@pytest.fixture(autouse=True)      # autouse: 이 파일의 모든 테스트에 자동으로 적용
def no_real_llm(monkeypatch, tmp_path):
    """테스트가 진짜 Ollama 서버나 진짜 settings.json을 건드리지 않게 바꿔 둔다 (서버 없는 상태로)"""
    monkeypatch.setattr(main_window, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(llm.OllamaClient, "check", lambda self: (False, "Ollama 서버에 연결되지 않습니다"))


@pytest.fixture
def win(qapp):
    w = MainWindow(show_dialogs=False)
    yield w            # yield: 테스트가 끝난 뒤 아래 줄(정리)이 실행됨
    w.close()


# ---------- 표, CSV ----------
def test_design_rows_use_computed_values(setup):
    profile, catalog, d = setup
    rows = tables.design_rows(d, profile)
    assert all(len(r) == len(tables.DESIGN_HEADERS) for r in rows)
    by_name = {r[1]: r for r in rows}
    assert by_name["배율"][2] == f"{d.collection.magnification:.3f}"
    assert by_name["시야"][2] == f"{d.collection.field_mm:.2f}"
    assert by_name["라인 길이 (1/e² 전폭)"][2] == f"{d.illumination.line_length_mm:.2f}"
    assert by_name["전체 시간 (binning 8)"][2] == f"{d.scan_times[8].total_time_s / 3600:.2f}"
    assert by_name["렌즈를 쓰는 최소 F수"][3] == "수차 주의"


def test_search_rows_and_csv(setup, tmp_path):
    profile, catalog, _ = setup
    res = search_combinations(profile, catalog, {"field_mm": {"min": 9}, "total_length_mm": {"max": 900}})
    rows = tables.search_rows(res["ranked"])
    assert len(rows) == res["counts"]["passed"] > 0
    assert all(len(r) == len(tables.SEARCH_HEADERS) for r in rows)
    assert rows[0][0] == "1" and rows[0][-1] == res["ranked"][0]["summary"]
    assert rows[0][5] == f"{res['ranked'][0]['field_mm']:.2f}"
    path = tmp_path / "sub" / "search.csv"
    tables.write_csv(path, tables.SEARCH_HEADERS, rows)
    with open(path, encoding="utf-8-sig", newline="") as fh:
        back = list(csv.reader(fh))
    assert back[0] == tables.SEARCH_HEADERS and back[1:] == rows


# ---------- 그림 ----------
@pytest.mark.parametrize("ids", [None, ["AC508-100-A"] * 4, ["AC508-150-A", "AC508-100-A", "AC508-075-A",
                                                             "AC508-150-A"]])
def test_figures_draw_without_missing_glyphs(setup, tmp_path, ids):
    """그림 4종이 경고 없이 그려진다 (폰트에 없는 글자가 있으면 matplotlib가 경고 → 오류로 바꿔 잡음)"""
    profile, catalog, _ = setup
    d = compute_design(profile, catalog, ids)
    setup_matplotlib()
    assert matplotlib.rcParams["font.family"] == ["Malgun Gothic"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for i, (name, draw) in enumerate(FIGURES):
            fig = Figure(figsize=(11, 7), dpi=80)
            draw(fig, d, profile)
            out = tmp_path / f"fig{i}.png"
            fig.savefig(out)
            assert out.stat().st_size > 5000
            assert len(fig.axes) >= 1


# ---------- 메인 창 ----------
def test_window_initial_compute(win):
    assert win.tabs.count() == 7
    assert win.design is not None
    assert win.design_table.rowCount() > 30
    assert [c.currentData() for c in win.lens_combos] == win.profile.collection.lenses
    assert win.binning_combo.currentData() == 8 and win.expander_combo.currentData() == 3.0


def test_window_change_combination(win):
    for combo in win.lens_combos:
        combo.setCurrentIndex(combo.findData("AC508-100-A"))
    win.expander_combo.setCurrentIndex(1)
    win.compute()
    assert win.design.collection.field_mm == pytest.approx(13.31, abs=0.05)
    assert win.design.expander == 2.0


def test_window_search_and_use_row(win):
    win.constraint_edits["field_mm"][0].setText("9")
    win.constraint_edits["total_length_mm"][1].setText("900")
    win.constraint_edits["total_time_s"][1].setText("1")        # 시간 단위(h) → 초로 바뀌는지
    win.top_spin.setValue(3)
    win.run_search()
    assert win._constraints()["total_time_s"] == {"max": 3600.0}
    assert win.search_table.rowCount() == len(win.search["top"]) == 3
    assert all(r["field_mm"] >= 9 and r["total_time_s"] <= 3600 for r in win.search["ranked"])
    assert win.summary_label.text().startswith("1위")
    win.search_table.selectRow(1)
    win.use_selected_row()
    row = win.search["top"][1]
    assert win.design.lens_ids == row["lenses"] and win.design.expander == row["expander"]
    assert win.design.collection.field_mm == pytest.approx(row["field_mm"])


def test_window_bad_constraint_is_reported(win):
    win.constraint_edits["field_mm"][0].setText("abc")
    win.run_search()
    assert win.search is None
    assert "숫자가 아닙니다" in win.statusBar().currentMessage()


def test_window_profile_edit(win, tmp_path):
    keys = win._profile_keys
    r = keys.index(("laser", "beam_diameter_mm"))
    before = win.design.illumination.line_width_um
    win.profile_table.item(r, 3).setText("2.0")
    assert win.apply_profile_edits() is True
    assert win.profile.laser.beam_diameter_mm == 2.0
    assert win.design.illumination.line_width_um == pytest.approx(before / 2, rel=1e-3)   # 빔 2배 → 폭 절반
    # 틀린 값은 반영되지 않는다
    win.profile_table.item(r, 3).setText("-1")
    assert win.apply_profile_edits() is False
    assert win.profile.laser.beam_diameter_mm == 2.0
    win.profile_table.item(r, 3).setText("2.0")
    # 필터 추가·삭제
    t0 = win.design.collection.transmission
    win._add_row(win.filter_table, ["추가 필터", "0.5"])
    assert win.apply_profile_edits() is True
    assert len(win.profile.filters) == 3
    assert win.design.collection.transmission == pytest.approx(t0 * 0.5)
    win.filter_table.setCurrentCell(2, 0)
    win._remove_row(win.filter_table)
    assert win.apply_profile_edits() is True and len(win.profile.filters) == 2
    # 저장: 임시 폴더에. 메모("_" 키)가 남고 다시 읽을 수 있다
    out = tmp_path / "copy.json"
    win.save_profile(out)
    again = load_profile(out, win.catalog)
    assert again.laser.beam_diameter_mm == 2.0
    assert "_assumed" in out.read_text(encoding="utf-8")


def test_window_catalog_add_remove(win):
    n = win.catalog_table.rowCount()
    win._add_row(win.catalog_table, ["TEST-200", "200", "50.8", "2", "0.005", "", "", "", "", ""])
    assert win.apply_catalog_edits() is True
    assert win.catalog.get("TEST-200").f_mm == 200 and win.catalog.get("TEST-200").air_glass_surfaces == 2
    assert win.lens_combos[0].findData("TEST-200") >= 0          # 현재 조합 목록에도 나타남
    # 같은 id를 또 넣으면 거부
    win._add_row(win.catalog_table, ["TEST-200", "200", "50.8", "", "", "", "", "", "", ""])
    assert win.apply_catalog_edits() is False
    win.catalog_table.setCurrentCell(n + 1, 0)
    win._remove_row(win.catalog_table)
    # 프로필이 쓰는 렌즈는 지울 수 없다
    win.catalog_table.setCurrentCell(0, 0)
    win._remove_row(win.catalog_table)
    assert win.apply_catalog_edits() is False
    assert "AC508-075-A" in win.catalog.lenses


def test_window_save_png_csv(win, tmp_path):
    for i in range(len(win.figs)):
        win.save_figure(i, tmp_path / f"f{i}.png")
        assert (tmp_path / f"f{i}.png").stat().st_size > 5000
    win.save_csv("design", tmp_path / "design.csv")
    win.run_search()
    win.save_csv("search", tmp_path / "search.csv")
    with open(tmp_path / "search.csv", encoding="utf-8-sig", newline="") as fh:
        assert len(list(csv.reader(fh))) == 1 + len(win.search["ranked"])


def test_profile_files_untouched():
    """테스트가 profiles/ 를 바꾸지 않았는지: 원래 프로필과 재고가 그대로 읽힌다"""
    catalog = load_catalog(CATALOG_PATH)
    assert "TEST-200" not in catalog.lenses
    assert load_profile(PROFILE_PATH, catalog).laser.beam_diameter_mm == 1.0


# ---------- B-012: 센서 외곽, 실측 입력값, 프로필 삭제, 탐색 진행 표시 ----------
def test_ccd_plane_has_sensor_outline(setup):
    profile, catalog, d = setup
    fig = Figure(figsize=(11, 7), dpi=80)
    FIGURES[2][1](fig, d, profile)
    texts = [t.get_text() for t in fig.axes[1].get_legend().get_texts()]
    det = profile.detector
    want = f"센서 외곽 {det.sensor_spatial_mm:.2f} × {det.sensor_spectral_mm:.2f} mm"
    assert any(t.startswith(want) for t in texts)
    assert any(t.startswith("조명 1/e² 윤곽") for t in texts)                 # 지금 방식의 그림은 그대로
    assert not any("센서 외곽" in t.get_text() for t in fig.axes[0].get_legend().get_texts())   # 시료단에는 없음


def test_window_measured_inputs_change_ray_path(win):
    """프로필 편집 표에서 익스팬더 렌즈 지름·레이저–갈바노 거리를 넣으면 광경로 그림에 반영된다"""
    ax = win.figs[0][2].axes[0]
    assert "점선 렌즈: 지름 미확인" in ax.get_title(loc="left") and "간격은 그림용" in ax.get_title(loc="left")
    x0 = ax.get_xlim()[0]
    line0 = win.design.illumination.line_length_mm
    keys = win._profile_keys
    r_dia = keys.index(("illumination", "expander_lens_diameters_mm"))
    r_gap = keys.index(("illumination", "laser_to_galvo_mm"))
    assert win.profile_table.item(r_dia, 3).text() == "null" and win.profile_table.item(r_gap, 3).text() == "null"
    win.profile_table.item(r_dia, 3).setText("[[12.7, 25.4], [12.7, 25.4]]")
    win.profile_table.item(r_gap, 3).setText("400")
    assert win.apply_profile_edits() is True
    assert win.profile.illumination.laser_to_galvo_mm == 400
    assert win.raw["illumination"]["expander_lens_diameters_mm"] == [[12.7, 25.4], [12.7, 25.4]]
    ax = win.figs[0][2].axes[0]
    title = ax.get_title(loc="left")
    assert "미확인" not in title and "레이저–갈바노 400 mm" in title
    assert ax.get_xlim()[0] == pytest.approx(-400 - 12) and x0 == pytest.approx(-(30 + 100 + 30) - 12)
    assert any("Ø12.7" in t.get_text() for t in ax.texts)
    assert win.design.illumination.line_length_mm == line0            # 계산값은 안 바뀜 (그림에만 씀)
    win.profile_table.item(r_gap, 3).setText("90")                    # 익스팬더 길이보다 짧으면 거부
    assert win.apply_profile_edits() is False and win.profile.illumination.laser_to_galvo_mm == 400


def test_window_delete_profile(qapp, monkeypatch, tmp_path):
    """프로필 삭제: 확인 창에서 "예"일 때만 지운다. 임시 폴더의 복사본으로 시험 (진짜 profiles/ 는 안 건드림)"""
    shutil.copy(PROFILE_PATH, tmp_path / "a.json")
    shutil.copy(PROFILE_PATH, tmp_path / "b.json")
    monkeypatch.setattr(main_window, "PROFILE_DIR", tmp_path)
    box = QtWidgets.QMessageBox
    w = MainWindow(show_dialogs=False)
    assert w.profile_path == tmp_path / "a.json" and w.profile_combo.count() == 2
    monkeypatch.setattr(box, "question", lambda *args: box.No)
    w._delete_profile_clicked()
    assert (tmp_path / "a.json").exists() and w.profile_path == tmp_path / "a.json"
    monkeypatch.setattr(box, "question", lambda *args: box.Yes)
    w._delete_profile_clicked()
    assert not (tmp_path / "a.json").exists()
    assert w.profile_path == tmp_path / "b.json" and w.profile_combo.count() == 1
    assert w.profile_combo.currentText() == "b.json" and w.design is not None
    w._delete_profile_clicked()                                       # 하나 남은 프로필은 지우지 않는다
    assert (tmp_path / "b.json").exists() and "하나뿐" in w.statusBar().currentMessage()
    w.close()


def test_window_search_progress_only_when_slow(win, monkeypatch):
    """진행 표시 창은 기준 시간을 넘길 때만 뜨고, 취소하면 앞의 결과가 남는다"""
    made = []
    real = QtWidgets.QProgressDialog

    class Spy(real):                       # 진짜 진행 창을 그대로 쓰되 만들어진 것만 기록
        def __init__(self, *args):
            super().__init__(*args)
            made.append(self)
            self.values = []

        def setValue(self, v):             # 창을 닫으면 값이 지워지므로 넣은 값을 따로 적어 둔다
            self.values.append(v)
            super().setValue(v)

    monkeypatch.setattr(QtWidgets, "QProgressDialog", Spy)
    assert main_window.PROGRESS_AFTER_S == 3.0
    monkeypatch.setattr(main_window, "PROGRESS_AFTER_S", 1e9)         # 빠른 탐색: 창이 안 뜬다
    win.run_search()
    assert made == [] and win.search is not None
    first = win.search
    monkeypatch.setattr(main_window, "PROGRESS_AFTER_S", 0.0)         # 느린 탐색 흉내: 바로 뜬다
    win.run_search()
    assert len(made) == 1 and made[0].maximum() == win.search["counts"]["evaluated"]
    assert made[0].values == list(range(1, made[0].maximum() + 1)) and win.search is not first
    second = win.search
    monkeypatch.setattr(Spy, "wasCanceled", lambda self: True)        # 취소 버튼을 누른 상황
    win.run_search()
    assert len(made) == 2 and made[1].values == [1] and win.search is second     # 첫 조합 뒤 바로 그만둠
    assert "취소" in win.statusBar().currentMessage()
    assert QtWidgets.QApplication.overrideCursor() is None            # 모래시계가 남지 않음


# ---------- LLM (선택 기능) ----------
def test_window_works_without_llm_server(win):
    """서버가 없으면 LLM 버튼만 꺼지고 계산·탐색은 그대로 된다"""
    assert win.llm_ok is False
    assert not win.llm_parse_btn.isEnabled() and not win.llm_explain_btn.isEnabled()
    assert win.llm_settings_btn.isEnabled()
    assert "연결되지 않습니다" in win.llm_status.text()
    assert win.design is not None
    win.run_search()
    assert len(win.search["top"]) == 5 and not win.llm_explain_btn.isEnabled()
    win.llm_text.setPlainText("시야 9 mm 이상")
    win.llm_parse()                                    # 눌러도 아무 일도 없다
    win.llm_explain()
    assert win.constraint_edits["field_mm"][0].text() == "" and win.explain_label.text() == ""


def test_window_llm_parse_fills_conditions(qapp):
    answer = ('{"constraints": {"field_mm": {"min": 9}, "total_time_h": {"max": 0.5}, "pixel_um": {"max": 50}},'
              ' "weights": {"signal": 3}}')
    w = MainWindow(show_dialogs=False, llm_client=FakeLLM(answer))
    assert w.llm_ok and w.llm_parse_btn.isEnabled() and not w.llm_explain_btn.isEnabled()
    w.constraint_edits["magnification"][1].setText("3")          # 앞서 넣어 둔 조건은 지워진다
    w.weight_spins["field"].setValue(5)
    w.llm_text.setPlainText("시야 9 mm 이상, 30분 안에, 신호가 가장 중요")
    w.llm_parse()
    assert w.constraint_edits["field_mm"][0].text() == "9"
    assert w.constraint_edits["total_time_s"][1].text() == "0.5"
    assert w.constraint_edits["pixel_um"][1].text() == ""         # 말에 없는 숫자 50은 버림
    assert w.constraint_edits["magnification"][1].text() == ""
    assert w.weight_spins["signal"].value() == 3 and w.weight_spins["field"].value() == 1
    assert "말에 없는 숫자" in w.llm_status.text()
    assert w._constraints() == {"field_mm": {"min": 9.0}, "total_time_s": {"max": 1800.0}}
    assert w.search is None                                       # 탐색은 사용자가 직접 누른다
    w.close()


def test_window_llm_parse_failure_keeps_conditions(qapp):
    w = MainWindow(show_dialogs=False, llm_client=FakeLLM("JSON 아님"))
    w.constraint_edits["field_mm"][0].setText("7")
    w.llm_text.setPlainText("시야 9 mm 이상")
    w.llm_parse()
    assert "변환 실패" in w.llm_status.text()
    assert w.constraint_edits["field_mm"][0].text() == "7" and w.llm_parse_btn.isEnabled()
    w.close()


def test_window_llm_explain_checks_numbers(qapp):
    fake = FakeLLM()
    w = MainWindow(show_dialogs=False, llm_client=fake)
    w.constraint_edits["field_mm"][0].setText("9")
    w.run_search()
    assert w.llm_explain_btn.isEnabled()
    top = w.search["top"]
    fake.answer = f"시야 {top[1]['field_mm']:.2f} mm, 점수 {top[1]['score']:.3f}입니다."
    w.search_table.selectRow(1)
    w.llm_explain()
    assert w.explain_label.text().startswith("LLM 설명 (2위") and fake.answer in w.explain_label.text()
    assert "적용한 조건: 시야 (mm) 최소 9" in fake.calls[0] and "2위 조합" in fake.calls[0]
    assert top[0]["summary"] in fake.calls[0]
    fake.answer = "시야가 123.45 mm로 넓습니다."                   # 지어낸 숫자 → 글을 버린다
    w.llm_explain()
    assert "버렸습니다" in w.explain_label.text() and "123.45" in w.explain_label.text()
    assert "넓습니다" not in w.explain_label.text()
    w.run_search()                                                # 결과가 바뀌면 설명을 지운다
    assert w.explain_label.text() == ""
    w.close()


def test_window_llm_settings_saved(qapp):
    w = MainWindow(show_dialogs=False, llm_client=FakeLLM(ok=False))
    assert not w.llm_parse_btn.isEnabled()
    w.llm.ok = True                                               # 서버를 켠 뒤 다시 확인하는 상황
    w.llm_url_edit.setText("http://127.0.0.1:9999")
    w.llm_model_edit.setText("m:2")
    w.apply_llm_settings()
    assert (w.llm.url, w.llm.model) == ("http://127.0.0.1:9999", "m:2") and w.llm_parse_btn.isEnabled()
    assert llm.load_settings(main_window.SETTINGS_PATH) == {"ollama_url": "http://127.0.0.1:9999",
                                                            "ollama_model": "m:2"}
    w.close()


def test_window_llm_in_background(qapp):
    """실제 실행처럼 LLM 호출을 따로 돌려도(스레드) 결과가 화면에 반영된다"""
    w = MainWindow(show_dialogs=False, llm_client=FakeLLM('{"constraints": {"field_mm": {"min": 9}}}'))
    w.llm_threaded = True
    qapp.processEvents()               # 앞선 테스트 창들의 밀린 그림 그리기를 먼저 처리 (몇 초 걸릴 수 있음)
    w.llm_text.setPlainText("시야 9 mm 이상")
    w.llm_parse()
    deadline = time.time() + 30
    while w.constraint_edits["field_mm"][0].text() != "9" and time.time() < deadline:
        qapp.processEvents()                                      # 밀린 신호를 처리
    assert w.constraint_edits["field_mm"][0].text() == "9" and not w.llm_busy
    w.close()


# ---------- B-009 대화형 편집 ----------
def _gaps(w):
    return w.design.collection.gaps_mm


def _positions(w):
    return edit.positions(w.design.collection.gaps_mm)


def test_window_edit_table_position_gap_and_undo(win):
    assert win.edit_table.rowCount() == 5 and len(win.edit_rows) == 4       # 렌즈 4줄 + 슬릿 줄
    assert win.gaps is None and not win.undo_btn.isEnabled()
    start_field, start_gaps = win.design.collection.field_mm, list(_gaps(win))
    win.edit_rows[3][2].setValue(780.0)                  # L4 위치를 수치로 → 바로 다시 계산
    assert _gaps(win) == pytest.approx([74.9, 224.9, 250.0, 230.2])
    assert win.edit_rows[3][1].value() == pytest.approx(230.2)              # 간격 칸도 같이 바뀜
    assert win.design_table.item(2, 2).text().endswith("230.2")             # 결과 표도 새 값
    assert "직접 편집한 간격" in win.edit_table.item(4, 1).text()
    win.edit_rows[0][1].setValue(80.0)                   # 시료→L1 간격 → 뒤 렌즈가 같이 밀림
    assert _gaps(win) == pytest.approx([80.0, 224.9, 250.0, 230.2])
    assert win.edit_rows[3][2].value() == pytest.approx(785.1)
    assert len(win.undo_stack) == 2 and win.undo_btn.isEnabled()
    assert win.undo() and _gaps(win) == pytest.approx([74.9, 224.9, 250.0, 230.2])
    assert win.undo() and _gaps(win) == pytest.approx(start_gaps) and win.gaps is None
    assert win.design.collection.field_mm == pytest.approx(start_field)
    assert not win.undo() and not win.undo_btn.isEnabled()


def test_window_edit_insert_delete_replace(win):
    win.insert_combo.setCurrentIndex(win.insert_combo.findData("AC508-150-A"))
    win.insert_pos.setValue(400.0)
    assert win.insert_lens()
    assert win.design.lens_ids[2] == "AC508-150-A" and len(win.design.lens_ids) == 5
    assert len(win.lens_combos) == 5 and win.edit_table.rowCount() == 6     # 왼쪽 칸과 편집 표도 5장으로
    assert _positions(win) == pytest.approx([74.9, 299.8, 400.0, 549.8, 749.8])
    win.insert_pos.setValue(400.5)
    assert not win.insert_lens() and "겹칩니다" in win.statusBar().currentMessage()
    win.edit_table.setCurrentCell(2, 0)
    assert win.delete_lens() and len(win.design.lens_ids) == 4
    assert _gaps(win) == pytest.approx([74.9, 224.9, 250.0, 200.0])
    combo = win.edit_rows[0][0]                          # 교체: 간격을 직접 편집한 상태라 간격은 그대로
    combo.setCurrentIndex(combo.findData("AC508-100-A"))
    win._on_edit_lens(0)
    assert win.design.lens_ids[0] == "AC508-100-A" and _gaps(win)[0] == pytest.approx(74.9)
    assert win.lens_combos[0].currentData() == "AC508-100-A"
    assert win.reset_gaps() and win.gaps is None and _gaps(win)[0] == pytest.approx(100.0)
    for _ in range(4):
        assert win.undo()
    assert win.design.lens_ids == win.profile.collection.lenses and win.gaps is None
    win.edit_table.setCurrentCell(4, 0)                  # 슬릿 줄은 지울 수 없다
    assert not win.delete_lens()


def test_window_edit_failure_keeps_state(win, monkeypatch):
    before, design = win.applied, win.design

    def fail(*args, **kwargs):
        raise ValueError("상이 마지막 렌즈 앞에 생깁니다")
    monkeypatch.setattr(main_window, "compute_design", fail)     # 계산이 안 되는 편집을 흉내
    win.edit_rows[3][2].setValue(780.0)
    assert win.applied == before and win.design is design and win.undo_stack == []
    assert "계산하지 못했습니다" in win.statusBar().currentMessage()
    assert win.edit_rows[3][2].value() == pytest.approx(749.8)   # 표의 값도 앞 상태로 돌아옴


def test_window_drag_lens_on_ray_path(win):
    _, _, fig, canvas = win.figs[0]
    canvas.draw()
    z_l2 = _positions(win)[1]

    def event(name, z):
        # 수집 경로 그림의 (z, 0) → 화면 좌표. 끄는 동안 축이 새로 그려지므로 매번 지금 축을 쓴다
        x, y = fig.axes[1].transData.transform((z, 0.0))
        return MouseEvent(name, canvas, x, y, button=1)
    canvas.callbacks.process("button_press_event", event("button_press_event", z_l2 + 1.0))
    assert win.drag is not None and win.drag["index"] == 1
    xlim = fig.axes[1].get_xlim()
    for dz in (10.0, 20.0, 30.0):
        canvas.callbacks.process("motion_notify_event", event("motion_notify_event", z_l2 + dz))
        assert fig.axes[1].get_xlim() == pytest.approx(xlim)                # 끄는 동안 가로축 고정
    assert _positions(win) == pytest.approx([74.9, z_l2 + 30.0, 549.8, 749.8], abs=0.5)
    assert win.undo_stack == []                          # 끄는 중간 상태는 기록하지 않는다
    canvas.callbacks.process("button_release_event", event("button_release_event", z_l2 + 30.0))
    assert win.drag is None and len(win.undo_stack) == 1
    assert win.design_table.item(2, 2).text().split(", ")[1] == f"{_gaps(win)[1]:g}"   # 놓으면 표도 갱신
    assert win.undo() and _positions(win)[1] == pytest.approx(z_l2)
    # 렌즈가 없는 곳을 누르면 끌기가 시작되지 않는다
    canvas.callbacks.process("button_press_event", event("button_press_event", z_l2 + 100.0))
    assert win.drag is None


def test_window_goal_disabled_without_llm(win):
    assert not win.llm_ok and not win.goal_btn.isEnabled() and not win.proposal_btn.isEnabled()
    win.goal_text.setText("시야를 8 mm로")
    win.llm_propose()                                    # 눌러도 아무 일도 없다
    assert win.proposal_list.count() == 0
    win.edit_rows[3][2].setValue(780.0)                  # 편집·되돌리기는 LLM 없이 그대로 된다
    assert win.undo()


def test_window_goal_proposals_apply_and_undo(qapp):
    fake = FakeLLM('{"metric": "field_mm", "mode": "target", "value": 8}')
    w = MainWindow(show_dialogs=False, llm_client=fake)
    assert w.goal_btn.isEnabled()
    start = w.applied
    w.goal_text.setText("시야를 8 mm로")
    w.llm_propose()
    assert fake.calls == ["시야를 8 mm로"]
    assert w.proposal_list.count() == len(w.proposals) >= 1 and w.proposal_btn.isEnabled()
    assert "시야" in w.goal_status.text() and "8 mm" in w.goal_status.text()
    assert w.applied == start                            # 제안만 하고, 승인 전에는 바꾸지 않는다
    best = w.proposals[0]
    assert w.apply_proposal()
    assert w.design.lens_ids == best["lens_ids"]
    assert w.design.collection.field_mm == pytest.approx(best["values"]["field_mm"])   # 글의 숫자 = 계산값
    assert w.proposal_list.count() == 0 and w.goal_status.text().startswith("적용함")
    assert w.undo() and w.applied == start
    w.close()


def test_window_goal_rejects_invented_target(qapp):
    w = MainWindow(show_dialogs=False, llm_client=FakeLLM('{"metric": "field_mm", "mode": "target", "value": 9}'))
    w.goal_text.setText("시야를 8 mm로")
    w.llm_propose()
    assert w.proposal_list.count() == 0 and "말에 없는 숫자" in w.goal_status.text()
    w.llm.answer = '{"metric": "line_width_um", "mode": "decrease", "value": null}'
    w.goal_text.setText("라인을 더 가늘게")
    w.llm_propose()
    assert w.proposal_list.count() == 0 and "수정안이 없습니다" in w.goal_status.text()
    w.close()
