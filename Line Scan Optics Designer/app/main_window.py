"""메인 창: 왼쪽 = 프로필 선택·현재 조합·탐색 조건, 오른쪽 = 그림 4종·결과 표·프로필 편집·렌즈 재고.
광경로 탭 아래쪽 = 대화형 편집(렌즈 위치·간격·삽입·삭제·교체, 되돌리기, 말로 수정 요청).
LLM(로컬 Ollama)은 선택 기능: 서버가 없으면 LLM 버튼만 꺼지고 나머지는 그대로 동작한다.

계산은 전부 optics 패키지가 한다. 여기서는 입력을 모아 넘기고 결과를 표와 그림으로 보여 주기만 한다.
"""
from __future__ import annotations

import copy
import json
import threading
import time
from dataclasses import fields
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6 import QtCore, QtGui, QtWidgets

from optics import edit
from optics.design import compute_design
from optics.models import (Collection, Detector, Illumination, Laser, Lens, LensCatalog, Profile, Sample, Scan,
                           Spectrometer, load_catalog)
from optics.search import SearchCancelled, search_combinations

from . import llm, tables
from .figures import FIGURES, setup_matplotlib

BASE_DIR = Path(__file__).resolve().parent.parent      # 앱 폴더
PROFILE_DIR = BASE_DIR / "profiles"
CATALOG_PATH = PROFILE_DIR / "lens_catalog.json"
OUTPUT_DIR = BASE_DIR / "outputs"                      # PNG·CSV 기본 저장 위치
SETTINGS_PATH = BASE_DIR / "settings.json"             # LLM 서버 주소·모델 (git에 올리지 않는 파일)
PROGRESS_AFTER_S = 3.0                                 # 조합 탐색이 이 시간을 넘기면 진행 표시(취소 가능)를 띄움

# 프로필 편집 표: (JSON 구역 이름, 화면 이름, 데이터 모델)
SECTIONS = [("laser", "레이저", Laser), ("illumination", "조명", Illumination),
            ("collection", "수집 렌즈", Collection), ("spectrometer", "분광기", Spectrometer),
            ("detector", "검출기", Detector), ("sample", "시료", Sample), ("scan", "측정", Scan)]
KEY_DESC = {
    "wavelength_nm": "파장 (nm)", "power_w": "출력 (W)", "beam_diameter_mm": "빔 지름 1/e² (mm)",
    "divergence_mrad": "발산 전각 (mrad), 0 = 회절 한계",
    "expander_magnifications": "익스팬더 배율 목록 (첫 값이 기본)",
    "expander_lenses_mm": "배율마다 익스팬더 렌즈 [f1, f2] (mm)",
    "galvo_mirror_mm": "갈바노 거울 [세로, 가로] (mm)", "galvo_scan_deg": "쓰는 광학 스캔 전각 (°), null = 정지",
    "galvo_incidence_deg": "갈바노 입사각 (°)", "cylindrical_f_mm": "원통형 렌즈 초점거리 (mm)",
    "cylindrical_diameter_mm": "원통형 렌즈 지름 (mm)",
    "galvo_to_sample_lens_mm": "갈바노–시료부 렌즈 거리 (mm), null = 시료부 렌즈 f",
    "cyl_to_sample_lens_mm": "원통형 렌즈–시료부 렌즈 거리 (mm), null = 갈바노 바로 뒤",
    "usable_level": "쓸 만한 가운데 기준 (0~1 또는 \"1/e\")", "galvo_model": "갈바노 모델",
    "galvo_reflectance": "갈바노 반사율", "galvo_max_beam_mm": "갈바노 허용 최대 빔 (mm)",
    "galvo_max_mech_deg": "최대 기계각 ± (°)", "galvo_input_v": "입력 전압 ± (V)",
    "galvo_v_per_deg": "지금 쓰는 V/° 설정", "galvo_v_per_deg_options": "고를 수 있는 V/° 설정",
    "galvo_beam_scan_limits": "[빔 지름 이하(mm), +광학각, -광학각] 목록",
    "expander_lens_diameters_mm": "배율마다 익스팬더 렌즈 지름 [L1, L2] (mm) 실측값, null = 모름 (그림용)",
    "laser_to_galvo_mm": "레이저–갈바노 거리 (mm) 실측값, null = 그림용 간격",
    "lenses": "수집 렌즈 id (시료 쪽부터)", "gaps_mm": "간격 (mm) [시료→L1, L1→L2 …], null = 4f",
    "f_number": "F수", "focal_length_mm": "초점거리 (mm)", "grating_lines_per_mm": "격자 (줄/mm)",
    "slit_width_um": "슬릿 폭 (µm)", "center_shift_cm": "가운데 라만 이동 (cm⁻¹)",
    "slit_height_mm": "슬릿 높이 (mm), null = 모름", "magnification": "분광기 배율 (슬릿 → 검출기)",
    "order": "회절 차수", "deviation_deg": "편향각 (°), 0 = Littrow 근사", "model": "모델",
    "pixels_spectral": "픽셀 수 (분광 방향)", "pixels_spatial": "픽셀 수 (슬릿 방향)", "pixel_um": "픽셀 크기 (µm)",
    "binning_options": "쓸 수 있는 binning", "min_exposure_s": "최소 노출 (s)", "readout_s": "읽기 시간 (s)",
    "max_intensity_w_cm2": "허용 면적당 세기 (W/cm²), null = 모름", "area_mm": "측정 면적 [가로, 세로] (mm)",
    "exposure_s": "기본 노출 (s)", "step_um": "스캔 스텝 (µm), null = 시료 픽셀",
    "line_overhead_s": "줄마다 고정 시간 (s)", "exposure_mode": "노출 모드 (same_snr / same_exposure)",
    "reference_lenses": "기준 조합 (렌즈 id)", "reference_binning": "기준 binning",
}
LENS_COLUMNS = [("id", "품번 (id)"), ("f_mm", "초점거리 (mm)"), ("diameter_mm", "지름 (mm)"),
                ("quantity", "수량"), ("ravg", "면 반사율"), ("air_glass_surfaces", "공기-유리 면 수"),
                ("bfl_mm", "BFL (mm)"), ("ar_range_nm", "AR 범위 (nm)"), ("maker", "제조사"), ("kind", "종류")]
TEXT_KEYS = {"id", "maker", "kind", "model", "galvo_model", "exposure_mode"}   # 글자 그대로 받는 칸
# 탐색 조건: (화면 이름, 결과 열 이름, 화면 단위 → 계산 단위로 바꾸는 곱)
CONSTRAINTS = [("시야 (mm)", "field_mm", 1.0), ("시료 픽셀 (µm)", "pixel_um", 1.0),
               ("총 길이 (mm)", "total_length_mm", 1.0), ("배율", "magnification", 1.0),
               ("측정 시간 (h)", "total_time_s", 3600.0)]
WEIGHTS = [("신호", "signal"), ("시야", "field"), ("해상도", "resolution"), ("균일도", "uniformity"),
           ("측정 시간", "time")]


def _to_text(key, value) -> str:
    """값 → 표에 적을 글자. 숫자·목록·null은 JSON 표기"""
    if key in TEXT_KEYS and isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _from_text(key, text: str):
    """표의 글자 → 값. 빈 칸은 null. JSON으로 읽히지 않으면 글자 그대로"""
    text = text.strip()
    if key in TEXT_KEYS:
        return text
    if text == "":
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _card(title: str):
    """제목 있는 테두리 상자. 반환 (상자, 안쪽 배치)"""
    frame = QtWidgets.QFrame()
    frame.setObjectName("Card")
    lay = QtWidgets.QVBoxLayout(frame)
    lay.setContentsMargins(10, 8, 10, 10)
    lay.setSpacing(6)
    label = QtWidgets.QLabel(title)
    label.setObjectName("CardTitle")
    lay.addWidget(label)
    return frame, lay


def _hint(text: str):
    label = QtWidgets.QLabel(text)
    label.setObjectName("Hint")
    label.setWordWrap(True)
    return label


def _table(headers: list, editable: bool = False):
    t = QtWidgets.QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setAlternatingRowColors(True)
    t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
    if not editable:
        t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    t.horizontalHeader().setStretchLastSection(True)
    return t


def _fill(table, rows: list, readonly_columns=()):
    table.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            item = QtWidgets.QTableWidgetItem(text)
            if j in readonly_columns:
                # 이 칸만 고치지 못하게: 편집 가능 표시를 뺀다 (& ~ : 비트 끄기)
                item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
            table.setItem(i, j, item)
    table.resizeColumnsToContents()


class MainWindow(QtWidgets.QMainWindow):
    llm_done = QtCore.Signal(object, object)  # (끝나면 부를 함수, 결과): LLM 작업 → 화면 쪽으로 넘기는 신호

    def __init__(self, show_dialogs: bool = True, llm_client=None):
        super().__init__()
        self.show_dialogs = show_dialogs      # False면 오류 창을 띄우지 않고 상태줄에만 적음 (화면 캡처용)
        self.llm_threaded = show_dialogs      # False면 LLM 호출을 그 자리에서 기다림 (테스트·화면 캡처용)
        settings = llm.load_settings(SETTINGS_PATH)
        # llm_client: 테스트에서 가짜를 넣는 자리. 안 주면 설정의 Ollama 서버
        self.llm = llm_client or llm.OllamaClient(settings["ollama_url"], settings["ollama_model"])
        self.llm_ok = False       # 서버와 모델이 확인됐는지
        self.llm_busy = False     # LLM 답을 기다리는 중인지
        self.llm_done.connect(self._on_llm_done)
        self.setWindowTitle("Line Scan Optics Designer")
        self.resize(1560, 940)
        setup_matplotlib()
        self.catalog = load_catalog(CATALOG_PATH)
        self.raw = None           # 프로필 JSON 원본 (메모 "_" 키 보존용)
        self.profile = None
        self.profile_path = None
        self.design = None
        self.search = None
        self.gaps = None          # 직접 편집한 간격 [시료→L1, L1→L2 …]. None = 자동(프로필 간격 또는 4f)
        self.applied = None       # 지금 그림에 반영된 상태 (렌즈 id 목록, 간격 또는 None, 익스팬더 배율)
        self.undo_stack = []      # 되돌리기용: 바뀌기 전 상태를 차례로 쌓아 둔다
        self.drag = None          # 광경로 그림에서 렌즈를 끄는 동안의 정보
        self.proposals = []       # 말로 한 수정 요청에 대한 수정안 (optics.edit.propose_changes 결과)
        self._build()
        paths = self._profile_paths()
        if paths:
            self.load_profile_file(paths[0])
        self.check_llm()

    # ---------- 화면 만들기 ----------
    def _build(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        title = QtWidgets.QFrame()
        title.setObjectName("Title")
        tl = QtWidgets.QHBoxLayout(title)
        tl.setContentsMargins(14, 8, 14, 8)
        tl.addWidget(QtWidgets.QLabel("Line Scan Optics Designer"))
        sub = QtWidgets.QLabel("라인스캔 분광 이미징 광학계 설계")
        sub.setObjectName("TitleSub")
        tl.addWidget(sub)
        tl.addStretch(1)
        root.addWidget(title)

        body = QtWidgets.QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        root.addLayout(body, 1)
        body.addWidget(self._build_side())
        self.tabs = QtWidgets.QTabWidget()
        wrap = QtWidgets.QVBoxLayout()
        wrap.setContentsMargins(10, 10, 10, 10)
        wrap.addWidget(self.tabs)
        body.addLayout(wrap, 1)

        self.figs = []
        for name, draw in FIGURES:
            self.tabs.addTab(self._build_figure_tab(name, draw), name)
        self.tabs.addTab(self._build_result_tab(), "결과 표")
        self.tabs.addTab(self._build_profile_tab(), "프로필 편집")
        self.tabs.addTab(self._build_catalog_tab(), "렌즈 재고")
        self.statusBar().showMessage("준비")

    def _build_side(self):
        side = QtWidgets.QWidget()
        side.setObjectName("Side")
        lay = QtWidgets.QVBoxLayout(side)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        card, cl = _card("장비 프로필")
        self.profile_combo = QtWidgets.QComboBox()
        self.profile_combo.activated.connect(self._on_profile_chosen)   # 사용자가 골랐을 때만 불림
        cl.addWidget(self.profile_combo)
        self.profile_name = _hint("")
        cl.addWidget(self.profile_name)
        lay.addWidget(card)

        card, cl = _card("현재 조합")
        self.lens_form = QtWidgets.QFormLayout()
        self.lens_form.setContentsMargins(0, 0, 0, 0)
        self.lens_combos = []
        cl.addLayout(self.lens_form)
        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        self.expander_combo = QtWidgets.QComboBox()
        self.binning_combo = QtWidgets.QComboBox()
        form.addRow("익스팬더", self.expander_combo)
        form.addRow("binning", self.binning_combo)
        cl.addLayout(form)
        cl.addWidget(_hint("간격: 프로필의 조합과 같으면 프로필 간격, 다른 조합이면 4f. "
                           "광경로 탭에서 위치·간격을 직접 바꿀 수 있습니다"))
        btn = QtWidgets.QPushButton("계산")
        btn.setObjectName("Primary")
        btn.clicked.connect(self.compute)
        cl.addWidget(btn)
        lay.addWidget(card)

        card, cl = _card("조합 탐색 조건")
        grid = QtWidgets.QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.addWidget(_hint("최소"), 0, 1)
        grid.addWidget(_hint("최대"), 0, 2)
        self.constraint_edits = {}
        for i, (label, key, _) in enumerate(CONSTRAINTS, start=1):
            grid.addWidget(QtWidgets.QLabel(label), i, 0)
            pair = []
            for j in (1, 2):
                edit = QtWidgets.QLineEdit()
                edit.setPlaceholderText("제한 없음")
                grid.addWidget(edit, i, j)
                pair.append(edit)
            self.constraint_edits[key] = pair
        cl.addLayout(grid)
        cl.addWidget(_hint("순위 가중치 (0 = 안 봄)"))
        wgrid = QtWidgets.QGridLayout()
        wgrid.setContentsMargins(0, 0, 0, 0)
        self.weight_spins = {}
        for i, (label, key) in enumerate(WEIGHTS):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(0.0, 10.0)
            spin.setSingleStep(0.5)
            spin.setValue(1.0)
            self.weight_spins[key] = spin
            # divmod(i, 2): 몫과 나머지 → 두 칸씩 줄을 바꿔 놓는다
            r, c = divmod(i, 2)
            wgrid.addWidget(QtWidgets.QLabel(label), r, 2 * c)
            wgrid.addWidget(spin, r, 2 * c + 1)
        self.top_spin = QtWidgets.QSpinBox()
        self.top_spin.setRange(1, 100)
        self.top_spin.setValue(5)
        wgrid.addWidget(QtWidgets.QLabel("상위 개수"), 2, 2)
        wgrid.addWidget(self.top_spin, 2, 3)
        cl.addLayout(wgrid)
        cl.addWidget(_hint("재고 수집 렌즈 4장(4f 간격) × 프로필의 익스팬더 배율 전부, binning은 위에서 고른 값"))
        btn = QtWidgets.QPushButton("조합 탐색")
        btn.setObjectName("Primary")
        btn.clicked.connect(self.run_search)
        cl.addWidget(btn)
        lay.addWidget(card)

        card, cl = _card("말로 조건 넣기 (LLM, 선택)")
        self.llm_status = _hint("")
        cl.addWidget(self.llm_status)
        self.llm_text = QtWidgets.QPlainTextEdit()
        self.llm_text.setPlaceholderText("예: 시야 9 mm 이상, 총 길이 900 mm 이하, 신호가 가장 중요")
        self.llm_text.setFixedHeight(64)
        cl.addWidget(self.llm_text)
        self.llm_parse_btn = QtWidgets.QPushButton("조건·가중치로 변환")
        self.llm_parse_btn.clicked.connect(self.llm_parse)
        cl.addWidget(self.llm_parse_btn)
        cl.addWidget(_hint("변환한 값은 위 조건 칸에 채워집니다. 확인한 뒤 \"조합 탐색\"을 누르세요. "
                           "조건 숫자는 말에 있는 값만 받습니다."))
        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        self.llm_url_edit = QtWidgets.QLineEdit(self.llm.url)
        self.llm_model_edit = QtWidgets.QLineEdit(self.llm.model)
        form.addRow("서버", self.llm_url_edit)
        form.addRow("모델", self.llm_model_edit)
        cl.addLayout(form)
        self.llm_settings_btn = QtWidgets.QPushButton("연결 확인 · 설정 저장")
        self.llm_settings_btn.clicked.connect(self.apply_llm_settings)
        cl.addWidget(self.llm_settings_btn)
        lay.addWidget(card)
        lay.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setWidget(side)
        scroll.setFixedWidth(350)
        return scroll

    def _build_figure_tab(self, name, draw):
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(8, 8, 8, 8)
        fig = Figure(dpi=100)
        canvas = FigureCanvasQTAgg(fig)
        index = len(self.figs)
        self.figs.append((name, draw, fig, canvas))
        # 창 크기가 바뀌면 글자·여백을 새 크기에 맞게 다시 그린다
        canvas.mpl_connect("resize_event", lambda event: self._draw_figure(index))
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        btn = QtWidgets.QPushButton("PNG 저장")
        btn.clicked.connect(lambda: self._ask_save_figure(index))
        row.addWidget(btn)
        lay.addLayout(row)
        lay.addWidget(canvas, 1)
        if index == 0:            # 광경로 탭에만 대화형 편집을 붙인다
            canvas.mpl_connect("button_press_event", self._on_ray_press)
            canvas.mpl_connect("motion_notify_event", self._on_ray_motion)
            canvas.mpl_connect("button_release_event", self._on_ray_release)
            lay.addWidget(self._build_edit_panel())
        return page

    def _build_edit_panel(self):
        """광경로 탭 아래: 왼쪽 = 수집 렌즈 표(교체·간격·위치)와 삽입·삭제·되돌리기, 오른쪽 = 말로 수정 요청"""
        panel = QtWidgets.QWidget()
        panel.setFixedHeight(252)
        lay = QtWidgets.QHBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)

        card, cl = _card("수집 렌즈 편집 — 그림(수집 경로)의 렌즈를 좌우로 끌거나 아래 값을 바꾸면 바로 다시 계산")
        self.edit_table = _table(["요소", "렌즈 (재고에서 교체)", "앞 요소와 간격 (mm)", "시료에서 위치 (mm)"])
        self.edit_table.verticalHeader().setDefaultSectionSize(26)     # 줄 높이: 렌즈 4장 + 슬릿 줄이 한 번에 보이게
        self.edit_rows = []       # 줄마다 (렌즈 고르는 칸, 간격 칸, 위치 칸)
        cl.addWidget(self.edit_table, 1)
        row = QtWidgets.QHBoxLayout()
        self.insert_combo = QtWidgets.QComboBox()
        self.insert_combo.setMinimumWidth(170)
        row.addWidget(self.insert_combo)
        row.addWidget(QtWidgets.QLabel("위치 (mm)"))
        self.insert_pos = QtWidgets.QDoubleSpinBox()
        self.insert_pos.setRange(edit.MIN_GAP_MM, 100000.0)
        self.insert_pos.setDecimals(1)
        self.insert_pos.setValue(100.0)
        row.addWidget(self.insert_pos)
        btn = QtWidgets.QPushButton("이 위치에 삽입")
        btn.clicked.connect(self.insert_lens)
        row.addWidget(btn)
        btn = QtWidgets.QPushButton("선택한 렌즈 삭제")
        btn.setObjectName("Danger")
        btn.clicked.connect(self.delete_lens)
        row.addWidget(btn)
        row.addStretch(1)
        btn = QtWidgets.QPushButton("4f 간격으로")
        btn.clicked.connect(self.reset_gaps)
        row.addWidget(btn)
        self.undo_btn = QtWidgets.QPushButton("되돌리기")
        self.undo_btn.clicked.connect(self.undo)
        row.addWidget(self.undo_btn)
        cl.addLayout(row)
        lay.addWidget(card, 3)

        card, cl = _card("말로 수정 요청 (LLM, 선택)")
        row = QtWidgets.QHBoxLayout()
        self.goal_text = QtWidgets.QLineEdit()
        self.goal_text.setPlaceholderText("예: 시야를 8 mm로 / 라인을 더 가늘게")
        row.addWidget(self.goal_text, 1)
        self.goal_btn = QtWidgets.QPushButton("수정안 제안")
        self.goal_btn.clicked.connect(self.llm_propose)
        row.addWidget(self.goal_btn)
        cl.addLayout(row)
        self.proposal_list = QtWidgets.QListWidget()
        self.proposal_list.setWordWrap(True)
        cl.addWidget(self.proposal_list, 1)
        row = QtWidgets.QHBoxLayout()
        self.goal_status = _hint("LLM은 무엇을 어느 쪽으로 바꿀지만 정하고, 수정안의 숫자는 전부 계산값입니다")
        row.addWidget(self.goal_status, 1)
        self.proposal_btn = QtWidgets.QPushButton("선택한 수정안 적용")
        self.proposal_btn.setEnabled(False)
        self.proposal_btn.clicked.connect(self.apply_proposal)
        row.addWidget(self.proposal_btn)
        cl.addLayout(row)
        lay.addWidget(card, 2)
        return panel

    def _build_result_tab(self):
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(8, 8, 8, 8)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        lay.addWidget(split)

        top = QtWidgets.QWidget()
        tl = QtWidgets.QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        self.design_label = QtWidgets.QLabel("현재 조합")
        self.design_label.setObjectName("CardTitle")
        row.addWidget(self.design_label)
        row.addStretch(1)
        btn = QtWidgets.QPushButton("CSV 저장")
        btn.clicked.connect(lambda: self._ask_save_csv("design"))
        row.addWidget(btn)
        tl.addLayout(row)
        self.design_table = _table(tables.DESIGN_HEADERS)
        tl.addWidget(self.design_table)
        split.addWidget(top)

        bottom = QtWidgets.QWidget()
        bl = QtWidgets.QVBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        self.search_label = QtWidgets.QLabel("조합 탐색 결과 — 왼쪽에서 조건을 넣고 \"조합 탐색\"을 누르세요")
        self.search_label.setObjectName("CardTitle")
        row.addWidget(self.search_label)
        row.addStretch(1)
        btn = QtWidgets.QPushButton("선택한 줄을 현재 조합으로")
        btn.clicked.connect(self.use_selected_row)
        row.addWidget(btn)
        self.llm_explain_btn = QtWidgets.QPushButton("추천 이유 설명 (LLM)")
        self.llm_explain_btn.clicked.connect(self.llm_explain)
        row.addWidget(self.llm_explain_btn)
        btn = QtWidgets.QPushButton("CSV 저장 (통과한 전부)")
        btn.clicked.connect(lambda: self._ask_save_csv("search"))
        row.addWidget(btn)
        bl.addLayout(row)
        self.search_table = _table(tables.SEARCH_HEADERS)
        self.search_table.doubleClicked.connect(lambda _: self.use_selected_row())
        # 줄을 고르면 그 줄의 장단점 문장을 표 아래에 보여 준다 (표에서는 맨 오른쪽 열이라 가려질 수 있음)
        self.search_table.itemSelectionChanged.connect(self._show_summary)
        bl.addWidget(self.search_table)
        self.summary_label = QtWidgets.QLabel("")
        self.summary_label.setWordWrap(True)
        bl.addWidget(self.summary_label)
        self.explain_label = QtWidgets.QLabel("")       # LLM 추천 이유 (숫자 대조를 통과한 글만)
        self.explain_label.setWordWrap(True)
        self.explain_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        bl.addWidget(self.explain_label)
        split.addWidget(bottom)
        split.setSizes([520, 300])
        return page

    def _build_profile_tab(self):
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(8, 8, 8, 8)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("프로필 이름"))
        self.name_edit = QtWidgets.QLineEdit()
        row.addWidget(self.name_edit, 1)
        lay.addLayout(row)
        lay.addWidget(_hint("값 칸만 고칩니다. 숫자·목록은 JSON 표기 그대로 ([1, 2], null = 모름). "
                            "\"적용\"을 누르면 검증한 뒤 다시 계산하고, \"저장\"을 눌러야 파일에 씁니다."))
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.profile_table = _table(["구분", "항목", "설명", "값"], editable=True)
        split.addWidget(self.profile_table)

        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(8, 0, 0, 0)
        label = QtWidgets.QLabel("필터")
        label.setObjectName("CardTitle")
        rl.addWidget(label)
        self.filter_table = _table(["이름", "투과율"], editable=True)
        rl.addWidget(self.filter_table)
        row = QtWidgets.QHBoxLayout()
        btn = QtWidgets.QPushButton("필터 추가")
        btn.clicked.connect(lambda: self._add_row(self.filter_table, ["새 필터", "1.0"]))
        row.addWidget(btn)
        btn = QtWidgets.QPushButton("선택한 필터 삭제")
        btn.setObjectName("Danger")
        btn.clicked.connect(lambda: self._remove_row(self.filter_table))
        row.addWidget(btn)
        rl.addLayout(row)
        split.addWidget(right)
        split.setSizes([820, 300])
        lay.addWidget(split, 1)

        row = QtWidgets.QHBoxLayout()
        btn = QtWidgets.QPushButton("프로필 삭제…")
        btn.setObjectName("Danger")
        btn.clicked.connect(self._delete_profile_clicked)
        row.addWidget(btn)
        row.addStretch(1)
        btn = QtWidgets.QPushButton("적용")
        btn.setObjectName("Primary")
        btn.clicked.connect(self.apply_profile_edits)
        row.addWidget(btn)
        btn = QtWidgets.QPushButton("저장")
        btn.clicked.connect(self._save_profile_clicked)
        row.addWidget(btn)
        btn = QtWidgets.QPushButton("새 프로필로 저장…")
        btn.clicked.connect(self._save_profile_as_clicked)
        row.addWidget(btn)
        lay.addLayout(row)
        return page

    def _build_catalog_tab(self):
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addWidget(_hint("렌즈 값은 제조사 사이트에서 확인한 것만 적습니다. 모르는 값은 빈 칸(null)으로 둡니다. "
                            "수량은 조합 탐색에서 같은 렌즈를 몇 장까지 쓸지에 쓰입니다 (빈 칸 = 제한 없음)."))
        self.catalog_table = _table([label for _, label in LENS_COLUMNS], editable=True)
        lay.addWidget(self.catalog_table, 1)
        row = QtWidgets.QHBoxLayout()
        btn = QtWidgets.QPushButton("렌즈 추가")
        btn.clicked.connect(lambda: self._add_row(self.catalog_table, [""] * len(LENS_COLUMNS)))
        row.addWidget(btn)
        btn = QtWidgets.QPushButton("선택한 렌즈 삭제")
        btn.setObjectName("Danger")
        btn.clicked.connect(lambda: self._remove_row(self.catalog_table))
        row.addWidget(btn)
        row.addStretch(1)
        btn = QtWidgets.QPushButton("적용")
        btn.setObjectName("Primary")
        btn.clicked.connect(self.apply_catalog_edits)
        row.addWidget(btn)
        btn = QtWidgets.QPushButton("저장")
        btn.clicked.connect(self._save_catalog_clicked)
        row.addWidget(btn)
        lay.addLayout(row)
        self._fill_catalog_table()
        return page

    # ---------- 공통 ----------
    def _error(self, text: str):
        self.statusBar().showMessage("오류: " + text)
        if self.show_dialogs:
            QtWidgets.QMessageBox.warning(self, "오류", text)

    @staticmethod
    def _add_row(table, texts):
        r = table.rowCount()
        table.insertRow(r)
        for j, text in enumerate(texts):
            table.setItem(r, j, QtWidgets.QTableWidgetItem(text))
        table.setCurrentCell(r, 0)

    @staticmethod
    def _remove_row(table):
        r = table.currentRow()
        if r >= 0:
            table.removeRow(r)

    @staticmethod
    def _cell(table, r, c) -> str:
        item = table.item(r, c)
        return item.text() if item is not None else ""

    def _profile_paths(self) -> list:
        return sorted(p for p in PROFILE_DIR.glob("*.json") if p.name != CATALOG_PATH.name)

    # ---------- 프로필 ----------
    def load_profile_file(self, path):
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            profile = Profile.from_dict(raw)
            profile.check_lenses(self.catalog)
        except (ValueError, KeyError, OSError) as e:
            self._error(f"프로필을 읽지 못했습니다 ({Path(path).name}): {e}")
            return
        self.raw, self.profile, self.profile_path = raw, profile, Path(path)
        self.search = None
        self._reset_edit_state()
        self._refresh_profile_combo()
        self._fill_design_controls()
        self._fill_profile_table()
        self._fill_search_table()
        self.compute()

    def _refresh_profile_combo(self):
        self.profile_combo.clear()
        for p in self._profile_paths():
            self.profile_combo.addItem(p.name, str(p))     # 둘째 값(경로)은 항목에 붙여 두는 자료
        i = self.profile_combo.findData(str(self.profile_path))
        if i >= 0:
            self.profile_combo.setCurrentIndex(i)
        self.profile_name.setText(self.profile.name)

    def _on_profile_chosen(self, index):
        self.load_profile_file(self.profile_combo.itemData(index))

    def _fill_design_controls(self, lens_ids=None, expander=None):
        """현재 조합 칸을 프로필·재고에 맞게 채운다. lens_ids, expander를 주면 그 값을 고른다."""
        ids = list(lens_ids) if lens_ids is not None else list(self.profile.collection.lenses)
        while self.lens_form.rowCount():
            self.lens_form.removeRow(0)
        self.lens_combos = []
        for i, lens_id in enumerate(ids):
            combo = QtWidgets.QComboBox()
            for lens in self.catalog.lenses.values():
                combo.addItem(f"{lens.id}  (f {lens.f_mm:g})", lens.id)
            combo.setCurrentIndex(max(0, combo.findData(lens_id)))
            self.lens_form.addRow(f"L{i + 1}", combo)
            self.lens_combos.append(combo)
        mags = self.profile.illumination.expander_magnifications
        self.expander_combo.clear()
        for m in mags:
            self.expander_combo.addItem(f"{m:g}×", m)
        if expander is not None and expander in mags:
            self.expander_combo.setCurrentIndex(mags.index(expander))
        keep = self.binning_combo.currentData()
        opts = self.profile.detector.binning_options
        default = keep if keep in opts else (self.profile.scan.reference_binning or opts[0])
        self.binning_combo.clear()
        for b in opts:
            self.binning_combo.addItem(str(b), b)
        if default in opts:
            self.binning_combo.setCurrentIndex(opts.index(default))
        self.insert_combo.clear()
        for lens in self.catalog.lenses.values():
            self.insert_combo.addItem(f"{lens.id}  (f {lens.f_mm:g})", lens.id)

    def _fill_profile_table(self):
        rows = []
        self._profile_keys = []           # 표의 줄마다 (구역, 항목)
        for section, label, cls in SECTIONS:
            obj = getattr(self.profile, section)
            for f in fields(cls):         # fields: 데이터 모델의 항목 목록
                rows.append([label, f.name, KEY_DESC.get(f.name, ""), _to_text(f.name, getattr(obj, f.name))])
                self._profile_keys.append((section, f.name))
        _fill(self.profile_table, rows, readonly_columns=(0, 1, 2))
        self._profile_texts = [r[3] for r in rows]      # 고친 칸만 찾으려고 처음 글자를 기억
        self.name_edit.setText(self.profile.name)
        _fill(self.filter_table, [[f.name, f"{f.transmission:g}"] for f in self.profile.filters])

    def apply_profile_edits(self) -> bool:
        """프로필 편집 표의 값을 검증해 반영하고 다시 계산. 성공하면 True"""
        raw = copy.deepcopy(self.raw)     # 깊은 복사: 검증에 실패해도 원본이 안 바뀌게
        raw["name"] = self.name_edit.text().strip()
        for r, (section, key) in enumerate(self._profile_keys):
            text = self._cell(self.profile_table, r, 3)
            if text != self._profile_texts[r] or key in raw.get(section, {}):
                raw.setdefault(section, {})[key] = _from_text(key, text)
        raw["filters"] = []
        for r in range(self.filter_table.rowCount()):
            raw["filters"].append({"name": self._cell(self.filter_table, r, 0).strip(),
                                   "transmission": _from_text("transmission", self._cell(self.filter_table, r, 1))})
        try:
            if not raw["name"]:
                raise ValueError("프로필 이름이 비어 있습니다")
            profile = Profile.from_dict(raw)
            profile.check_lenses(self.catalog)
        except (ValueError, TypeError) as e:
            self._error(f"프로필 값이 맞지 않습니다: {e}")
            return False
        self.raw, self.profile = raw, profile
        self.search = None
        self._reset_edit_state()
        self.profile_name.setText(profile.name)
        self._fill_design_controls()
        self._fill_profile_table()
        self._fill_search_table()
        self.compute()
        return True

    def save_profile(self, path):
        """지금 프로필(적용된 값)을 JSON으로 저장. 메모("_" 키)는 그대로 둔다."""
        Path(path).write_text(json.dumps(self.raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self.profile_path = Path(path)
        self._refresh_profile_combo()
        self.statusBar().showMessage(f"프로필 저장: {path}")

    def _save_profile_clicked(self):
        if self.apply_profile_edits():
            self.save_profile(self.profile_path)

    def _save_profile_as_clicked(self):
        if not self.apply_profile_edits():
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "새 프로필로 저장", str(PROFILE_DIR), "JSON (*.json)")
        if path:
            self.save_profile(path)

    def delete_profile(self) -> bool:
        """지금 프로필의 파일을 지우고 남은 프로필을 연다. 하나 남은 프로필은 지우지 않는다. 성공하면 True"""
        path = self.profile_path
        others = [p for p in self._profile_paths() if p.resolve() != path.resolve()]   # resolve: 절대 경로로
        if not others:
            self._error("프로필이 하나뿐이라 지울 수 없습니다")
            return False
        try:
            path.unlink()                 # unlink: 파일 삭제
        except OSError as e:
            self._error(f"프로필을 지우지 못했습니다 ({path.name}): {e}")
            return False
        for p in others:                  # 읽히는 첫 프로필을 연다
            self.load_profile_file(p)
            if self.profile_path == p:
                break
        else:                             # for … else: 중간에 break 없이 다 돌았을 때 (읽히는 프로필이 없음)
            self._refresh_profile_combo()
        self.statusBar().showMessage(f"프로필 삭제: {path.name}")
        return True

    def _delete_profile_clicked(self):
        if self.profile_path is None:
            return
        buttons = QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No
        answer = QtWidgets.QMessageBox.question(
            self, "프로필 삭제",
            f"프로필 파일 \"{self.profile_path.name}\"을(를) 지울까요?\n지운 파일은 되돌릴 수 없습니다.",
            buttons, QtWidgets.QMessageBox.No)        # 마지막 값: 기본으로 선택된 버튼 (아니오)
        if answer == QtWidgets.QMessageBox.Yes:
            self.delete_profile()

    # ---------- 렌즈 재고 ----------
    def _fill_catalog_table(self):
        rows = [[_to_text(key, getattr(lens, key)) if getattr(lens, key) is not None else ""
                 for key, _ in LENS_COLUMNS] for lens in self.catalog.lenses.values()]
        _fill(self.catalog_table, rows)

    def apply_catalog_edits(self) -> bool:
        """렌즈 재고 표를 검증해 반영 (추가·삭제 포함). 성공하면 True"""
        try:
            lenses = []
            for r in range(self.catalog_table.rowCount()):
                data = {key: _from_text(key, self._cell(self.catalog_table, r, c))
                        for c, (key, _) in enumerate(LENS_COLUMNS)}
                if data["air_glass_surfaces"] is None:
                    del data["air_glass_surfaces"]         # 빈 칸이면 기본값(2)을 쓴다
                lenses.append(Lens(**data))
            catalog = LensCatalog(lenses, self.catalog.notes)
            if self.profile is not None:
                self.profile.check_lenses(catalog)
        except (ValueError, TypeError) as e:
            self._error(f"렌즈 재고 값이 맞지 않습니다: {e}")
            return False
        self.catalog = catalog
        self.search = None
        self._fill_catalog_table()
        if self.profile is not None:
            current = [c.currentData() for c in self.lens_combos]
            ok = all(i in catalog.lenses for i in current)
            gaps = self.gaps if ok else None      # 쓰던 렌즈가 재고에서 빠지면 프로필 조합·자동 간격으로
            self._reset_edit_state()              # 되돌리기 기록에 없어진 렌즈가 남지 않게 비운다
            self.gaps = gaps
            self._fill_design_controls(current if ok else None, self.expander_combo.currentData())
            self._fill_search_table()
            self.compute()
        return True

    def _save_catalog_clicked(self):
        if self.apply_catalog_edits():
            self.catalog.save(CATALOG_PATH)
            self.statusBar().showMessage(f"렌즈 재고 저장: {CATALOG_PATH}")

    # ---------- 계산 ----------
    def compute(self) -> bool:
        """왼쪽 "현재 조합" 칸의 값으로 계산 → 그림 4종과 요약 표 갱신. 성공하면 True"""
        if self.profile is None:
            return False
        ids = [c.currentData() for c in self.lens_combos]
        return self._apply_state(ids, self.gaps, self.expander_combo.currentData())

    def _apply_state(self, ids, gaps, expander, record: bool = True, quick: bool = False,
                     quiet: bool = False) -> bool:
        """상태(렌즈, 간격, 익스팬더)를 계산해 화면에 반영한다. 계산이 안 되면 앞 상태 그대로 두고 False.
        record: 앞 상태를 되돌리기 기록에 쌓을지,
        quick: 끄는 중 — 광경로 그림만 다시 그리고 느린 계산(시야를 채우는 갈바노 각)은 건너뜀. 놓을 때 전부 다시 계산,
        quiet: 계산이 안 될 때 오류를 알리지 않을지(끄는 중)"""
        try:
            design = compute_design(self.profile, self.catalog, ids, expander, self.binning_combo.currentData(),
                                    gaps, galvo_fill=not quick)
        except (ValueError, KeyError, ZeroDivisionError) as e:
            if not quiet:
                self._error(f"계산하지 못했습니다: {e}")
                self._fill_edit_table()           # 편집 표의 값을 앞 상태로 되돌린다
            return False
        state = (list(ids), None if gaps is None else list(gaps), expander)
        if record and self.applied is not None and state != self.applied:
            self.undo_stack.append(self.applied)
        self.applied, self.gaps, self.design = state, state[1], design
        if ids != [c.currentData() for c in self.lens_combos] or expander != self.expander_combo.currentData():
            self._fill_design_controls(ids, expander)     # 왼쪽 "현재 조합" 칸도 같은 상태로
        self._show_design(quick)
        return True

    def _show_design(self, quick: bool = False):
        """지금 계산 결과(self.design)를 표·그림·상태줄에 보여 준다"""
        d = self.design
        combo = "-".join(f"{f:g}" for f in d.collection.focal_lengths)
        self._fill_edit_table()
        if quick:
            self._draw_figure(0)
        else:
            _fill(self.design_table, tables.design_rows(d, self.profile))
            self.design_label.setText(f"현재 조합 — {combo}, 익스팬더 {d.expander:g}×, binning {d.binning}")
            for i in range(len(self.figs)):
                self._draw_figure(i)
            self._clear_proposals()               # 앞 상태에서 만든 수정안은 더 맞지 않으므로 지운다
        warn = [n for n in d.illumination.notes if n.startswith("경고")]
        if d.aberration_warning:
            warn.append(f"수차 주의 (F/{d.min_f_number:.2f})")
        if d.galvo_check["warning"]:
            warn.append(d.galvo_check["warning"])
        for lens_id, n, q in edit.over_quantity(d.lens_ids, self.catalog):
            warn.append(f"재고 수량 초과: {lens_id} {n}장 (재고 {q})")
        text = (f"{combo} · 배율 {d.collection.magnification:.2f} · 시야 {d.collection.field_mm:.2f} mm · "
                f"라인 {d.illumination.line_length_mm:.2f} mm (쓸 만한 가운데 {d.illumination.usable_length_mm:.2f} mm)")
        self.statusBar().showMessage(text + ("  |  " + " / ".join(warn) if warn else ""))

    def _draw_figure(self, index):
        if self.design is None:
            return
        name, draw, fig, canvas = self.figs[index]
        if index == 0 and self.drag is not None:
            draw(fig, self.design, self.profile, layout=False)
            # 끄는 동안에는 가로축 범위를 잡아 둔다 (범위가 바뀌면 마우스 위치와 렌즈 위치가 어긋남)
            fig.axes[1].set_xlim(self.drag["xlim"])
        else:
            draw(fig, self.design, self.profile)
        canvas.draw_idle()        # 다음에 화면을 그릴 때 한 번만 그리도록 예약

    # ---------- 대화형 편집 (광경로 탭) ----------
    def _reset_edit_state(self):
        """프로필·재고가 바뀌면 직접 편집한 간격과 되돌리기 기록을 비운다"""
        self.gaps, self.applied, self.undo_stack, self.drag = None, None, [], None

    def _fill_edit_table(self):
        """편집 표를 지금 상태로 채운다. 렌즈 수가 바뀌었을 때만 칸을 새로 만들고, 아니면 값만 바꾼다"""
        self.undo_btn.setEnabled(bool(self.undo_stack))
        self.undo_btn.setText(f"되돌리기 ({len(self.undo_stack)})")
        if self.design is None:
            return
        d = self.design
        gaps, zs = d.collection.gaps_mm, edit.positions(d.collection.gaps_mm)
        n = len(d.lens_ids)
        if len(self.edit_rows) != n:
            self.edit_rows = []
            self.edit_table.setRowCount(0)
            self.edit_table.setRowCount(n + 1)
            for i in range(n):
                self.edit_table.setItem(i, 0, QtWidgets.QTableWidgetItem(f"L{i + 1}"))
                combo = QtWidgets.QComboBox()
                # i=i: 지금의 i 값을 함수 안에 붙잡아 둔다 (안 쓰면 모든 줄이 마지막 i를 보게 됨)
                combo.activated.connect(lambda _, i=i: self._on_edit_lens(i))
                spins = []
                for handler in (self._on_edit_gap, self._on_edit_position):
                    spin = QtWidgets.QDoubleSpinBox()
                    spin.setRange(edit.MIN_GAP_MM, 100000.0)
                    spin.setDecimals(2)
                    spin.setKeyboardTracking(False)       # 글자를 치는 중이 아니라 Enter·화살표를 눌렀을 때 반영
                    spin.valueChanged.connect(lambda v, i=i, handler=handler: handler(i, v))
                    spins.append(spin)
                self.edit_table.setCellWidget(i, 1, combo)
                self.edit_table.setCellWidget(i, 2, spins[0])
                self.edit_table.setCellWidget(i, 3, spins[1])
                self.edit_rows.append((combo, spins[0], spins[1]))
            self.edit_table.setColumnWidth(1, 190)
            self.edit_table.setColumnWidth(2, 150)
        for i, (combo, gap_spin, pos_spin) in enumerate(self.edit_rows):
            # blockSignals: 값을 채우는 동안에는 "바뀜" 신호가 나가지 않게 막는다 (안 막으면 다시 계산이 불림)
            for w in (combo, gap_spin, pos_spin):
                w.blockSignals(True)
            if [combo.itemData(k) for k in range(combo.count())] != list(self.catalog.lenses):
                combo.clear()
                for lens in self.catalog.lenses.values():
                    combo.addItem(f"{lens.id}  (f {lens.f_mm:g})", lens.id)
            combo.setCurrentIndex(combo.findData(d.lens_ids[i]))
            gap_spin.setValue(gaps[i])
            pos_spin.setValue(zs[i])
            for w in (combo, gap_spin, pos_spin):
                w.blockSignals(False)
        cr = d.collection
        mode = "직접 편집한 간격" if self.gaps is not None else "자동 간격"
        for c, text in enumerate(["슬릿", f"계산된 상 위치 ({mode})", f"{cr.image_distance_mm:.2f}",
                                  f"{cr.total_length_mm:.2f}"]):
            self.edit_table.setItem(n, c, QtWidgets.QTableWidgetItem(text))

    def _on_edit_lens(self, index):
        """편집 표에서 렌즈를 바꿈(교체). 간격은 지금 방식 그대로(자동이면 4f가 따라감, 직접 편집했으면 유지)"""
        ids = list(self.design.lens_ids)
        ids[index] = self.edit_rows[index][0].currentData()
        self._apply_state(ids, self.gaps, self.design.expander)

    def _on_edit_gap(self, index, value):
        try:
            gaps = edit.set_gap(self.design.collection.gaps_mm, index, value)
        except ValueError as e:
            self._error(str(e))
            return
        self._apply_state(self.design.lens_ids, gaps, self.design.expander)

    def _on_edit_position(self, index, value):
        try:
            gaps = edit.move_lens(self.design.collection.gaps_mm, index, value)
        except ValueError as e:
            self._error(str(e))
            self._fill_edit_table()
            return
        self._apply_state(self.design.lens_ids, gaps, self.design.expander)

    def insert_lens(self) -> bool:
        """아래 칸에서 고른 재고 렌즈를 적은 위치(시료에서 거리)에 끼운다"""
        if self.design is None:
            return False
        try:
            ids, gaps, _ = edit.insert_lens(self.design.lens_ids, self.design.collection.gaps_mm,
                                            self.insert_combo.currentData(), self.insert_pos.value())
        except ValueError as e:
            self._error(str(e))
            return False
        return self._apply_state(ids, gaps, self.design.expander)

    def delete_lens(self) -> bool:
        """편집 표에서 고른 줄의 렌즈를 뺀다"""
        r = self.edit_table.currentRow()
        if self.design is None or not (0 <= r < len(self.design.lens_ids)):
            self._error("지울 렌즈의 줄을 편집 표에서 먼저 고르세요")
            return False
        try:
            ids, gaps = edit.delete_lens(self.design.lens_ids, self.design.collection.gaps_mm, r)
        except ValueError as e:
            self._error(str(e))
            return False
        return self._apply_state(ids, gaps, self.design.expander)

    def reset_gaps(self) -> bool:
        """직접 편집한 간격을 버리고 자동 간격(프로필 간격 또는 4f)으로"""
        if self.design is None:
            return False
        return self._apply_state(self.design.lens_ids, None, self.design.expander)

    def undo(self) -> bool:
        """바로 앞 상태로 되돌린다 (렌즈·간격·익스팬더)"""
        if not self.undo_stack:
            return False
        ids, gaps, expander = self.undo_stack[-1]
        if not self._apply_state(ids, gaps, expander, record=False):
            return False
        self.undo_stack.pop()
        self._fill_edit_table()                   # 되돌리기 버튼의 남은 횟수 갱신
        return True

    def _on_ray_press(self, event):
        """광경로 그림의 수집 경로(아래 그림)에서 렌즈 가까이를 누르면 끌기 시작"""
        fig = self.figs[0][2]
        if (self.design is None or len(fig.axes) < 2 or event.button != 1 or event.inaxes is not fig.axes[1]
                or event.xdata is None):
            return
        ax = fig.axes[1]
        zs = edit.positions(self.design.collection.gaps_mm)
        i = min(range(len(zs)), key=lambda k: abs(zs[k] - event.xdata))     # 누른 곳에서 가장 가까운 렌즈
        lo, hi = ax.get_xlim()
        if abs(zs[i] - event.xdata) <= 0.015 * (hi - lo):
            self.drag = {"index": i, "start": self.applied, "xlim": (lo, hi)}

    def _on_ray_motion(self, event):
        if self.drag is None or event.xdata is None or event.inaxes is not self.figs[0][2].axes[1]:
            return
        self.drag_to(event.xdata)

    def drag_to(self, z_mm: float):
        """끄는 중: 렌즈를 z_mm로 옮겨 다시 계산하고 광경로 그림만 다시 그린다 (나머지는 놓을 때)"""
        try:
            gaps = edit.move_lens(self.design.collection.gaps_mm, self.drag["index"], z_mm)
        except ValueError:
            return
        self._apply_state(self.design.lens_ids, gaps, self.design.expander, record=False, quick=True, quiet=True)

    def _on_ray_release(self, event):
        if self.drag is None:
            return
        start, self.drag = self.drag["start"], None
        if self.applied != start:                 # 실제로 움직였으면 끌기 전 상태를 되돌리기 기록에 한 번만
            self.undo_stack.append(start)
        # 끄는 동안 건너뛴 계산까지 전부 다시 계산해 표와 나머지 그림을 갱신
        self._apply_state(*self.applied, record=False)

    # ---------- 말로 수정 요청 (LLM, 선택) ----------
    def _clear_proposals(self):
        if self.proposals:
            self.goal_status.setText("조합이 바뀌어 앞의 수정안을 지웠습니다")
        self.proposals = []
        self.proposal_list.clear()
        self.proposal_btn.setEnabled(False)

    def llm_propose(self):
        """말로 한 수정 요청 → LLM이 목표(항목·방향·값)로 바꾸고, 코드가 수정안을 계산해 목록에 보여 준다"""
        if not self.llm_ok or self.llm_busy or self.design is None:
            return
        text = self.goal_text.text().strip()
        if not text:
            self._error("수정 요청이 비어 있습니다")
            return
        state, binning = self.applied, self.design.binning
        profile, catalog = self.profile, self.catalog

        def work():
            goal = llm.parse_goal(self.llm, text)
            return goal, edit.propose_changes(profile, catalog, state[0], state[1], state[2], binning, goal)
        self._clear_proposals()
        self.goal_status.setText("수정안을 만드는 중…")
        self._llm_start(work, lambda result: self._llm_proposed(result, state), "수정안을 만드는 중…")

    def _llm_proposed(self, result, state):
        self.llm_status.setText("LLM 답을 받았습니다")
        if isinstance(result, Exception):
            self.goal_status.setText(f"수정안을 만들지 못했습니다: {result}")
            return
        if self.applied != state:                 # 기다리는 사이 조합이 바뀌었으면 버린다
            self.goal_status.setText("기다리는 사이 조합이 바뀌어 수정안을 버렸습니다. 다시 요청하세요")
            return
        goal, out = result
        name, unit = edit.METRICS[goal["metric"]]
        word = {"target": f"{goal['value']:g} {unit}".strip() + "(으)로" if goal["mode"] == "target" else "",
                "increase": "크게", "decrease": "작게"}[goal["mode"]]
        head = f"알아들은 요청: {name}을(를) {word} (지금 {out['current'][goal['metric']]:.4g} {unit}".rstrip() + "). "
        if not out["proposals"]:
            self.goal_status.setText(head + f"후보 {out['tried']}개를 계산했지만 지금 재고·익스팬더·간격으로는 "
                                            "더 가까워지는 수정안이 없습니다")
            return
        self.proposals = out["proposals"]
        for p in self.proposals:
            self.proposal_list.addItem(p["text"])
        self.proposal_list.setCurrentRow(0)
        self.proposal_btn.setEnabled(True)
        self.goal_status.setText(head + f"후보 {out['tried']}개 중 {len(self.proposals)}개. 골라서 적용하세요 (되돌리기 가능)")

    def apply_proposal(self) -> bool:
        """고른 수정안을 적용 (승인). 되돌리기 기록에 남는다"""
        r = self.proposal_list.currentRow()
        if not (0 <= r < len(self.proposals)):
            return False
        p = self.proposals[r]
        if not self._apply_state(p["lens_ids"], p["gaps_mm"], p["expander"]):
            return False
        self.goal_status.setText(f"적용함: {p['text']}")
        return True

    # ---------- 조합 탐색 ----------
    def _constraints(self) -> dict:
        out = {}
        for label, key, scale in CONSTRAINTS:
            rng = {}
            for name, edit in zip(("min", "max"), self.constraint_edits[key]):
                text = edit.text().strip()
                if text:
                    try:
                        rng[name] = float(text) * scale
                    except ValueError:
                        raise ValueError(f"조건 '{label}' {'최소' if name == 'min' else '최대'}: "
                                         f"숫자가 아닙니다 ({text})") from None
            if rng:
                out[key] = rng
        return out

    @staticmethod
    def _conditions_text(constraints: dict, weights: dict) -> str:
        """탐색에 쓴 조건과 가중치를 화면 단위의 글로 (LLM 설명에 넘기는 자료)"""
        parts = []
        for label, key, scale in CONSTRAINTS:
            for name, word in (("min", "최소"), ("max", "최대")):
                if name in constraints.get(key, {}):
                    parts.append(f"{label} {word} {constraints[key][name] / scale:g}")
        text = "적용한 조건: " + (", ".join(parts) if parts else "없음")
        return text + ". 가중치: " + ", ".join(f"{label} {weights[key]:g}" for label, key in WEIGHTS)

    def run_search(self):
        if self.profile is None:
            return
        start = time.monotonic()
        dialog = None                             # 진행 표시 창: 오래 걸릴 때만 만든다

        def progress(done, total):
            """조합 하나를 계산할 때마다 불린다. False를 돌려주면 탐색을 그만둔다"""
            nonlocal dialog                       # nonlocal: 바깥 함수(run_search)의 변수를 여기서 바꾼다
            if dialog is None:
                if time.monotonic() - start < PROGRESS_AFTER_S:
                    return True
                dialog = QtWidgets.QProgressDialog("", "취소", 0, total, self)
                dialog.setWindowTitle("조합 탐색")
                dialog.setWindowModality(QtCore.Qt.WindowModal)      # 계산 중에는 메인 창을 못 누르게
                dialog.setMinimumDuration(0)
                dialog.setAutoReset(False)
                QtWidgets.QApplication.restoreOverrideCursor()       # 취소 버튼을 누를 수 있게 모래시계를 푼다
            dialog.setLabelText(f"조합을 계산하는 중… {done} / {total}")
            dialog.setValue(done)
            QtWidgets.QApplication.processEvents()                   # 화면 갱신과 취소 버튼 처리
            return not dialog.wasCanceled()

        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)   # 계산하는 동안 모래시계
        try:
            weights = {key: spin.value() for key, spin in self.weight_spins.items()}
            constraints = self._constraints()
            result = search_combinations(self.profile, self.catalog, constraints, weights,
                                         top_n=self.top_spin.value(),
                                         binning=self.binning_combo.currentData(), progress=progress)
            result["conditions_text"] = self._conditions_text(constraints, weights)
            self.search = result
        except SearchCancelled:
            self.statusBar().showMessage("조합 탐색을 취소했습니다 (앞의 탐색 결과는 그대로)")
            return
        except (ValueError, KeyError) as e:
            self.search = None
            self._error(f"조합 탐색을 하지 못했습니다: {e}")
        finally:                                  # finally: 오류가 나도 꼭 실행 (커서 되돌리기, 진행 창 닫기)
            if dialog is None:
                QtWidgets.QApplication.restoreOverrideCursor()
            else:
                dialog.close()
                dialog.deleteLater()
        self._fill_search_table()
        if self.search is not None:
            self.tabs.setCurrentIndex(len(self.figs))     # 결과 표 탭으로

    def _fill_search_table(self):
        self.explain_label.setText("")            # 결과가 바뀌면 앞의 LLM 설명은 지운다
        self._update_llm_buttons()
        if self.search is None:
            _fill(self.search_table, [])
            self.summary_label.setText("")
            self.search_label.setText("조합 탐색 결과 — 왼쪽에서 조건을 넣고 \"조합 탐색\"을 누르세요")
            return
        c = self.search["counts"]
        _fill(self.search_table, tables.search_rows(self.search["top"]))
        if self.search["top"]:
            self.search_table.selectRow(0)
        self.search_label.setText(
            f"조합 탐색 결과 — 상위 {len(self.search['top'])}줄 (조합 {c['sequences']}개 → 가지치기 뒤 "
            f"{c['after_prefilter']}개 → 계산 {c['rows']}줄 → 조건 통과 {c['passed']}줄, "
            f"계산 못 한 조합 {len(self.search['failed'])}개)")

    def _show_summary(self):
        r = self.search_table.currentRow()
        if self.search is None or not (0 <= r < len(self.search["top"])):
            self.summary_label.setText("")
            return
        self.summary_label.setText(f"{r + 1}위  {self.search['top'][r]['summary']}")

    def use_selected_row(self):
        """탐색 결과에서 고른 줄을 현재 조합으로 옮겨 그림을 다시 그린다"""
        r = self.search_table.currentRow()
        if self.search is None or r < 0:
            return
        row = self.search["top"][r]
        self._apply_state(row["lenses"], None, row["expander"])      # 탐색 결과는 4f 간격

    # ---------- LLM (선택 기능) ----------
    def _llm_start(self, work, done, status: str):
        """work()를 화면이 멈추지 않게 따로 돌리고, 끝나면 done(결과 또는 오류)을 화면 쪽에서 부른다"""
        self.llm_busy = True
        self._update_llm_buttons()
        self.llm_status.setText(status)

        def job():
            try:
                result = work()
            except Exception as e:        # 어떤 오류든 화면에 글로 보여 주려고 결과 자리에 넣는다
                result = e
            try:
                self.llm_done.emit(done, result)
            except RuntimeError:          # 답을 기다리는 사이 창이 닫힌 경우
                pass
        if self.llm_threaded:
            # daemon=True: 앱을 닫으면 답을 기다리던 작업도 같이 끝난다
            threading.Thread(target=job, daemon=True).start()
        else:
            job()

    @QtCore.Slot(object, object)
    def _on_llm_done(self, done, result):
        self.llm_busy = False
        done(result)
        self._update_llm_buttons()

    def _update_llm_buttons(self):
        ready = self.llm_ok and not self.llm_busy
        self.llm_parse_btn.setEnabled(ready)
        self.llm_explain_btn.setEnabled(ready and self.search is not None and bool(self.search["top"]))
        self.llm_settings_btn.setEnabled(not self.llm_busy)
        self.goal_btn.setEnabled(ready and self.design is not None)

    def check_llm(self):
        """Ollama 서버와 모델이 있는지 확인. 없으면 LLM 버튼만 꺼 둔다"""
        self.llm_ok = False
        self._llm_start(self.llm.check, self._llm_checked, "Ollama 서버 확인 중…")

    def _llm_checked(self, result):
        if isinstance(result, Exception):
            self.llm_ok, text = False, f"LLM 확인 실패: {result}"
        else:
            self.llm_ok, text = result
        self.llm_status.setText(text)

    def apply_llm_settings(self):
        url, model = self.llm_url_edit.text().strip(), self.llm_model_edit.text().strip()
        if not url or not model:
            self._error("LLM 서버 주소와 모델 이름을 넣으세요")
            return
        self.llm.url, self.llm.model = url, model
        try:
            llm.save_settings(SETTINGS_PATH, {"ollama_url": url, "ollama_model": model})
        except OSError as e:
            self._error(f"LLM 설정을 저장하지 못했습니다: {e}")
        self.check_llm()

    def llm_parse(self):
        """말로 한 조건 → 조건 칸과 가중치 칸 (탐색은 사용자가 확인하고 직접 누른다)"""
        if not self.llm_ok or self.llm_busy:
            return
        text = self.llm_text.toPlainText().strip()
        if not text:
            self._error("말로 한 조건이 비어 있습니다")
            return
        # lambda: 이름 없는 짧은 함수. 여기서는 "나중에 이 호출을 실행"하도록 감싸는 용도
        self._llm_start(lambda: llm.parse_conditions(self.llm, text), self._llm_parsed, "조건을 변환하는 중…")

    def _llm_parsed(self, result):
        if isinstance(result, Exception):
            self.llm_status.setText(f"변환 실패: {result}")
            return
        constraints, weights, notes = result
        note = (" (" + "; ".join(notes) + ")") if notes else ""
        if not constraints and not weights:
            self.llm_status.setText("변환된 조건이 없습니다. 조건 칸은 그대로 둡니다" + note)
            return
        for _, key, _ in CONSTRAINTS:
            rng = constraints.get("total_time_h" if key == "total_time_s" else key, {})   # 화면의 시간 칸은 h
            for name, edit in zip(("min", "max"), self.constraint_edits[key]):
                edit.setText(f"{rng[name]:g}" if name in rng else "")
        for key, spin in self.weight_spins.items():
            spin.setValue(weights.get(key, 1.0))          # 말하지 않은 항목은 기본 1
        self.llm_status.setText(f"변환함: 조건 {len(constraints)}개, 가중치 {len(weights)}개{note}. "
                                "확인한 뒤 \"조합 탐색\"을 누르세요")

    def llm_explain(self):
        """탐색 결과에서 고른 줄(없으면 1위)의 추천 이유를 LLM에 묻는다. 숫자는 계산 결과와 대조한다"""
        if not self.llm_ok or self.llm_busy or self.search is None or not self.search["top"]:
            return
        search = self.search
        r = max(0, self.search_table.currentRow())
        facts = llm.search_facts(search, search.get("conditions_text", ""))
        self.explain_label.setText("LLM 설명을 기다리는 중…")
        self._llm_start(lambda: llm.explain_recommendation(self.llm, facts, r + 1),
                        lambda result: self._llm_explained(result, search, r), "추천 이유를 묻는 중…")

    def _llm_explained(self, result, search, r):
        self.llm_status.setText("LLM 답을 받았습니다")
        if self.search is not search:         # 기다리는 사이 탐색 결과가 바뀌었으면 버린다
            return
        if isinstance(result, Exception):
            self.explain_label.setText(f"LLM 설명 실패: {result}")
            return
        text, invented = result
        if invented:
            self.explain_label.setText(
                f"LLM 설명을 버렸습니다: 계산 결과에 없는 숫자({', '.join(invented)})가 들어 있었습니다. "
                "위의 장단점 문장(계산값)을 보세요")
        else:
            self.explain_label.setText(f"LLM 설명 ({r + 1}위, 숫자는 계산 결과와 대조함): {text}")

    # ---------- 저장 ----------
    def save_figure(self, index, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.figs[index][2].savefig(path, dpi=150)
        self.statusBar().showMessage(f"그림 저장: {path}")

    def save_csv(self, kind, path):
        """kind: "design" = 현재 조합 요약, "search" = 조합 탐색에서 조건을 통과한 전부"""
        if kind == "design":
            tables.write_csv(path, tables.DESIGN_HEADERS, tables.design_rows(self.design, self.profile))
        else:
            tables.write_csv(path, tables.SEARCH_HEADERS, tables.search_rows(self.search["ranked"]))
        self.statusBar().showMessage(f"표 저장: {path}")

    def _ask_save_figure(self, index):
        if self.design is None:
            return
        default = OUTPUT_DIR / f"{self.figs[index][0].replace(' · ', '_').replace(' ', '_')}.png"
        OUTPUT_DIR.mkdir(exist_ok=True)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "그림 PNG 저장", str(default), "PNG (*.png)")
        if path:
            self.save_figure(index, path)

    def _ask_save_csv(self, kind):
        if (kind == "design" and self.design is None) or (kind == "search" and self.search is None):
            self._error("저장할 표가 없습니다. 먼저 계산이나 조합 탐색을 하세요")
            return
        name = "현재_조합.csv" if kind == "design" else "조합_탐색.csv"
        OUTPUT_DIR.mkdir(exist_ok=True)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "표 CSV 저장", str(OUTPUT_DIR / name), "CSV (*.csv)")
        if path:
            self.save_csv(kind, path)


def create_app(argv):
    """QApplication을 만들고 폰트(Malgun Gothic)와 테마를 입힌다"""
    from .theme import FONT_FAMILY, QSS
    app = QtWidgets.QApplication(argv)
    app.setFont(QtGui.QFont(FONT_FAMILY, 10))
    app.setStyleSheet(QSS)
    return app
