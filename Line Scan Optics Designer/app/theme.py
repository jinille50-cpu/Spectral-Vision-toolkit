"""화면 테마: 흰 배경 + 하늘색 포인트 (Lumen Vision과 같은 톤). 색 상수와 QSS(Qt 스타일시트)."""

BG0 = "#ffffff"      # 창 배경
BG1 = "#f5f9fd"      # 패널, 상태줄
BG3 = "#e6f3fc"      # 마우스 올림
BORDER = "#d3deea"
TEXT = "#1f2933"
MUTED = "#6b7785"
ACCENT = "#2aa3e0"        # 하늘색 포인트
ACCENT_DARK = "#1b86bd"
ACCENT_LIGHT = "#cfeafa"
DANGER = "#d64545"

FONT_FAMILY = "Malgun Gothic"

# 그래프 색 (색각 이상에서도 구분되는지 검증한 3색. 순서 고정: 첫째, 둘째, 셋째 계열)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
GRID = "#e1e6ec"
SEQ_RAMP = ["#ffffff", "#cde2fb", "#6da7ec", "#2a78d6", "#0d366b"]   # 세기 지도용 (밝음 → 어두움, 한 색)

# f-string 안에서 CSS 중괄호는 {{ }} 로 쓴다
QSS = f"""
* {{ font-family: "{FONT_FAMILY}"; font-size: 10pt; color: {TEXT}; }}
QMainWindow, QWidget {{ background: {BG0}; }}
QLabel, QCheckBox {{ background: transparent; }}
QFrame#Title {{ background: {ACCENT}; border: none; }}
QFrame#Title QLabel {{ color: #ffffff; font-size: 12pt; font-weight: 600; }}
QFrame#Title QLabel#TitleSub {{ font-size: 9pt; font-weight: 400; padding-left: 10px; }}
QStatusBar {{ background: {BG1}; border-top: 1px solid {BORDER}; color: {MUTED}; min-height: 26px; }}
QFrame#Card {{ background: {BG0}; border: 1px solid {BORDER}; border-radius: 4px; }}
QWidget#Side {{ background: {BG1}; }}
QLabel#CardTitle {{ font-weight: 600; }}
QLabel#Hint {{ color: {MUTED}; font-size: 9pt; }}
QSpinBox, QDoubleSpinBox {{ background: {BG0}; }}
QScrollArea {{ border: none; background: {BG1}; }}
QLineEdit, QComboBox, QPlainTextEdit {{
    background: {BG0}; border: 1px solid {BORDER}; border-radius: 4px; padding: 3px 6px;
    selection-background-color: {ACCENT_LIGHT}; selection-color: {TEXT};
}}
QLineEdit:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox QAbstractItemView {{
    background: {BG0}; border: 1px solid {BORDER}; selection-background-color: {ACCENT_LIGHT};
    selection-color: {TEXT}; outline: none;
}}
QPushButton {{
    background: {BG0}; border: 1px solid {BORDER}; border-radius: 4px; padding: 5px 12px;
}}
QPushButton:hover {{ background: {BG3}; border-color: {ACCENT}; }}
QPushButton:pressed {{ background: {ACCENT_LIGHT}; }}
QPushButton#Primary {{ background: {ACCENT}; color: #ffffff; border: none; font-weight: 600; }}
QPushButton#Primary:hover {{ background: #44b4ea; }}
QPushButton#Primary:pressed {{ background: {ACCENT_DARK}; }}
QPushButton#Danger {{ color: {DANGER}; }}
QPushButton#Danger:hover {{ border-color: {DANGER}; }}
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 4px; top: -1px; }}
QTabBar::tab {{
    background: {BG1}; border: 1px solid {BORDER}; border-bottom: none; padding: 6px 14px;
    border-top-left-radius: 4px; border-top-right-radius: 4px; margin-right: 2px; color: {MUTED};
}}
QTabBar::tab:selected {{ background: {BG0}; color: {ACCENT_DARK}; border-top: 2px solid {ACCENT}; font-weight: 600; }}
QTabBar::tab:hover {{ background: {BG3}; }}
QTableWidget {{
    background: {BG0}; border: 1px solid {BORDER}; gridline-color: {GRID};
    selection-background-color: {ACCENT_LIGHT}; selection-color: {TEXT}; alternate-background-color: {BG1};
}}
QHeaderView::section {{
    background: {BG1}; border: none; border-right: 1px solid {BORDER}; border-bottom: 1px solid {BORDER};
    padding: 4px 6px; font-weight: 600;
}}
QSplitter::handle {{ background: {BORDER}; }}
"""
