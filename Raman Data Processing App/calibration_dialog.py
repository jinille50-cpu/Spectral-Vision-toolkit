# -*- coding: utf-8 -*-
"""사이클로헥산(CyH) X축 캘리브레이션 다이얼로그.

원본의 matplotlib 슬라이더 창을 앱 안의 pyqtgraph 다이얼로그로 대체.
피크는 강도 문턱값 없이 레퍼런스 패턴에 자동으로 짝지음 (core.match_cyh_peaks).
3개 이상 짝지어지면 Confirm.
"""
import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel,
                               QVBoxLayout)

import core
import theme

MIN_PEAKS = 3  # 선형 피팅 + 잔차 확인에 필요한 최소 피크 수


class CalibrationDialog(QDialog):
    def __init__(self, x, y_corrected, parent=None):
        super().__init__(parent)
        self.setWindowTitle("X calibration (Cyclohexane)")
        self.resize(900, 600)
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y_corrected, dtype=float)
        self.matched = []
        self.slope, self.intercept = 1.0, 0.0

        lay = QVBoxLayout(self)
        lay.setSpacing(10)

        hint = QLabel("Peaks are matched to the cyclohexane reference automatically "
                      "(no intensity threshold). Check the marks, then Confirm.")
        hint.setObjectName("muted")
        lay.addWidget(hint)

        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Raman shift (cm⁻¹)")
        self.plot.setLabel("left", "Intensity (A.U.)")
        self.plot.plot(self.x, self.y, pen=pg.mkPen(theme.PLOT_RAW, width=1.5))
        self.fits = pg.PlotDataItem(pen=pg.mkPen(theme.ACCENT, width=1.5), connect="finite")
        self.plot.addItem(self.fits)
        self.marks = pg.ScatterPlotItem(size=11, pen=pg.mkPen(theme.PLOT_BASE, width=2),
                                        brush=pg.mkBrush(255, 255, 255, 0))
        self.plot.addItem(self.marks)
        self.labels = []
        lay.addWidget(self.plot, 1)

        row = QHBoxLayout()
        self.chk_ext = QCheckBox("Use weak peaks too (384, 426, 1158)")
        self.chk_gauss = QCheckBox("Gaussian peak fit")
        self.chk_gauss.setChecked(True)
        row.addWidget(self.chk_ext)
        row.addWidget(self.chk_gauss)
        row.addStretch(1)
        self.count = QLabel("")
        self.count.setMinimumWidth(160)
        row.addWidget(self.count)
        lay.addLayout(row)

        self.result = QLabel("")
        self.result.setObjectName("muted")
        self.result.setWordWrap(True)
        lay.addWidget(self.result)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Confirm")
        self.buttons.button(QDialogButtonBox.Ok).setObjectName("primary")
        self.buttons.accepted.connect(self._confirm)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)

        self.chk_ext.toggled.connect(self._update)
        self.chk_gauss.toggled.connect(self._update)
        self._update()

    def _reference(self):
        return core.CYH_REFERENCE_EXT if self.chk_ext.isChecked() else core.CYH_REFERENCE

    def _update(self):
        ref = self._reference()
        self.matched = core.match_cyh_peaks(self.x, self.y, ref,
                                            gaussian=self.chk_gauss.isChecked())
        idx = np.array([m["idx"] for m in self.matched], dtype=int)
        self.marks.setData(self.x[idx], self.y[idx])

        # 피팅된 가우시안 곡선 (곡선 사이는 NaN으로 끊어서 한 줄로 그림)
        fx, fy = [], []
        for m in self.matched:
            if m["fit"] is not None:
                xs = np.linspace(self.x[m["sl"]].min(), self.x[m["sl"]].max(), 60)
                fx += [xs, [np.nan]]
                fy += [core.gauss(xs, *m["fit"]), [np.nan]]
        if fx:
            self.fits.setData(np.concatenate(fx), np.concatenate(fy))
        else:
            self.fits.setData([], [])

        for t in self.labels:
            self.plot.removeItem(t)
        self.labels = []
        for m in self.matched:
            t = pg.TextItem(f"{m['ref']:g}", color=theme.PLOT_BASE, anchor=(0.5, 1.3))
            t.setPos(self.x[m["idx"]], self.y[m["idx"]])
            self.plot.addItem(t)
            self.labels.append(t)

        n, need = len(self.matched), len(ref)
        ok = n >= MIN_PEAKS
        self.count.setText(f"{n} / {need} peaks matched")
        self.count.setStyleSheet(f"color: {theme.ACCENT if ok else theme.PLOT_BASE}; font-weight: 600;")
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(ok)
        if ok:
            s, b = self._fit()
            parts = [f"{m['ref']:g}: {s * m['center'] + b - m['ref']:+.2f}" for m in self.matched]
            missing = [f"{r:g}" for r in ref if r not in {m["ref"] for m in self.matched}]
            self.result.setText(
                f"x' = {s:.5f}·x + {b:.2f}    residuals (cm⁻¹)  " + ",  ".join(parts)
                + (f"    not found: {', '.join(missing)}" if missing else ""))
        else:
            self.result.setText(f"Need at least {MIN_PEAKS} matched peaks.")

    def _fit(self):
        measured = [m["center"] for m in self.matched]
        reference = [m["ref"] for m in self.matched]
        return core.fit_calibration(measured, reference)

    def _confirm(self):
        self.slope, self.intercept = self._fit()
        self.accept()
