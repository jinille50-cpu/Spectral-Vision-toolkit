"""그림 4종 (matplotlib). Qt 없이도 그릴 수 있게 Figure 객체만 받는다.

  draw_ray_path     광경로 그림 (위: 조명 빔, 아래: 수집 광선)
  draw_beam_size    빔 크기 그래프 (광축을 따라 빔 반지름)
  draw_planes       시료단 / 슬릿·CCD단 빔 크기 그림
  draw_line_profile 라인 방향 세기 분포 그래프
숫자는 모두 optics 계산 결과(Design)에서 가져온다. "그림용"이라고 적은 간격만 그림을 위해 띄운 값이다.
"""
from __future__ import annotations

import math

import matplotlib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.ticker import FuncFormatter

from optics.collection import chief_coef, stop_and_na, vignetting
from optics.illumination import E2, full_width, line_profile

from .theme import FONT_FAMILY, GRID, MUTED, SEQ_RAMP, SERIES, TEXT

DRAW_GAP_MM = 30.0     # 그림용 간격: 레이저–익스팬더–갈바노 사이 (계산에서는 평행광이라 거리 0으로 봄)
_SEQ = LinearSegmentedColormap.from_list("seq_blue", SEQ_RAMP)   # 색 목록으로 색 지도(colormap) 만들기


def setup_matplotlib():
    """한글 폰트를 Malgun Gothic으로 명시 (안 하면 한글이 네모로 나옴)"""
    matplotlib.rcParams.update({
        "font.family": FONT_FAMILY, "axes.unicode_minus": False, "font.size": 9,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.edgecolor": "#c3c9d1",
        "axes.labelcolor": TEXT, "text.color": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
        "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
    })


def _style(ax, grid=True):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid:
        ax.grid(True)
    ax.set_axisbelow(True)     # 격자를 데이터 뒤로


def _lens_mark(ax, z, half, convex=True, dashed=False):
    """얇은 렌즈 기호: 세로선 + 끝 화살촉 (볼록: 바깥쪽, 오목: 안쪽)"""
    ax.plot([z, z], [-half, half], color=TEXT, lw=1.2, ls="--" if dashed else "-", zorder=3)
    top, bottom = ("^", "v") if convex else ("v", "^")
    ax.plot([z], [half], marker=top, color=TEXT, ms=6, zorder=3)
    ax.plot([z], [-half], marker=bottom, color=TEXT, ms=6, zorder=3)


def _labels_above(ax, items, y, step):
    """요소 이름을 위쪽에 적는다. 가까운 것끼리 겹치지 않게 높이를 번갈아 바꾼다. items: [(z, 글자)]"""
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    last_z, level = None, 0
    for z, text in sorted(items):
        level = (level + 1) % 3 if last_z is not None and z - last_z < 0.13 * span else 0
        ax.text(z, y - level * step, text, ha="center", va="top", fontsize=8, color=TEXT, linespacing=1.15)
        last_z = z


def _expander_pair(il, expander, items):
    """배율마다 적은 목록(items: 초점거리 [f1, f2] 또는 지름 [d1, d2])에서 이 배율의 것. 없으면 None"""
    if items is None:
        return None
    for m, pair in zip(il.expander_magnifications, items):
        if abs(m - expander) < 1e-9:
            return pair
    return None


# ---------- 1. 광경로 그림 ----------
def _collection_rays(d):
    """수집 광선: 시료 높이 3곳(가운데, 시야 끝 ±) × 광선 3개(주광선, 가장자리 ±NA).
    반환 (z 목록, [(시료 높이, [광선마다 (y 목록, 막힌 개구 index 또는 None)])])"""
    lay, cr = d.layout, d.collection
    stop, na = stop_and_na(lay)
    c = chief_coef(lay, stop)
    aps = lay.apertures
    z_slit = lay.total_length_mm
    z = [0.0] + [a.z_mm for a in aps[:-1]] + [z_slit, aps[-1].z_mm]
    out = []
    for h in (0.0, cr.field_mm / 2, -cr.field_mm / 2):
        rays = []
        for s in (-1, 0, 1):
            u = c * h + s * na
            y = [h] + [a.A * h + a.B * u for a in aps[:-1]] + [lay.magnification * h,
                                                               aps[-1].A * h + aps[-1].B * u]
            blocked = None
            # 개구(렌즈, 분광기 동공)를 벗어나는 첫 위치를 찾는다. z 목록에서 렌즈는 1번부터, 동공은 맨 끝
            for k, a in enumerate(aps):
                idx = k + 1 if k < len(aps) - 1 else len(z) - 1
                if abs(y[idx]) > a.radius_mm * (1 + 1e-9):
                    blocked = idx
                    break
            rays.append((y, blocked))
        out.append((h, rays))
    return z, out


def draw_ray_path(fig, d, profile, layout: bool = True):
    """layout=False: 여백 다시 맞추기(tight_layout, 느림)를 건너뛰고 앞에 맞춘 여백을 그대로 쓴다 (렌즈를 끄는 동안)"""
    fig.clear()
    ax1, ax2 = fig.subplots(2, 1)
    il, ir, env = profile.illumination, d.illumination, d.envelope

    # --- 위: 조명 (레이저 → 익스팬더 → 갈바노 → 원통형 렌즈 → 시료부 렌즈 → 시료)
    w0, w1 = ir.points[0].wx_mm, ir.points[1].wx_mm
    pair = _expander_pair(il, d.expander, il.expander_lenses_mm)
    dia = _expander_pair(il, d.expander, il.expander_lens_diameters_mm) or [None, None]
    length = pair[0] + pair[1] if pair else DRAW_GAP_MM     # 익스팬더 길이 (렌즈를 모르면 그림용)
    real_gap = il.laser_to_galvo_mm is not None and il.laser_to_galvo_mm > length
    # 레이저–갈바노 실측 거리가 있으면 그 길이로 그린다. 그 안에서 익스팬더 위치는 모르므로 가운데에 둔다 (그림용)
    gap = (il.laser_to_galvo_mm - length) / 2 if real_gap else DRAW_GAP_MM
    z_l2 = -gap
    z_l1 = z_l2 - length
    z_laser = z_l1 - gap
    z_pre, w_pre = [z_laser, z_l1, z_l2], [w0, w0, w1]
    z = np.concatenate([z_pre, env["z_mm"]])
    wx = np.concatenate([w_pre, env["wx_mm"]])
    wy = np.concatenate([w_pre, env["wy_mm"]])
    for w, color, name in ((wx, SERIES[0], "라인 방향 (x)"), (wy, SERIES[1], "폭 방향 (y)")):
        ax1.fill_between(z, -w, w, color=color, alpha=0.25, lw=0)
        ax1.plot(z, w, color=color, lw=1.6, label=f"{name} 1/e² 반지름")
        ax1.plot(z, -w, color=color, lw=1.6)
    el = dict(env["elements"])
    cyl_r = il.cylindrical_diameter_mm / 2 if il.cylindrical_diameter_mm else None
    ylim = 1.3 * max(cyl_r or 0.0, 3 * float(max(wx.max(), wy.max())))
    cap = 0.78 * ylim                      # 화면보다 큰 렌즈는 이 높이까지만 그리고 지름은 글자로 적음
    labels = [(z_laser, f"레이저\n지름 {2 * w0:g} mm")]
    if pair:
        for k, zz in enumerate((z_l1, z_l2)):      # 지름을 아는 렌즈는 실선·실제 크기, 모르면 점선
            half = min(cap, dia[k] / 2) if dia[k] else min(cap, 4 * w1)
            _lens_mark(ax1, zz, half, convex=pair[k] > 0, dashed=not dia[k])
            labels.append((zz, f"익스팬더 L{k + 1}\nf={pair[k]:g}" + (f" Ø{dia[k]:g}" if dia[k] else "")))
    else:
        labels.append(((z_l1 + z_l2) / 2, f"익스팬더 {d.expander:g}×"))
    if il.galvo_mirror_mm is not None:     # 갈바노: 입사각만큼 기운 거울 (가로가 스캔 방향)
        half = il.galvo_mirror_mm[1] / 2
        inc = math.radians(il.galvo_incidence_deg)
        ax1.plot([-half * math.sin(inc), half * math.sin(inc)], [-half * math.cos(inc), half * math.cos(inc)],
                 color=TEXT, lw=3, solid_capstyle="butt", zorder=3)
    same_place = abs(el["원통형 렌즈"]) < 1e-9
    galvo_text = f"갈바노 {d.expander:g}× 뒤\n지름 {ir.galvo_beam_mm:.2f} mm"
    cyl_text = f"원통형 렌즈\nf={il.cylindrical_f_mm:g}" + (f" Ø{il.cylindrical_diameter_mm:g}" if cyl_r else "")
    if same_place:
        labels.append((0.0, "갈바노 + " + cyl_text))
    else:
        labels += [(0.0, galvo_text), (el["원통형 렌즈"], cyl_text)]
    if cyl_r:
        _lens_mark(ax1, el["원통형 렌즈"], min(cap, cyl_r))
    l1 = d.lenses[0]
    _lens_mark(ax1, el["시료부 렌즈"], min(cap, l1.diameter_mm / 2))
    labels.append((el["시료부 렌즈"], f"시료부 렌즈 (L1)\nf={l1.f_mm:g} Ø{l1.diameter_mm:g}"))
    ax1.plot([el["시료"]] * 2, [-ylim, ylim], color=TEXT, lw=1.5)
    labels.append((el["시료"], f"시료\n라인 {ir.line_length_mm:.2f} mm\n폭 {ir.line_width_um:.1f} µm"))
    ax1.set_xlim(z_laser - 12, el["시료"] + 22)
    ax1.set_ylim(-1.5 * ylim, 2.2 * ylim)       # 위쪽은 요소 이름, 아래쪽은 범례 자리
    _labels_above(ax1, labels, 2.13 * ylim, 0.42 * ylim)
    notes = ["점선 렌즈: 지름 미확인"] if pair and not all(dia) else []
    notes.append(f"레이저–갈바노 {il.laser_to_galvo_mm:g} mm, 그 안의 익스팬더 위치는 그림용" if real_gap
                 else "레이저–갈바노 간격은 그림용")
    ax1.set_title(f"조명 경로 — 익스팬더 {d.expander:g}×  ({', '.join(notes)})", loc="left")
    ax1.set_xlabel("갈바노에서 거리 (mm)")
    ax1.set_ylabel("빔 반지름 (mm)")
    ax1.legend(loc="lower left", ncols=2, fontsize=8)
    _style(ax1)

    # --- 아래: 수집 (시료 → 렌즈 4장 → 슬릿 → 분광기 동공)
    lay, cr = d.layout, d.collection
    z, groups = _collection_rays(d)
    names = ["시야 가운데", f"시야 끝 +{cr.field_mm / 2:.2f} mm", f"시야 끝 -{cr.field_mm / 2:.2f} mm"]
    any_blocked = False
    for (h, rays), color, name in zip(groups, SERIES, names):
        for j, (y, blocked) in enumerate(rays):
            n = len(z) if blocked is None else blocked + 1
            ax2.plot(z[:n], y[:n], color=color, lw=1.3 if j != 1 else 0.9, ls="-" if j != 1 else "--",
                     label=name if j == 0 else None)
            if blocked is not None:
                any_blocked = True
                ax2.plot([z[blocked]], [y[blocked]], marker="x", color=color, ms=7, mew=1.8, zorder=4)
    r_max = max(a.radius_mm for a in lay.apertures)
    ylim2 = 1.25 * r_max
    labels = [(0.0, f"시료\n시야 {cr.field_mm:.2f} mm")]
    for i, a in enumerate(lay.apertures[:-1]):
        _lens_mark(ax2, a.z_mm, a.radius_mm)
        tag = "\n(조리개)" if a.name == cr.stop_name else ""
        labels.append((a.z_mm, f"L{i + 1}  f={d.lenses[i].f_mm:g}{tag}"))
    ax2.plot([0.0, 0.0], [-ylim2, ylim2], color=TEXT, lw=1.5)
    z_slit = lay.total_length_mm
    ax2.plot([z_slit, z_slit], [-ylim2, ylim2], color=TEXT, lw=1.2, ls=":")
    labels.append((z_slit, f"슬릿\n배율 {cr.magnification:.2f}"))
    pupil = lay.apertures[-1]
    for sign in (-1, 1):                       # 분광기 동공: 열린 부분 바깥을 굵은 선으로
        ax2.plot([pupil.z_mm, pupil.z_mm], [sign * pupil.radius_mm, sign * ylim2], color=TEXT, lw=3,
                 solid_capstyle="butt")
    tag = "\n(조리개)" if pupil.name == cr.stop_name else ""
    labels.append((pupil.z_mm, f"분광기 동공 F/{profile.spectrometer.f_number:g}{tag}"))
    ax2.set_xlim(-0.04 * pupil.z_mm, 1.06 * pupil.z_mm)
    ax2.set_ylim(-1.55 * ylim2, 2.05 * ylim2)
    _labels_above(ax2, labels, 1.99 * ylim2, 0.36 * ylim2)
    note = "  (× = 렌즈·동공 테두리에 막힌 광선)" if any_blocked else ""
    ax2.set_title(f"수집 경로 — {'-'.join(f'{f:g}' for f in cr.focal_lengths)}, NA {cr.na:.3f}, "
                  f"총 길이 {cr.total_length_mm:.0f} mm{note}", loc="left")
    ax2.set_xlabel("시료에서 거리 (mm)   실선: 가장자리 광선(±NA), 파선: 주광선")
    ax2.set_ylabel("광선 높이 (mm)")
    ax2.legend(loc="lower left", ncols=3, fontsize=8)
    _style(ax2)
    if layout:
        fig.tight_layout()


# ---------- 2. 빔 크기 그래프 ----------
def draw_beam_size(fig, d, profile):
    fig.clear()
    ax1, ax2 = fig.subplots(2, 1)
    env, ir = d.envelope, d.illumination

    # --- 위: 조명 빔 반지름 (갈바노 → 시료). 두 축의 크기 차이가 커서 세로축은 로그 눈금
    z = env["z_mm"]
    ax1.semilogy(z, env["wx_mm"], color=SERIES[0], lw=2, label="라인 방향 (x)")
    ax1.semilogy(z, env["wy_mm"], color=SERIES[1], lw=2, label="폭 방향 (y)")
    for p in ir.points[1:]:
        ax1.plot([p.z_mm, p.z_mm], [p.wx_mm, p.wy_mm], ls="none", marker="o", ms=5, color=TEXT, zorder=3)
    sample = ir.points[-1]
    ax1.annotate(f"시료  라인 방향 {sample.wx_mm:.3g} mm", (sample.z_mm, sample.wx_mm), xytext=(-8, 8),
                 textcoords="offset points", ha="right", fontsize=8)
    ax1.annotate(f"시료  폭 방향 {sample.wy_mm * 1e3:.3g} µm", (sample.z_mm, sample.wy_mm), xytext=(-8, 4),
                 textcoords="offset points", ha="right", fontsize=8)
    lo, hi = float(min(env["wx_mm"].min(), env["wy_mm"].min())), float(max(env["wx_mm"].max(),
                                                                         env["wy_mm"].max()))
    ax1.set_ylim(lo / 2, hi * 30)
    # 눈금을 0.01, 0.1, 1 처럼 보통 숫자로 (10의 거듭제곱 표기는 Malgun Gothic에 없는 빼기 기호를 씀)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    names = {}
    for name, zz in env["elements"]:           # 같은 위치의 요소는 이름을 합쳐 한 번만 적는다
        names[round(zz, 6)] = names.get(round(zz, 6), []) + [name]
    for zz, group in names.items():
        ax1.axvline(zz, color=MUTED, lw=0.8, ls=":")
        ax1.text(zz, hi * 22, " + ".join(group), ha="center", va="top", fontsize=8)
    ax1.set_xlim(z.min() - 0.1 * (z.max() - z.min()), z.max() + 0.1 * (z.max() - z.min()))
    ax1.set_title(f"조명 빔 크기 — 익스팬더 {d.expander:g}× (가우시안 ABCD, 1/e² 반지름)", loc="left")
    ax1.set_xlabel("갈바노에서 거리 (mm)")
    ax1.set_ylabel("빔 반지름 (mm, 로그 눈금)")
    ax1.legend(loc="lower left", ncols=2, fontsize=8)
    _style(ax1)

    # --- 아래: 수집 쪽 빛 다발 반지름 (시료 → 슬릿 → 분광기 동공)
    lay, cr = d.layout, d.collection
    zc, groups = _collection_rays(d)
    zf = np.linspace(zc[0], zc[-1], 1201)
    # np.interp: 꺾은선 보간 (MATLAB interp1과 같음). 광선은 요소 사이에서 직선이라 그대로 맞음
    axis = np.max([np.abs(np.interp(zf, zc, y)) for y, _ in groups[0][1]], axis=0)
    edge = np.max([np.abs(np.interp(zf, zc, y)) for y, _ in groups[1][1]], axis=0)
    ax2.plot(zf, axis, color=SERIES[0], lw=2, label="시야 가운데 (축상 빛 다발 반지름)")
    ax2.plot(zf, edge, color=SERIES[1], lw=2, label=f"시야 끝 {cr.field_mm / 2:.2f} mm (광축에서 가장 먼 광선)")
    aps = lay.apertures
    ax2.plot([a.z_mm for a in aps], [a.radius_mm for a in aps], ls="none", marker="_", ms=22, mew=2.5,
             color=TEXT, label="렌즈·분광기 동공 반지름")
    top = 1.45 * max(max(a.radius_mm for a in aps), float(edge.max()))
    for i, a in enumerate(aps):
        text = f"L{i + 1}" if i < len(aps) - 1 else "분광기 동공"
        if a.name == cr.stop_name:
            text += " (조리개)"
        ax2.text(a.z_mm, a.radius_mm + 0.03 * top, text, ha="center", va="bottom", fontsize=8)
    ax2.axvline(lay.total_length_mm, color=MUTED, lw=0.8, ls=":")
    ax2.text(lay.total_length_mm, 0.02 * top, " 슬릿", ha="left", va="bottom", fontsize=8)
    ax2.set_ylim(0, top)
    ax2.set_title("수집 빛 다발 크기 — 선이 렌즈 반지름 표시를 넘으면 그 렌즈에서 잘림(비네팅)", loc="left")
    ax2.set_xlabel("시료에서 거리 (mm)")
    ax2.set_ylabel("반지름 (mm)")
    ax2.legend(loc="upper left", ncols=3, fontsize=8)
    _style(ax2)
    fig.tight_layout()


# ---------- 3. 시료단 / 슬릿·CCD단 ----------
def _plane(ax, wx_mm, wy_um, sweep_mm, box_w_mm, box_h_um, usable_mm, title, box_label, scale_note):
    """한 평면의 조명 라인 세기 지도. 가로 = 라인 방향(mm), 세로 = 폭 방향(µm)"""
    length = full_width(wx_mm, sweep_mm, E2)     # 1/e² 전폭 (훑기 포함)
    xmax = 0.65 * max(length, box_w_mm) * 1.1
    ymax = 1.9 * max(wy_um, box_h_um / 2)
    x = np.linspace(-xmax, xmax, 601)
    y = np.linspace(-ymax, ymax, 241)
    img = np.outer(np.exp(-2 * y ** 2 / wy_um ** 2), line_profile(x, wx_mm, sweep_mm))   # outer: 세로×가로 곱
    im = ax.imshow(img, extent=[-xmax, xmax, -ymax, ymax], origin="lower", aspect="auto", cmap=_SEQ,
                   vmin=0, vmax=1)
    if sweep_mm <= 0:      # 정지 빔: 1/e² 윤곽은 타원
        ax.add_patch(Ellipse((0, 0), 2 * wx_mm, 2 * wy_um, fill=False, ec=SERIES[0], lw=1.6,
                             label=f"조명 1/e² 윤곽 ({length:.2f} mm × {2 * wy_um:.1f} µm)"))
    else:
        ax.contour(x, y, img, levels=[E2], colors=[SERIES[0]], linewidths=1.6)
        ax.plot([], [], color=SERIES[0], lw=1.6, label=f"조명 1/e² 윤곽 ({length:.2f} mm × {2 * wy_um:.1f} µm)")
    ax.add_patch(Rectangle((-box_w_mm / 2, -box_h_um / 2), box_w_mm, box_h_um, fill=False, ec=SERIES[1],
                           lw=1.8, ls="--", label=box_label))
    for sign in (-1, 1):
        ax.axvline(sign * usable_mm / 2, color=SERIES[2], lw=1.4, ls=":",
                   label=f"쓸 만한 가운데 {usable_mm:.2f} mm" if sign < 0 else None)
    ax.set_xlim(-xmax, xmax)
    ax.set_ylim(-ymax, 1.7 * ymax)             # 위쪽은 범례 자리
    ax.set_title(title, loc="left")
    ax.set_xlabel(f"라인 방향 (mm){scale_note}")
    ax.set_ylabel("폭 방향 (µm)")
    ax.legend(loc="upper left", fontsize=8)
    _style(ax, grid=False)
    return im


def draw_planes(fig, d, profile):
    fig.clear()
    ax1, ax2 = fig.subplots(1, 2)
    cr, ir, det, spec = d.collection, d.illumination, profile.detector, profile.spectrometer
    sample = ir.points[-1]
    wx, wy_um = sample.wx_mm, sample.wy_mm * 1e3
    b = d.binning
    _plane(ax1, wx, wy_um, ir.sweep_mm, cr.field_mm, cr.slit_width_on_sample_um, ir.usable_length_mm,
           f"시료단 — 시료 픽셀 {cr.pixel_on_sample_um[b]:.1f} µm (binning {b})",
           f"수집 영역: 시야 {cr.field_mm:.2f} mm × 슬릿 투영 폭 {cr.slit_width_on_sample_um:.1f} µm", "")
    # 슬릿·CCD단: 시료의 조명 라인이 배율만큼 커진 상 (기하 상). 라인 방향은 분광기 배율도 곱해 센서 위 길이로
    m, m_spec = cr.magnification, spec.magnification
    im = _plane(ax2, wx * m * m_spec, wy_um * m, ir.sweep_mm * m * m_spec, det.sensor_spatial_mm,
                spec.slit_width_um, ir.usable_length_mm * m * m_spec,
                f"슬릿·CCD단 — 배율 {m:.2f}, 픽셀 {det.pixel_um * b:g} µm (binning {b})",
                f"센서 {det.sensor_spatial_mm:.2f} mm × 슬릿 폭 {spec.slit_width_um:g} µm",
                ", 센서 위" if m_spec == 1 else f", 센서 위 (분광기 배율 {m_spec:g})")
    # 센서 외곽 (가로 = 슬릿 방향, 세로 = 분광 방향). 세로축이 µm로 확대돼 있어 보통 양옆 변만 보인다
    sw, sh_um = det.sensor_spatial_mm, det.sensor_spectral_mm * 1e3
    outside = sh_um / 2 > ax2.get_ylim()[1]
    ax2.add_patch(Rectangle((-sw / 2, -sh_um / 2), sw, sh_um, fill=False, ec=TEXT, lw=1.3,
                            label=f"센서 외곽 {sw:.2f} × {sh_um / 1e3:.2f} mm\n(세로 = 분광 방향"
                                  + (", 위아래 변은 그림 범위 밖)" if outside else ")")))
    ax2.legend(loc="upper left", fontsize=8)      # 범례에 센서 외곽을 넣어 다시 만든다
    ax2.set_ylabel("폭 방향 (µm, 슬릿 면)")
    fig.suptitle("조명 라인의 크기 (세기는 가운데 = 1). 슬릿·CCD단은 기하 상: 얇은 렌즈, 수차·회절 번짐 없음",
                 x=0.01, ha="left", fontsize=9, color=MUTED)
    fig.subplots_adjust(left=0.06, right=0.9, top=0.87, bottom=0.1, wspace=0.24)
    cax = fig.add_axes([0.92, 0.1, 0.014, 0.77])   # 색 막대 자리 [왼쪽, 아래, 폭, 높이] (그림 전체에 대한 비율)
    fig.colorbar(im, cax=cax, label="상대 세기")


# ---------- 4. 라인 세기 분포 ----------
def draw_line_profile(fig, d, profile):
    fig.clear()
    ax = fig.subplots()
    cr, ir, fill = d.collection, d.illumination, d.illumination_fill
    wx = ir.points[-1].wx_mm
    spans = [cr.field_mm, ir.line_length_mm] + ([fill.line_length_mm] if fill is not None else [])
    xmax = 0.62 * max(spans)
    x = np.linspace(-xmax, xmax, 801)
    if ir.sweep_mm > 0:
        name = f"조명 (갈바노 훑기 {ir.sweep_mm:.2f} mm, 삼각파 시간 평균)"
    else:
        name = "조명 (갈바노 정지)"
    ax.plot(x, line_profile(x, wx, ir.sweep_mm), color=SERIES[0], lw=2,
            label=f"{name}: 1/e² 길이 {ir.line_length_mm:.2f} mm, 쓸 만한 가운데 {ir.usable_length_mm:.2f} mm")
    if fill is not None:
        ax.plot(x, line_profile(x, wx, fill.sweep_mm), color=SERIES[1], lw=2,
                label=f"조명 (갈바노로 시야를 채울 때: 훑기 {fill.sweep_mm:.2f} mm = 광학 전각 "
                      f"{fill.galvo_optical_full_deg:.2f}°, 삼각파 시간 평균)")
    # 수집 비네팅: 양쪽이 대칭이라 한쪽만 계산해 뒤집어 붙인다
    xv = np.linspace(0, xmax, 41)
    v = vignetting(d.layout, xv)
    ax.plot(np.concatenate([-xv[::-1], xv]), np.concatenate([v[::-1], v]), color=SERIES[2], lw=2, ls="--",
            label="수집 비네팅 (통과 비율)")
    for sign in (-1, 1):
        ax.axvline(sign * cr.field_mm / 2, color=TEXT, lw=1.1, ls=":")
    ax.text(cr.field_mm / 2, 1.04, f" 시야 끝 ({cr.field_mm:.2f} mm, 제한: {cr.field_limiter})", fontsize=8,
            ha="left", va="bottom")
    ax.axhline(ir.usable_level, color=MUTED, lw=0.9, ls="-.")
    ax.text(-xmax, ir.usable_level, f" 쓸 만한 기준 {ir.usable_level:.3g}", fontsize=8, va="bottom", color=MUTED)
    text = f"시야 끝/가운데 {ir.edge_to_center:.3g}, 시야 안 빛 비율 {ir.fraction_in_field:.3f}"
    if fill is not None:
        text += f"  →  시야를 채우면 {fill.edge_to_center:.3g}, {fill.fraction_in_field:.3f}"
    ax.set_title(f"라인 방향 세기 분포 — {'-'.join(f'{f:g}' for f in cr.focal_lengths)}, "
                 f"익스팬더 {d.expander:g}×\n{text}", loc="left")
    ax.set_xlim(-xmax, xmax)
    ax.set_ylim(0, 1.45)
    ax.set_xlabel("시료에서 라인 방향 위치 (mm)")
    ax.set_ylabel("상대 세기 (가운데 = 1) / 통과 비율")
    ax.legend(loc="upper left", fontsize=8)
    _style(ax)
    fig.tight_layout()


FIGURES = [("광경로", draw_ray_path), ("빔 크기", draw_beam_size), ("시료단 · CCD단", draw_planes),
           ("라인 세기 분포", draw_line_profile)]
