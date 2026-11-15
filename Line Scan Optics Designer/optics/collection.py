"""수집 계산 (얇은 렌즈 근축 광선 추적, 수차 없음).

좌표: 광축 z, 높이 y(mm), 기울기 u(rad, 근축이므로 tan≈sin≈u).
NA는 근축 기울기 u로 정의하고 F수 = 1/(2·NA)로 맞춘다.

구성 (시료 → 슬릿 → 분광기):
  시료 --g0-- L1 --g1-- L2 --g2-- L3 --g3-- L4 --(계산된 상 거리)-- 슬릿 --f_spec-- 분광기 동공
분광기 동공: 슬릿에서 분광기 초점거리만큼 떨어진 콜리메이팅 거울, 지름 = f_spec / F수.
렌즈들과 분광기 동공 중 축상 광선을 가장 먼저 자르는 것이 조리개(stop).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .models import Detector, Spectrometer

INCH1_MM = 25.4
INCH2_MM = 50.8


def default_gaps(focal_lengths) -> list:
    """4f 릴레이 간격: [f1, f1+f2, f2+f3, f3+f4, ...]"""
    f = list(focal_lengths)
    return [f[0]] + [f[i] + f[i + 1] for i in range(len(f) - 1)]


@dataclass
class Aperture:
    name: str
    z_mm: float          # 시료에서 거리
    radius_mm: float
    A: float             # 이 면에서 높이 y = A·h + B·u0  (h: 시료 높이, u0: 시료 쪽 기울기)
    B: float


@dataclass
class Layout:
    """근축 추적 결과"""
    apertures: list               # 렌즈들 + 분광기 동공
    magnification: float          # 시료 → 슬릿 (부호 포함)
    image_distance_mm: float      # L_last → 슬릿
    total_length_mm: float        # 시료 → 슬릿
    image_slope_B: float          # 슬릿에서 기울기 = C·h + D·u0 의 D (축상 광선)


def trace_layout(lenses: list, gaps_mm: list, spec: Spectrometer,
                 diameter_override_mm: float | None = None) -> Layout:
    """렌즈 목록과 간격으로 근축 추적. 두 기본 광선 (h=1,u=0), (h=0,u=1)을 같이 추적."""
    if len(gaps_mm) != len(lenses):
        raise ValueError("간격 수는 렌즈 수와 같아야 합니다 (시료→L1 포함)")
    # ray[:,0] = (h=1,u=0) 광선, ray[:,1] = (h=0,u=1) 광선. 행 0 = y, 행 1 = u
    ray = np.array([[1.0, 0.0], [0.0, 1.0]])
    z = 0.0
    aps = []
    for i, (lens, g) in enumerate(zip(lenses, gaps_mm)):
        ray[0] += ray[1] * g          # 자유 공간 전파: y ← y + u·d
        z += g
        d = diameter_override_mm if diameter_override_mm else lens.diameter_mm
        aps.append(Aperture(f"L{i + 1} ({lens.id})", float(z), d / 2, float(ray[0, 0]), float(ray[0, 1])))
        ray[1] -= ray[0] / lens.f_mm  # 얇은 렌즈: u ← u − y/f
    # 상 위치: 축상 광선(h=0,u=1)의 높이가 0이 되는 곳
    if abs(ray[1, 1]) < 1e-15:
        raise ValueError("마지막 렌즈 뒤에 상이 생기지 않습니다 (무한 초점)")
    s_img = float(-ray[0, 1] / ray[1, 1])
    if s_img <= 0:
        raise ValueError(f"상이 마지막 렌즈 앞에 생깁니다 (허상, 거리 {s_img:.1f} mm) — 간격 확인")
    ray[0] += ray[1] * s_img
    z += s_img
    mag = float(ray[0, 0])
    img_slope_B = float(ray[1, 1])
    z_slit = z
    # 분광기 동공(콜리메이팅 거울)
    ray[0] += ray[1] * spec.focal_length_mm
    z += spec.focal_length_mm
    aps.append(Aperture("분광기 동공", z, spec.focal_length_mm / spec.f_number / 2,
                        float(ray[0, 0]), float(ray[0, 1])))
    return Layout(aps, mag, s_img, z_slit, img_slope_B)


def stop_and_na(layout: Layout):
    """축상 광선 기준 조리개와 시료 쪽 NA. 반환 (조리개 index, NA)"""
    u_max = [ap.radius_mm / abs(ap.B) for ap in layout.apertures]
    k = int(np.argmin(u_max))
    return k, float(u_max[k])


def chief_coef(layout: Layout, stop: int) -> float:
    """주광선 기울기 u_c = c·h. 조리개 가운데(y=0)를 지나도록."""
    s = layout.apertures[stop]
    return -s.A / s.B


def vignetting(layout: Layout, h_mm, n_grid: int = 81) -> np.ndarray:
    """시료 높이 h에서 통과 비율 (동공 면적 기준, 1 = 비네팅 없음).
    동공(단위 원)을 격자로 나눠 각 광선이 모든 개구를 통과하는지 센다."""
    stop, na = stop_and_na(layout)
    c = chief_coef(layout, stop)
    t = np.linspace(-1, 1, n_grid)
    px, py = np.meshgrid(t, t)            # meshgrid: MATLAB meshgrid와 같음
    inside = px ** 2 + py ** 2 <= 1
    px, py = px[inside], py[inside]
    h_arr = np.atleast_1d(np.asarray(h_mm, dtype=float))
    out = np.empty(h_arr.shape)
    for j, h in enumerate(h_arr):
        ok = np.ones(px.shape, dtype=bool)
        for ap in layout.apertures:
            x = (ap.A + ap.B * c) * h + ap.B * na * px   # 주광선 높이 + 동공 내 위치
            y = ap.B * na * py
            ok &= x ** 2 + y ** 2 <= ap.radius_mm ** 2 * (1 + 1e-12)
        out[j] = ok.mean()
    return out


def lens_field_limit_mm(layout: Layout) -> float:
    """주광선이 어느 개구 가장자리에 닿는 시료 높이 ×2 (그 위치에서 비네팅 약 50%)."""
    stop, _ = stop_and_na(layout)
    c = chief_coef(layout, stop)
    lim = [ap.radius_mm / abs(ap.A + ap.B * c) for ap in layout.apertures
           if abs(ap.A + ap.B * c) > 1e-12]
    return 2 * float(min(lim)) if lim else float("inf")


def transmission(lenses: list, filters: list) -> float:
    """렌즈 공기-유리 면마다 (1−Ravg), 필터 투과율을 모두 곱함"""
    t = 1.0
    for lens in lenses:
        if lens.ravg is None:
            raise ValueError(f"{lens.id}: ravg(면 반사율)가 없어 투과 효율을 계산할 수 없습니다")
        t *= (1 - lens.ravg) ** lens.air_glass_surfaces
    for f in filters:
        t *= f.transmission
    return t


@dataclass
class CollectionResult:
    focal_lengths: list
    gaps_mm: list
    magnification: float              # |M|
    total_length_mm: float            # 시료 → 슬릿
    image_distance_mm: float          # 마지막 렌즈 → 슬릿
    pixel_on_sample_um: dict          # binning → µm
    field_mm: float
    field_limiter: str
    field_candidates: dict            # 이름 → mm (None = 모름)
    na: float                         # 유효 NA (시료 쪽)
    stop_name: str
    na_lens_only: float               # 분광기 빼고 렌즈만의 NA
    image_f_number_lens: float        # 렌즈만으로 슬릿 쪽 F수
    f_match: str                      # "넘침" / "모자람" / "맞음"
    grating_fill: float               # 격자 채움(지름 비) = F_spec / F_img_lens, 1 넘으면 넘침
    slit_width_on_sample_um: float
    depth_of_focus_um: float
    transmission: float
    vignetting_positions_mm: list     # 시료 위치 (가운데=0 ~ 시야 끝)
    vignetting_2in: list
    vignetting_1in: list
    vignetting_mean: float            # 실제 렌즈 지름, 시야 전체 평균
    illumination_efficiency: float
    relative_signal: float
    notes: list = field(default_factory=list)
    vignetting_edge: float = 1.0      # 시야 끝에서 통과 비율 (실제 렌즈 지름)


def compute_collection(lenses: list, spec: Spectrometer, det: Detector, filters: list,
                       wavelength_nm: float, gaps_mm: list | None = None,
                       illumination_efficiency: float = 1.0,
                       n_positions: int = 5) -> CollectionResult:
    """수집 계산 전체.
    illumination_efficiency: 조명 효율(시야 안 빛 비율). 조명 계산(B-002) 전에는 1로 둔다."""
    fs = [l.f_mm for l in lenses]
    gaps = list(gaps_mm) if gaps_mm is not None else default_gaps(fs)
    lay = trace_layout(lenses, gaps, spec)
    M = abs(lay.magnification)
    notes = []

    # 시료 픽셀 크기 (슬릿 방향, binning별). 분광기 배율 포함
    m_total = M * spec.magnification
    px = {b: det.pixel_um * b / m_total for b in det.binning_options}

    # 조리개, NA
    stop, na = stop_and_na(lay)
    lens_aps = lay.apertures[:-1]
    na_lens = float(min(ap.radius_mm / abs(ap.B) for ap in lens_aps))
    u_img_lens = abs(lay.image_slope_B) * na_lens        # 렌즈만일 때 슬릿 쪽 기울기
    f_img_lens = 1 / (2 * u_img_lens)
    fill = spec.f_number / f_img_lens
    if fill > 1.02:
        f_match = "넘침"     # 렌즈 쪽 빛 원뿔이 분광기보다 큼 → 분광기가 잘라냄
    elif fill < 0.98:
        f_match = "모자람"   # 격자를 다 못 채움
    else:
        f_match = "맞음"

    # 시야
    cand = {
        "센서": det.sensor_spatial_mm / m_total,
        "슬릿 높이": spec.slit_height_mm / M if spec.slit_height_mm else None,
        "렌즈 지름": lens_field_limit_mm(lay),
    }
    known = {k: v for k, v in cand.items() if v is not None}
    limiter = min(known, key=known.get)   # 값이 가장 작은 키
    field_mm = known[limiter]
    if cand["슬릿 높이"] is None:
        notes.append("슬릿 높이 모름(null) — 시야 제한 후보에서 제외")

    # 비네팅: 가운데~시야 끝, 1인치/2인치 비교
    pos = np.linspace(0, field_mm / 2, n_positions)
    v2 = vignetting(trace_layout(lenses, gaps, spec, INCH2_MM), pos)
    v1 = vignetting(trace_layout(lenses, gaps, spec, INCH1_MM), pos)
    v_act = vignetting(lay, np.linspace(0, field_mm / 2, 41))
    v_mean = float(v_act.mean())   # 위치를 고르게 나눴으므로 단순 평균 = 시야 평균

    # 슬릿 투영 폭, 초점 깊이 (Shillaber 식: λ/NA² + e/(M·NA), e = 검출기 픽셀)
    slit_on_sample = spec.slit_width_um / M
    lam_um = wavelength_nm * 1e-3
    dof = lam_um / na ** 2 + det.pixel_um / (m_total * na)

    t = transmission(lenses, filters)
    signal = na ** 2 * illumination_efficiency * v_mean * t

    return CollectionResult(
        focal_lengths=fs, gaps_mm=gaps, magnification=M,
        total_length_mm=lay.total_length_mm, image_distance_mm=lay.image_distance_mm,
        pixel_on_sample_um=px, field_mm=field_mm, field_limiter=limiter, field_candidates=cand,
        na=na, stop_name=lay.apertures[stop].name, na_lens_only=na_lens,
        image_f_number_lens=f_img_lens, f_match=f_match, grating_fill=fill,
        slit_width_on_sample_um=slit_on_sample, depth_of_focus_um=dof, transmission=t,
        vignetting_positions_mm=pos.tolist(), vignetting_2in=v2.tolist(), vignetting_1in=v1.tolist(),
        vignetting_mean=v_mean, illumination_efficiency=illumination_efficiency,
        relative_signal=signal, notes=notes, vignetting_edge=float(v_act[-1]),
    )


def compute_collection_from_profile(profile, catalog, illumination_efficiency: float = 1.0):
    """프로필 + 재고로 수집 계산"""
    profile.check_lenses(catalog)
    lenses = [catalog.get(i) for i in profile.collection.lenses]
    return compute_collection(lenses, profile.spectrometer, profile.detector, profile.filters,
                              profile.laser.wavelength_nm, profile.collection.gaps_mm,
                              illumination_efficiency)
