"""분광 계산: 스펙트럼 범위, 픽셀당 파수 간격, 분해능.

격자식: m·λ = d·(sin α + sin β),  α − β = δ (편향각, 0이면 Littrow 근사)
검출기 위치 x에서 회절각 β(x) = β0 + atan(x / f).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .models import Detector, Spectrometer


def shift_to_nm(laser_nm: float, shift_cm) -> np.ndarray:
    """라만 이동(cm⁻¹) → 파장(nm). 1e7/λ(nm) = 파수(cm⁻¹)"""
    return 1e7 / (1e7 / laser_nm - np.asarray(shift_cm, dtype=float))


def nm_to_shift(laser_nm: float, nm) -> np.ndarray:
    return 1e7 / laser_nm - 1e7 / np.asarray(nm, dtype=float)


@dataclass
class SpectralResult:
    center_nm: float
    range_nm: tuple            # (최소, 최대)
    range_shift_cm: tuple      # (최소, 최대) 라만 이동
    cm_per_pixel_center: float
    cm_per_pixel_mean: float
    dispersion_nm_per_mm: float     # 가운데 역선형분산
    resolution_cm: float            # max(슬릿 폭, 2 픽셀) × 분산
    resolution_limit: str           # "슬릿" 또는 "픽셀"
    pixel_wavelengths_nm: np.ndarray


def compute_spectral(laser_nm: float, spec: Spectrometer, det: Detector) -> SpectralResult:
    d_nm = 1e6 / spec.grating_lines_per_mm          # 홈 간격 (nm)
    m = spec.order
    lam_c = float(shift_to_nm(laser_nm, spec.center_shift_cm))
    half_dev = math.radians(spec.deviation_deg) / 2
    s = m * lam_c / (2 * d_nm * math.cos(half_dev))
    if not (0 < s < 1):
        raise ValueError(f"격자식 해 없음: 중심 {lam_c:.1f} nm, {spec.grating_lines_per_mm} l/mm, 차수 {m}")
    psi = math.asin(s)                               # (α+β)/2
    alpha, beta0 = psi + half_dev, psi - half_dev

    # 검출기 면 위 픽셀 가운데 위치 (mm), 분광기 배율은 초점거리 쪽에 반영 (출사 f = f·배율)
    f_out = spec.focal_length_mm * spec.magnification
    n = det.pixels_spectral
    x = (np.arange(n) - (n - 1) / 2) * det.pixel_um * 1e-3
    beta = beta0 + np.arctan(x / f_out)
    lam = d_nm * (np.sin(alpha) + np.sin(beta)) / m
    shift = nm_to_shift(laser_nm, lam)

    disp = d_nm * math.cos(beta0) / (m * f_out)      # nm/mm (가운데)
    disp_cm = disp * 1e7 / lam_c ** 2                 # cm⁻¹/mm
    px_mm = det.pixel_um * 1e-3
    slit_img_mm = spec.slit_width_um * 1e-3 * spec.magnification
    if slit_img_mm >= 2 * px_mm:
        width, limit = slit_img_mm, "슬릿"
    else:
        width, limit = 2 * px_mm, "픽셀"

    return SpectralResult(
        center_nm=lam_c,
        range_nm=(float(lam.min()), float(lam.max())),
        range_shift_cm=(float(shift.min()), float(shift.max())),
        cm_per_pixel_center=disp_cm * px_mm,
        cm_per_pixel_mean=float(abs(shift[-1] - shift[0]) / (n - 1)),
        dispersion_nm_per_mm=disp,
        resolution_cm=width * disp_cm,
        resolution_limit=limit,
        pixel_wavelengths_nm=lam,
    )
