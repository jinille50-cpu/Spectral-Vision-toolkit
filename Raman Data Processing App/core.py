# -*- coding: utf-8 -*-
"""Raman 스펙트럼 처리 코어 (GUI 비의존).

원본 main.py의 처리 함수를 그대로 옮기고, sklearn/pandas 의존성만 numpy로 대체했다.
처리 순서: Raman shift 변환 -> (멀티프레임 평균) -> crop -> AsLS 베이스라인 -> 스무딩
"""
import re
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pywt
from scipy import sparse, stats
from scipy.ndimage import uniform_filter1d
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, peak_widths, savgol_filter
from scipy.sparse.linalg import spsolve

# 사이클로헥산 레퍼런스 피크 (cm^-1)
CYH_REFERENCE = np.array([801.3, 1028.3, 1266.4, 1444.4])
# 약한 피크까지 포함한 확장 세트 (ASTM E1840, 200~2000 cm^-1 구간)
CYH_REFERENCE_EXT = np.array([384.1, 426.3, 801.3, 1028.3, 1157.6, 1266.4, 1444.4])

LASER_PRESETS = ["488", "532", "632.8", "785", "830"]
SMOOTHING_METHODS = ["Raw Data", "S-G filter", "Moving Average", "Wavelet Denoising"]


# ---------------------------------------------------------------- 파일 입출력
def read_xy(path):
    """앞의 두 값이 숫자인 줄만 읽음. 헤더나 빈 줄은 건너뜀. (N, 2) 배열 반환."""
    rows = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = re.split(r"[,\s]+", line.strip())
            try:
                rows.append([float(parts[0]), float(parts[1])])
            except (ValueError, IndexError):
                continue
    return np.array(rows)


def unique_names(names):
    """같은 이름이 있으면 _2, _3 을 붙여 겹치지 않게 만듦."""
    used, out = set(), []
    for n in names:
        base = n.strip() or "unnamed"
        name, k = base, 2
        while name in used:
            name = f"{base}_{k}"
            k += 1
        used.add(name)
        out.append(name)
    return out


# ---------------------------------------------------------------- 알고리즘
def nm_to_raman_shift(x_nm, laser_nm):
    """파장(nm) -> 라만 시프트(cm^-1)."""
    x_nm = np.asarray(x_nm, dtype=float)
    return 1 / (float(laser_nm) * 1e-7) - 1 / (x_nm * 1e-7)


def AsLS(y, lam_exp=5, p_exp=3):
    """AsLS baseline. lam = 10**lam_exp, p = 10**(-p_exp). 반환값: baseline z"""
    lam = 10.0 ** lam_exp
    p = 10.0 ** (-p_exp)
    y = np.asarray(y, dtype=float)
    L = len(y)
    D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L - 2), dtype=float)
    H = lam * D.dot(D.T)
    w = np.ones(L)
    for _ in range(10):
        W = sparse.spdiags(w, 0, L, L)
        z = spsolve((W + H).tocsc(), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def SGfilter(data, window_length=11, polyorder=3):
    """Savitzky-Golay. 창 길이는 홀수여야 하므로 짝수면 1 올림, 최소 polyorder+2."""
    w = int(window_length)
    if w % 2 == 0:
        w += 1
    w = max(w, polyorder + 2)
    return savgol_filter(data, window_length=w, polyorder=polyorder)


def MovingAverage(data, window_length=5):
    """이동 평균 (입력과 같은 길이로 반환)."""
    return uniform_filter1d(np.asarray(data, dtype=float), size=max(1, int(window_length)), mode="nearest")


def WaveletDenoising(data, wavelet="sym8", level=4):
    """웨이블릿 노이즈 제거 (입력과 같은 길이로 반환)."""
    data = np.asarray(data, dtype=float)
    level = min(int(level), pywt.dwt_max_level(len(data), pywt.Wavelet(wavelet).dec_len))
    level = max(level, 1)
    coeffs = pywt.wavedec(data, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    threshold = sigma * np.sqrt(2 * np.log(len(data)))
    coeffs[1:] = [pywt.threshold(c, threshold, mode="soft") for c in coeffs[1:]]
    return pywt.waverec(coeffs, wavelet)[: len(data)]


def grubbs_mean(Yf, alpha=0.01, max_remove=3):
    """Yf: (프레임 수, 픽셀 수). 픽셀마다 프레임 방향으로 위쪽 이상치(코스믹 레이)를
    Grubbs 검정으로 제거한 뒤 평균. 반환: 평균 스펙트럼, 제거된 점 개수"""
    Yf = np.array(Yf, dtype=float)
    removed = 0
    cols = np.arange(Yf.shape[1])
    for _ in range(max_remove):
        n = np.sum(~np.isnan(Yf), axis=0)
        mean = np.nanmean(Yf, axis=0)
        std = np.nanstd(Yf, axis=0, ddof=1)
        idx = np.nanargmax(Yf, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            G = (Yf[idx, cols] - mean) / std
        t = stats.t.ppf(1 - alpha / n, n - 2)
        Gcrit = (n - 1) / np.sqrt(n) * np.sqrt(t**2 / (n - 2 + t**2))
        out = (G > Gcrit) & (n > 3)
        if not out.any():
            break
        Yf[idx[out], cols[out]] = np.nan
        removed += int(out.sum())
    return np.nanmean(Yf, axis=0), removed


def average_frames(x, y, n_frames):
    """세로로 n_frames개 쌓인 스펙트럼을 (첫 프레임 x, Grubbs 평균 y)로 반환."""
    n = int(n_frames)
    if n < 1 or len(y) % n != 0:
        raise ValueError(f"Data length {len(y)} is not divisible by {n} frames.")
    x = np.asarray(x, dtype=float).reshape(n, -1)[0]
    y_mean, _ = grubbs_mean(np.asarray(y, dtype=float).reshape(n, -1))
    return x, y_mean


def fit_calibration(measured, reference=CYH_REFERENCE):
    """측정 피크 위치 -> 레퍼런스 선형 피팅. (slope, intercept) 반환."""
    measured = np.asarray(measured, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if len(measured) != len(reference):
        raise ValueError(f"Need {len(reference)} peaks, got {len(measured)}.")
    slope, intercept = np.polyfit(measured, reference, 1)
    return float(slope), float(intercept)


def gaussian_center(x, y, i):
    """i번째 점 근처 피크에 가우시안 + 상수 배경을 피팅해 중심 위치를 반환.
    피팅이 실패하거나 중심이 창 밖으로 나가면 x[i] (꼭짓점 픽셀)를 그대로 반환.
    반환: (중심, 피팅 파라미터 또는 None, 피팅에 쓴 구간 인덱스 slice)"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    # 반치폭(FWHM, 점 개수 단위)을 재서 피팅 창을 정함: 꼭짓점 ± 1.5*FWHM
    w = peak_widths(y, [i], rel_height=0.5)[0][0]
    half = int(np.clip(np.ceil(1.5 * w), 3, 30))
    sl = slice(max(i - half, 0), min(i + half + 1, len(y)))
    xs, ys = x[sl], y[sl]
    dx = abs(x[min(i + 1, len(x) - 1)] - x[max(i - 1, 0)]) / 2
    sigma0 = max(w * dx / 2.355, dx)  # FWHM = 2.355 * sigma
    p0 = [y[i] - ys.min(), x[i], sigma0, ys.min()]
    try:
        p, _ = curve_fit(gauss, xs, ys, p0=p0, maxfev=2000)
    except (RuntimeError, ValueError):
        return float(x[i]), None, sl
    if not (min(xs) < p[1] < max(xs)) or p[0] <= 0:
        return float(x[i]), None, sl
    return float(p[1]), p, sl


def gauss(x, a, mu, sigma, c):
    return a * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + c


def match_cyh_peaks(x, y, reference=CYH_REFERENCE, gaussian=True, tol=None):
    """사이클로헥산 피크를 레퍼런스에 자동으로 짝지음 (강도 문턱값 없음).

    1) 스펙트럼을 최대값으로 나눠 정규화 -> 장비마다 강도 스케일이 달라도 같은 기준.
    2) 낮은 상대 prominence(1%)로 후보 피크를 넉넉히 찾음.
    3) 기본 4개 레퍼런스 패턴(801/1028/1266/1444)을 통째로 옮겨 보며
       후보 피크와 가장 잘 겹치는 X 오프셋을 찾음 (캘리브레이션 전 어긋남 흡수).
    4) 각 레퍼런스에 대해 (ref + 오프셋) ± tol 안에서 가장 뚜렷한 후보를 고름.
    5) gaussian=True면 고른 피크마다 가우시안 피팅으로 중심을 서브픽셀 단위로 구함.

    반환: list of dict(ref, idx, center, fit, sl). 못 찾은 레퍼런스는 빠짐."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    reference = np.asarray(reference, dtype=float)
    dx = np.median(np.abs(np.diff(x)))
    if tol is None:
        tol = max(10.0, 4 * dx)  # 매칭 허용 오차 (cm^-1), 해상도가 낮으면 넓힘

    yn = y / np.max(y)
    idx, props = find_peaks(yn, prominence=0.01)
    if len(idx) == 0:
        return []
    pos, prom = x[idx], props["prominences"]

    def score(offset):
        s = 0.0
        for r in CYH_REFERENCE:
            near = np.abs(pos - (r + offset)) <= tol
            if near.any():
                s += prom[near].max()
        return s

    # 후보 오프셋: 상위 피크 하나를 기본 레퍼런스 하나에 맞춘 모든 경우
    top = np.argsort(prom)[::-1][:10]
    offsets = [pos[k] - r for k in top for r in CYH_REFERENCE]
    offset = max(offsets, key=score)

    out, used = [], set()
    for r in reference:
        near = np.where(np.abs(pos - (r + offset)) <= tol)[0]
        near = [k for k in near if k not in used]
        if not near:
            continue
        k = max(near, key=lambda k: prom[k])
        used.add(k)
        i = int(idx[k])
        if gaussian:
            center, fit, sl = gaussian_center(x, y, i)
        else:
            center, fit, sl = float(x[i]), None, slice(i, i + 1)
        out.append(dict(ref=float(r), idx=i, center=center, fit=fit, sl=sl))
    return out


# ---------------------------------------------------------------- 파이프라인
@dataclass
class ProcessParams:
    raman_shift: bool = True
    laser_nm: float = 532.0
    slope: float = 1.0
    intercept: float = 0.0
    multiframe: bool = False
    n_frames: int = 10
    crop: Optional[Tuple[float, float]] = None
    lam_exp: int = 5
    p_exp: int = 3
    smoothing: str = "Raw Data"
    span: int = 11


@dataclass
class ProcessResult:
    x: np.ndarray
    y: np.ndarray
    baseline: np.ndarray
    corrected: np.ndarray
    xlabel: str


def process_spectrum(x_axis, y_axis, P: ProcessParams) -> ProcessResult:
    """원본 MainWindow.process 와 동일한 순서. 실패 시 ValueError."""
    x_axis = np.asarray(x_axis, dtype=float)
    y_axis = np.asarray(y_axis, dtype=float)

    # 1) X축 변환 (+ 캘리브레이션)
    if P.raman_shift:
        X = nm_to_raman_shift(x_axis, P.laser_nm)
        X = P.slope * X + P.intercept
        xlabel = "Raman shift (cm⁻¹)"
    else:
        X = x_axis
        xlabel = "Wavelength (nm)"
    Y = y_axis

    # 1-1) 멀티프레임 평균
    if P.multiframe:
        X, Y = average_frames(X, Y, P.n_frames)

    # 2) crop
    if P.crop is not None:
        start, end = sorted(P.crop)
        mask = (X >= start) & (X <= end)
        if mask.sum() < 10:
            raise ValueError("Fewer than 10 points in the selected X range.")
        X, Y = X[mask], Y[mask]

    # 3) baseline
    baseline = AsLS(Y, lam_exp=P.lam_exp, p_exp=P.p_exp)
    Ycorr = Y - baseline

    # 4) smoothing
    if P.smoothing == "S-G filter":
        Ycorr = SGfilter(Ycorr, window_length=P.span)
    elif P.smoothing == "Moving Average":
        Ycorr = MovingAverage(Ycorr, window_length=P.span)
    elif P.smoothing == "Wavelet Denoising":
        Ycorr = WaveletDenoising(Ycorr, level=P.span)

    return ProcessResult(X, Y, baseline, Ycorr, xlabel)
