"""측정 시간 계산 (라인스캔으로 면적 전체를 찍는 데 걸리는 시간).

정의:
  면적 = [가로, 세로] mm. 라인은 세로 방향으로 놓이고, 가로 방향으로 스캔하며 찍는다.
  줄 수 = 세로를 라인 길이로 나눈 띠(strip) 개수            = ceil(세로 / 라인 길이)
  장 수 = 띠 하나에서 찍는 프레임(노출 1번 = 1장) 수         = ceil(가로 / 스캔 스텝)
  전체 장 수 = 줄 수 × 장 수
  노출 = max(원하는 노출, 검출기 최소 노출)
  한 장 시간 = max(노출, 읽기)   ← 연속 획득(frame transfer)이라 읽기가 노출과 겹침
  전체 시간 = 줄 수 × (장 수 × 한 장 시간 + 줄마다 고정 오버헤드)
스테이지는 연속 이동이라 장마다 이동 시간은 없다. 띠 사이 겹침은 없음.
라인 길이 = min(수집 시야, 조명의 쓸 만한 가운데). 스캔 스텝 기본 = 시료 픽셀 크기(binning 반영).

노출 비교 모드 (조합끼리 비교할 때):
  same_exposure: 모든 조합에 같은 노출
  same_snr     : 기준(조합·binning·노출) 대비 픽셀 신호에 반비례하게 노출 조정 (최소 노출 아래로는 안 내림)
                 픽셀 신호 = 상대 신호(NA²×조명 효율×비네팅×투과) × binning
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .collection import compute_collection
from .illumination import check_galvo_angle, compute_illumination, required_galvo_scan

_EPS = 1e-9   # 50/0.05 같은 나눗셈이 1000.0000001로 나와 한 칸 더 세는 것을 막는 여유


@dataclass
class ScanTimeResult:
    area_mm: list                     # [가로(스캔 방향), 세로(라인 방향)]
    line_length_mm: float             # 한 번에 찍는 라인 길이
    step_um: float                    # 스캔 스텝
    n_strips: int                     # 줄 수
    frames_per_strip: int             # 줄 하나의 장 수
    n_frames: int                     # 전체 장 수
    exposure_request_s: float | None  # 원하는 노출 (None = 최소 노출로)
    min_exposure_s: float | None      # 검출기 최소 노출 (None = 모름)
    exposure_s: float | None          # 실제 쓴 노출 (None = 계산 불가)
    exposure_clamped: bool            # 원하는 노출이 최소 노출보다 짧아 올려 잡았는지
    readout_s: float | None           # 읽기 시간 (None = 모름 → 노출만)
    frame_time_s: float | None        # 한 장 시간 = max(노출, 읽기)
    line_overhead_s: float            # 줄마다 고정 오버헤드
    total_time_s: float | None        # None = 노출을 몰라 계산 불가
    notes: list = field(default_factory=list)


def compute_scan_time(area_mm, line_length_mm: float, step_um: float,
                      exposure_s: float | None = None,
                      min_exposure_s: float | None = None,
                      readout_s: float | None = None,
                      line_overhead_s: float = 0.0) -> ScanTimeResult:
    """면적, 라인 길이, 스캔 스텝, 노출로 줄 수/장 수/전체 시간.
    exposure_s: 원하는 노출. None이면 최소 노출을 쓴다. 둘 다 None이면 시간은 None(장 수만)."""
    w, h = area_mm
    for name, v in (("가로", w), ("세로", h), ("라인 길이", line_length_mm), ("스캔 스텝", step_um)):
        if not v > 0:
            raise ValueError(f"측정 시간: {name}는 양수여야 합니다 (현재 {v!r})")
    for name, v in (("노출", exposure_s), ("최소 노출", min_exposure_s), ("읽기 시간", readout_s)):
        if v is not None and not v > 0:
            raise ValueError(f"측정 시간: {name}은 양수여야 합니다 (현재 {v!r})")
    if not line_overhead_s >= 0:
        raise ValueError(f"측정 시간: 줄 오버헤드는 0 이상이어야 합니다 (현재 {line_overhead_s!r})")

    n_strips = max(1, math.ceil(h / line_length_mm - _EPS))
    per_strip = max(1, math.ceil(w / (step_um * 1e-3) - _EPS))
    n_frames = n_strips * per_strip

    notes = []
    clamped = False
    if exposure_s is None:
        exp = min_exposure_s
        if exp is None:
            notes.append("노출과 최소 노출을 모두 몰라 전체 시간 계산 불가 (장 수만 계산)")
    else:
        exp = exposure_s
        if min_exposure_s is None:
            notes.append("최소 노출 모름(null) — 원하는 노출을 그대로 사용")
        elif exposure_s < min_exposure_s:
            exp = min_exposure_s
            clamped = True
            notes.append(f"원하는 노출 {exposure_s:g} s < 최소 노출 {min_exposure_s:g} s → 최소 노출 사용")
    frame = total = None
    if exp is not None:
        frame = max(exp, readout_s) if readout_s is not None else exp
        total = n_strips * (per_strip * frame + line_overhead_s)

    return ScanTimeResult(area_mm=[w, h], line_length_mm=line_length_mm, step_um=step_um,
                          n_strips=n_strips, frames_per_strip=per_strip, n_frames=n_frames,
                          exposure_request_s=exposure_s, min_exposure_s=min_exposure_s,
                          exposure_s=exp, exposure_clamped=clamped, readout_s=readout_s,
                          frame_time_s=frame, line_overhead_s=line_overhead_s,
                          total_time_s=total, notes=notes)


def effective_line_length(collection_result, illumination_result=None):
    """한 번에 찍는 라인 길이 = min(수집 시야, 조명의 쓸 만한 가운데 길이). 반환 (mm, 제한 요인)
    조명 결과를 안 주면 수집 시야만 쓴다."""
    cand = {"수집 시야": collection_result.field_mm}
    if illumination_result is not None:
        cand["조명 라인(쓸 만한 가운데)"] = illumination_result.usable_length_mm
    limiter = min(cand, key=cand.get)   # 값이 가장 작은 키
    return cand[limiter], limiter


# ---------- 같은 신호 대 잡음비 모드 ----------
def pixel_signal(collection_result, binning: int, illumination_result=None) -> float:
    """binning한 픽셀 하나의 상대 신호 (같은 노출 기준) = 상대 신호 × binning.
    조명 결과를 주면 조명 효율을 그 조명의 '시야 안 빛 비율'로 바꿔 넣는다."""
    cr = collection_result
    eff = (illumination_result.fraction_in_field if illumination_result is not None
           else cr.illumination_efficiency)
    return cr.relative_signal / cr.illumination_efficiency * eff * binning


def _combo(profile, catalog, ids, expander, use_illumination):
    """렌즈 id 목록 하나의 수집·조명 계산. 반환 (수집 결과, 조명 결과 또는 None)"""
    lenses = [catalog.get(i) for i in ids]
    cr = compute_collection(lenses, profile.spectrometer, profile.detector, profile.filters,
                            profile.laser.wavelength_nm)
    ir = None
    if use_illumination:
        # 시료부 렌즈 = 수집 L1 (조명 계산과 같은 정의)
        ir = compute_illumination(profile.laser, profile.illumination, lenses[0].f_mm, cr.gaps_mm[0],
                                  cr.field_mm, cr.slit_width_on_sample_um, cr.pixel_on_sample_um,
                                  profile.sample.max_intensity_w_cm2, expander)
    return cr, ir


def reference_signal(profile, catalog, expander: float | None = None,
                     use_illumination: bool = True) -> float | None:
    """기준 조건(profile.scan의 reference_lenses, reference_binning)의 픽셀 신호. 기준이 없으면 None."""
    sc = profile.scan
    if sc.reference_lenses is None or sc.reference_binning is None:
        return None
    m = expander if expander is not None else profile.illumination.expander_magnifications[0]
    cr, ir = _combo(profile, catalog, sc.reference_lenses, m, use_illumination)
    return pixel_signal(cr, sc.reference_binning, ir)


# ---------- 프로필 연결 ----------
def scan_time_by_binning(collection_result, det, area_mm, illumination_result=None,
                         exposure_s: float | None = None, step_um: float | None = None,
                         line_overhead_s: float = 0.0, ref_signal: float | None = None) -> dict:
    """binning별 측정 시간. 반환 {binning: ScanTimeResult}.
    step_um: None이면 스캔 스텝 = 그 binning의 시료 픽셀.
    ref_signal: 주면 같은 신호 대 잡음비 모드 (exposure_s = 기준 조건의 노출, 픽셀 신호에 반비례해 조정)."""
    length, limiter = effective_line_length(collection_result, illumination_result)
    out = {}
    for b, px in collection_result.pixel_on_sample_um.items():
        exp = exposure_s
        if exp is not None and ref_signal is not None:
            exp = exposure_s * ref_signal / pixel_signal(collection_result, b, illumination_result)
        r = compute_scan_time(area_mm, length, step_um if step_um is not None else px, exp,
                              det.min_exposure_s, det.readout_s, line_overhead_s)
        r.notes.insert(0, f"라인 길이 제한: {limiter}")
        out[b] = r
    return out


def compute_scan_time_from_profile(profile, collection_result, illumination_result=None,
                                   exposure_s: float | None = None, area_mm=None,
                                   step_um: float | None = None,
                                   ref_signal: float | None = None) -> dict:
    """프로필의 측정 면적·최소 노출·읽기 시간·줄 오버헤드로 binning별 측정 시간.
    exposure_s, step_um을 안 주면 프로필 scan 값(기본 노출, 스텝)을 쓴다.
    ref_signal(reference_signal()의 값)을 주면 같은 신호 대 잡음비 모드, 안 주면 같은 노출."""
    sc = profile.scan
    area = area_mm if area_mm is not None else profile.sample.area_mm
    return scan_time_by_binning(collection_result, profile.detector, area, illumination_result,
                                exposure_s if exposure_s is not None else sc.exposure_s,
                                step_um if step_um is not None else sc.step_um,
                                sc.line_overhead_s, ref_signal)


def scan_time_table(profile, catalog, combos, area_mm=(50.0, 50.0), expander: float | None = None,
                    binning: int | None = None, exposure_s: float | None = None,
                    use_illumination: bool = True, exposure_mode: str | None = None,
                    step_um: float | None = None) -> list:
    """조합별 측정 시간 표 (기본 5×5 cm). combos: 재고 렌즈 id 목록의 목록 (각각 시료 쪽부터, 4f 간격).
    안 준 값은 프로필에서: 익스팬더 = 목록 첫 배율, binning = scan.reference_binning,
    노출 = scan.exposure_s, 모드 = scan.exposure_mode, 스텝 = scan.step_um(없으면 시료 픽셀).
    반환: 조합마다 dict (lenses, field_mm, illum_usable_mm, line_length_mm, line_limiter,
    galvo_deg_for_field, galvo_limit_full_deg, galvo_over_limit, galvo_warning, binning, step_um, n_strips, frames_per_strip, n_frames, exposure_mode,
    signal_vs_ref, exposure_s, exposure_clamped, frame_time_s, total_time_s).
    use_illumination=False면 라인 길이 = 수집 시야 (조명 라인이 시야를 다 채운다고 볼 때).
    galvo_deg_for_field: 쓸 만한 가운데가 수집 시야를 채우는 데 필요한 갈바노 광학 전각 (표시용).
    galvo_limit_full_deg / galvo_over_limit / galvo_warning: 그 각이 갈바노 사양(빔 지름·V/° 설정)으로
    쓸 수 있는 광학 전각(대칭) 안인지. 사양을 모르면 None."""
    sc = profile.scan
    b = binning if binning is not None else (sc.reference_binning or profile.detector.binning_options[0])
    m = expander if expander is not None else profile.illumination.expander_magnifications[0]
    base = exposure_s if exposure_s is not None else sc.exposure_s
    mode = exposure_mode if exposure_mode is not None else sc.exposure_mode
    step = step_um if step_um is not None else sc.step_um
    ref = reference_signal(profile, catalog, m, use_illumination)
    rows = []
    for ids in combos:
        cr, ir = _combo(profile, catalog, ids, m, use_illumination)
        length, limiter = effective_line_length(cr, ir)
        ratio = pixel_signal(cr, b, ir) / ref if ref is not None else None
        exp = base
        if mode == "same_snr" and base is not None and ratio is not None:
            exp = base / ratio
        r = compute_scan_time(list(area_mm), length, step if step is not None else cr.pixel_on_sample_um[b],
                              exp, profile.detector.min_exposure_s, profile.detector.readout_s,
                              sc.line_overhead_s)
        galvo_deg = required_galvo_scan(ir)["optical_full_deg"] if ir is not None else None
        chk = check_galvo_angle(ir, galvo_deg) if ir is not None else None
        rows.append({"lenses": list(ids), "field_mm": cr.field_mm,
                     "illum_usable_mm": ir.usable_length_mm if ir is not None else None,
                     "line_length_mm": length, "line_limiter": limiter,
                     "galvo_deg_for_field": galvo_deg,
                     "galvo_limit_full_deg": chk["limit_full_deg"] if chk is not None else None,
                     "galvo_over_limit": chk["over_limit"] if chk is not None else None,
                     "galvo_warning": chk["warning"] if chk is not None else None,
                     "binning": b, "step_um": r.step_um,
                     "n_strips": r.n_strips, "frames_per_strip": r.frames_per_strip,
                     "n_frames": r.n_frames, "exposure_mode": mode, "signal_vs_ref": ratio,
                     "exposure_s": r.exposure_s, "exposure_clamped": r.exposure_clamped,
                     "frame_time_s": r.frame_time_s, "total_time_s": r.total_time_s})
    return rows
