"""조합 하나(수집 렌즈 + 익스팬더 배율 + binning)의 계산을 한 번에 묶는다 (화면·그림이 쓰는 값 묶음).

새 계산식은 없다. collection / illumination / spectral / scan_time / search 의 함수를 순서대로 부를 뿐이다.
"""
from __future__ import annotations

from dataclasses import dataclass

from .collection import compute_collection, default_gaps, trace_layout
from .illumination import (beam_envelope, check_galvo_angle, compute_illumination, required_galvo_scan)
from .scan_time import (compute_scan_time_from_profile, effective_line_length, pixel_signal,
                        reference_signal)
from .search import ABERRATION_F_NUMBER, min_working_f_number
from .spectral import compute_spectral


@dataclass
class Design:
    lens_ids: list
    lenses: list
    expander: float
    binning: int
    collection: object            # CollectionResult
    layout: object                # Layout (광선 경로 그림용 개구 목록)
    illumination: object          # IlluminationResult (프로필의 갈바노 각, null이면 정지)
    illumination_fill: object     # 갈바노로 쓸 만한 가운데가 시야를 채우도록 훑을 때 (필요 없거나 못 구하면 None)
    galvo_fill: dict              # required_galvo_scan 결과 (시야를 채우는 훑기 폭, 광학 전각)
    galvo_check: dict             # check_galvo_angle 결과 (그 각이 갈바노 사양 안인지)
    envelope: dict                # beam_envelope 결과 (갈바노 → 시료 빔 반지름)
    spectral: object              # SpectralResult
    scan_times: dict              # binning → ScanTimeResult
    line_length_mm: float         # 한 번에 찍는 라인 길이 = min(수집 시야, 조명 쓸 만한 가운데)
    line_limiter: str
    signal: float                 # 픽셀 신호 (상대 신호 × binning, 조명 효율 반영)
    signal_vs_ref: float | None   # 기준 조건 대비 (기준이 없으면 None)
    min_f_number: float | None    # 렌즈를 쓰는 F수 최솟값 (4f 간격일 때만, 아니면 None)
    aberration_warning: bool | None


def compute_design(profile, catalog, lens_ids=None, expander: float | None = None,
                   binning: int | None = None, gaps_mm: list | None = None,
                   galvo_fill: bool = True) -> Design:
    """안 준 값은 프로필에서: 렌즈 = collection.lenses, 익스팬더 = 목록 첫 배율, binning = scan.reference_binning.
    간격: gaps_mm을 주면 그 값(직접 편집한 간격). 안 주면 렌즈가 프로필의 조합과 같을 때 프로필 gaps_mm(null이면 4f),
    다른 조합이면 4f.
    galvo_fill=False: 시야를 채우는 갈바노 각(느린 계산)을 건너뛴다 → galvo_fill의 값과 illumination_fill이 None.
    렌즈를 끄는 동안 빨리 다시 계산할 때만 쓴다. 다른 값은 똑같이 계산된다."""
    ids = list(lens_ids) if lens_ids is not None else list(profile.collection.lenses)
    m = expander if expander is not None else profile.illumination.expander_magnifications[0]
    sc, det = profile.scan, profile.detector
    b = binning if binning is not None else (sc.reference_binning or det.binning_options[0])
    lenses = [catalog.get(i) for i in ids]
    if gaps_mm is not None:
        gaps = list(gaps_mm)
    else:
        gaps = profile.collection.gaps_mm if ids == list(profile.collection.lenses) else None
    cr = compute_collection(lenses, profile.spectrometer, det, profile.filters,
                            profile.laser.wavelength_nm, gaps)
    lay = trace_layout(lenses, cr.gaps_mm, profile.spectrometer)

    def _illum(sweep_mm=None):
        # 시료부 렌즈 = 수집 L1 (조명·측정 시간 계산과 같은 정의)
        return compute_illumination(profile.laser, profile.illumination, lenses[0].f_mm, cr.gaps_mm[0],
                                    cr.field_mm, cr.slit_width_on_sample_um, cr.pixel_on_sample_um,
                                    profile.sample.max_intensity_w_cm2, m, sweep_mm)
    ir = _illum()
    if galvo_fill:
        fill = required_galvo_scan(ir)
    else:
        fill = {"target_mm": cr.field_mm, "sweep_mm": None, "optical_full_deg": None}
    chk = check_galvo_angle(ir, fill["optical_full_deg"])
    ir_fill = None
    if fill["sweep_mm"] is not None and fill["sweep_mm"] > 0 and fill["optical_full_deg"] is not None:
        ir_fill = _illum(fill["sweep_mm"])
    env = beam_envelope(profile.laser, profile.illumination, lenses[0].f_mm, cr.gaps_mm[0], m)

    ref = reference_signal(profile, catalog, m)
    sig = pixel_signal(cr, b, ir)
    times = compute_scan_time_from_profile(profile, cr, ir,
                                           ref_signal=ref if sc.exposure_mode == "same_snr" else None)
    length, limiter = effective_line_length(cr, ir)
    is_4f = cr.gaps_mm == default_gaps(cr.focal_lengths)
    f_min = min_working_f_number(cr, lenses) if is_4f and len(lenses) % 2 == 0 else None
    return Design(
        lens_ids=ids, lenses=lenses, expander=m, binning=b, collection=cr, layout=lay,
        illumination=ir, illumination_fill=ir_fill, galvo_fill=fill, galvo_check=chk, envelope=env,
        spectral=compute_spectral(profile.laser.wavelength_nm, profile.spectrometer, det),
        scan_times=times, line_length_mm=length, line_limiter=limiter, signal=sig,
        signal_vs_ref=sig / ref if ref is not None else None, min_f_number=f_min,
        aberration_warning=f_min < ABERRATION_F_NUMBER if f_min is not None else None,
    )
