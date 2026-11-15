"""표 내용 만들기와 CSV 저장 (화면 코드와 분리, Qt 없음).

숫자는 optics 계산 결과를 자릿수만 정해 글자로 바꾼다. 여기서 새로 계산하지 않는다.
"""
from __future__ import annotations

import csv
from pathlib import Path


def _g(v, digits=4):
    """숫자 → 글자 (None은 '모름')"""
    return "모름" if v is None else f"{v:.{digits}g}"


def _f(focal_lengths):
    return "-".join(f"{f:g}" for f in focal_lengths)


def _yes(v, yes="예", no="아니오"):
    return "모름" if v is None else (yes if v else no)


def _hours(t):
    return "계산 불가" if t is None else f"{t / 3600:.2f}"


DESIGN_HEADERS = ["구분", "항목", "값", "단위·비고"]


def design_rows(d, profile) -> list:
    """현재 조합 요약 표. 줄마다 [구분, 항목, 값, 단위·비고]"""
    cr, ir, sp, b = d.collection, d.illumination, d.spectral, d.binning
    st = d.scan_times[b]
    gap = ir.scan_gap[b]
    lim = ir.galvo_limits
    if lim is None or lim["symmetric_full_deg"] is None:
        galvo_note = "°, 사용 가능한 각 모름"
    else:
        galvo_note = (f"°, 사용 가능 {lim['symmetric_full_deg']:g}° → "
                      + _yes(d.galvo_check["over_limit"], "초과", "이내"))
    if ir.max_w_cm2 is None:
        limit_note = "W/cm², 허용값 모름"
    else:
        limit_note = f"W/cm², 허용값 {ir.max_w_cm2:g} → " + ("초과" if ir.over_limit else "이내")
    if d.min_f_number is None:
        f_text, f_note = "모름", "4f 간격이 아니라 계산 안 함"
    else:
        f_text, f_note = f"{d.min_f_number:.2f}", "수차 주의" if d.aberration_warning else ""
    rows = [
        ["수집", "조합 (초점거리)", _f(cr.focal_lengths), "mm, 시료 쪽부터"],
        ["수집", "렌즈", ", ".join(d.lens_ids), ""],
        ["수집", "간격", ", ".join(f"{g:g}" for g in cr.gaps_mm), "mm (시료→L1, L1→L2 …)"],
        ["수집", "배율", f"{cr.magnification:.3f}", "시료 → 슬릿"],
        ["수집", "총 길이", f"{cr.total_length_mm:.1f}", "mm (시료 → 슬릿)"],
        ["수집", "시야", f"{cr.field_mm:.2f}", f"mm, 제한: {cr.field_limiter}"],
        ["수집", f"시료 픽셀 (binning {b})", f"{cr.pixel_on_sample_um[b]:.2f}", "µm"],
        ["수집", "유효 NA", f"{cr.na:.4f}", f"조리개: {cr.stop_name}"],
        ["수집", "슬릿 쪽 F수 (렌즈만)", f"{cr.image_f_number_lens:.2f}",
         f"분광기 F수 매칭: {cr.f_match} (격자 채움 {cr.grating_fill:.2f})"],
        ["수집", "슬릿 투영 폭", f"{cr.slit_width_on_sample_um:.1f}", "µm (시료에서)"],
        ["수집", "초점 깊이", f"{cr.depth_of_focus_um:.1f}", "µm"],
        ["수집", "투과 효율", f"{cr.transmission:.3f}", "렌즈 면 + 필터"],
        ["수집", "비네팅 (시야 평균 / 시야 끝)", f"{cr.vignetting_mean:.3f} / {cr.vignetting_edge:.3f}",
         "통과 비율"],
        ["수집", "픽셀 신호 (기준 대비)", _g(d.signal_vs_ref, 3), "NA²×시야 안 빛 비율×비네팅×투과×binning"],
        ["수집", "렌즈를 쓰는 최소 F수", f_text, f_note],
        ["조명", "익스팬더 배율", f"{d.expander:g}", f"갈바노에서 빔 지름 {ir.galvo_beam_mm:.2f} mm (1/e²)"],
        ["조명", "라인 길이 (1/e² 전폭)", f"{ir.line_length_mm:.2f}", "mm"],
        ["조명", "쓸 만한 가운데", f"{ir.usable_length_mm:.2f}", f"mm (세기 ≥ 가운데의 {ir.usable_level:.3g})"],
        ["조명", "라인 폭 (1/e² 전폭)", f"{ir.line_width_um:.2f}",
         f"µm, 반치폭 {ir.line_width_fwhm_um:.2f}, 근사식 2λf/πw = {ir.line_width_approx_um:.2f}"],
        ["조명", "갈바노 훑기", f"{ir.sweep_mm:.2f}", f"mm (광학 전각 {ir.galvo_optical_full_deg:.2f}°)"],
        ["조명", "시야 끝 / 가운데 세기", f"{ir.edge_to_center:.3g}", ""],
        ["조명", "시야 안 빛 비율", f"{ir.fraction_in_field:.3f}", "라인 방향"],
        ["조명", "통과 비율 (갈바노 / 원통형 렌즈)", f"{ir.clip_galvo:.4f} / {ir.clip_cyl:.4f}",
         "빔이 잘리지 않는 비율"],
        ["조명", "시료 파워", f"{ir.power_on_sample_w:.3f}", f"W (갈바노 반사율 {ir.galvo_reflectance:g} 반영)"],
        ["조명", "면적당 세기 (최대 / 평균)", f"{ir.peak_w_cm2:.4g} / {ir.mean_w_cm2:.4g}", limit_note],
        ["조명", "라인 폭 < 슬릿 투영 폭", _yes(ir.narrower_than_slit), ""],
        ["조명", f"스캔 빈틈 (binning {b})", _yes(gap["gap"], "있음", "없음"),
         f"스텝 {gap['step_um']:.1f} µm, 세기 합 최소/최대 {gap['min_over_max']:.3g}"],
        ["조명", "4f(텔레센트릭) 조건", _yes(ir.telecentric_ok, "만족", "불만족"),
         f"갈바노–시료부 렌즈 {ir.galvo_to_sample_lens_mm:g} mm, f = {ir.sample_lens_f_mm:g} mm"],
        ["조명", "시야를 채우는 갈바노 광학 전각", _g(d.galvo_fill["optical_full_deg"], 3), galvo_note],
        ["분광", "가운데 파장", f"{sp.center_nm:.2f}", "nm"],
        ["분광", "파장 범위", f"{sp.range_nm[0]:.1f} ~ {sp.range_nm[1]:.1f}", "nm"],
        ["분광", "라만 이동 범위", f"{sp.range_shift_cm[0]:.0f} ~ {sp.range_shift_cm[1]:.0f}", "cm⁻¹"],
        ["분광", "픽셀당 파수 간격", f"{sp.cm_per_pixel_center:.3f}", "cm⁻¹/픽셀 (가운데)"],
        ["분광", "분해능", f"{sp.resolution_cm:.2f}", f"cm⁻¹, 제한: {sp.resolution_limit}"],
        ["측정 시간", "면적", f"{st.area_mm[0]:g} × {st.area_mm[1]:g}", "mm"],
        ["측정 시간", "한 번에 찍는 라인 길이", f"{d.line_length_mm:.2f}", f"mm, 제한: {d.line_limiter}"],
        ["측정 시간", f"줄 수 × 장 수 (binning {b})", f"{st.n_strips} × {st.frames_per_strip}",
         f"전체 {st.n_frames}장, 스텝 {st.step_um:.1f} µm"],
        ["측정 시간", f"노출 (binning {b})", _g(st.exposure_s, 3),
         f"s, 모드 {profile.scan.exposure_mode}" + (" (최소 노출로 올림)" if st.exposure_clamped else "")],
    ]
    for bb, t in d.scan_times.items():
        rows.append(["측정 시간", f"전체 시간 (binning {bb})", _hours(t.total_time_s),
                     f"h, {t.n_strips}줄 × {t.frames_per_strip}장"])
    for note in cr.notes + ir.notes:
        rows.append(["메모", "", note, ""])
    return rows


SEARCH_HEADERS = ["순위", "조합", "익스팬더", "배율", "총 길이 (mm)", "시야 (mm)", "시야 제한", "시료 픽셀 (µm)",
                  "최소 F수", "신호 (기준 대비)", "균일도", "라인 길이 (mm)", "라인 제한", "측정 시간 (h)",
                  "점수", "수차", "장단점"]


def search_rows(ranked: list) -> list:
    """조합 탐색 결과 줄(dict) 목록 → 표 줄. 순위는 목록 순서."""
    out = []
    for i, r in enumerate(ranked, start=1):   # enumerate(…, start=1): 1부터 번호를 붙여 돈다
        if r["signal_vs_ref"] is not None:
            sig = f"{r['signal_vs_ref']:.3g}"
        else:
            sig = f"{r['signal']:.3g} (상대값)"
        out.append([
            str(i), _f(r["focal_lengths"]), f"{r['expander']:g}×", f"{r['magnification']:.2f}",
            f"{r['total_length_mm']:.0f}", f"{r['field_mm']:.2f}", r["field_limiter"], f"{r['pixel_um']:.1f}",
            f"{r['min_f_number']:.2f}", sig, f"{r['uniformity']:.2g}", f"{r['line_length_mm']:.2f}",
            r["line_limiter"], _hours(r["total_time_s"]), f"{r['score']:.3f}",
            "주의" if r["aberration_warning"] else "", r.get("summary", ""),
        ])
    return out


def write_csv(path, headers: list, rows: list):
    """utf-8-sig: 엑셀에서 한글이 깨지지 않게 파일 앞에 표시(BOM)를 붙이는 인코딩"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:   # with: 끝나면 파일을 자동으로 닫음
        w = csv.writer(fh)
        w.writerow(headers)
        w.writerows(rows)
