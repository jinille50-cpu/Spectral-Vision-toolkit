"""조합 탐색: 재고 수집 렌즈 4장(순서 포함) × 익스팬더 배율을 전부 계산해 조건으로 거르고 순위를 매긴다.

순서:
  1) 나열   : 재고 렌즈로 만들 수 있는 순서 있는 4장 조합 전부 (같은 렌즈는 재고 수량까지만)
  2) 가지치기: 4f 간격에서는 배율·총 길이·시료 픽셀·센서 시야가 초점거리만으로 정해지므로
               numpy 배열로 한꺼번에 계산해 조건에 안 맞는 조합을 먼저 버린다 (전체 계산 전)
                 배율 M = f2·f4 / (f1·f3),  총 길이 = 2·(f1+f2+f3+f4)
                 시료 픽셀 = 픽셀·binning / M,  시야 ≤ 센서 / M (렌즈 지름이 더 줄일 수 있음 → 위쪽 한계)
  3) 전체 계산: 남은 조합만 수집 → (익스팬더마다) 조명 → 측정 시간
  4) 조건 필터: 계산된 값으로 다시 거름
  5) 순위   : 항목별 점수(가장 좋은 조합 = 1) × 가중치의 평균

항목별 점수 (조건을 통과한 조합끼리 비교):
  신호(signal)       = 픽셀 신호 / 최대          (픽셀 신호 = 상대 신호 × binning, 측정 시간과 같은 정의)
  시야(field)        = 수집 시야 / 최대
  해상도(resolution) = 최소 시료 픽셀 / 시료 픽셀
  균일도(uniformity) = 균일도 / 최대             (균일도 = 시야 끝 조명 세기/가운데 × 시야 끝 비네팅)
  측정 시간(time)    = 최소 시간 / 시간
수차는 계산하지 않는다. 렌즈를 쓰는 F수(초점거리 / 축상 빔 지름)가 작으면 "수차 주의"만 표시.
"""
from __future__ import annotations

import numpy as np

from .collection import compute_collection
from .illumination import compute_illumination
from .scan_time import compute_scan_time, effective_line_length, pixel_signal, reference_signal

METRICS = ("signal", "field", "resolution", "uniformity", "time")
# 항목 → (표 열 이름, 큰 값이 좋은지)
_METRIC_KEY = {"signal": ("signal", True), "field": ("field_mm", True),
               "resolution": ("pixel_um", False), "uniformity": ("uniformity", True),
               "time": ("total_time_s", False)}
ABERRATION_F_NUMBER = 2.0   # 이보다 작은 F수로 쓰는 렌즈가 있으면 "수차 주의" (판단 기준값, 함수 인자로 바꿀 수 있음)
_PRO_LEVEL = 0.95           # 항목 점수가 이 이상이면 장점
_CON_LEVEL = 0.7            # 항목 점수가 이 미만이면 단점
_BEST_LEVEL = 0.9995        # 이 이상이면 "가장 좋음"으로 적음 (표시에서 100%로 반올림되는 값)


# ---------- 1) 나열 ----------
def enumerate_sequences(catalog, n_lenses: int = 4, use_quantity: bool = True) -> np.ndarray:
    """재고로 만들 수 있는 순서 있는 조합 전부. 반환: (조합 수, n_lenses) 정수 배열 (재고 목록의 index).
    use_quantity=True면 같은 렌즈를 재고 수량(quantity)까지만 쓴다. 수량이 null인 렌즈는 제한 없음."""
    lenses = list(catalog.lenses.values())
    n = len(lenses)
    if n == 0:
        return np.empty((0, n_lenses), dtype=int)
    # np.indices: 모든 자리의 index 격자 (MATLAB ndgrid와 같음) → (조합 수, n_lenses)로 펼침
    idx = np.indices((n,) * n_lenses).reshape(n_lenses, -1).T
    if use_quantity:
        qty = np.array([n_lenses if l.quantity is None else l.quantity for l in lenses])
        # 각 자리의 렌즈가 그 조합 안에서 몇 번 쓰였는지
        used = (idx[:, :, None] == idx[:, None, :]).sum(axis=2)
        idx = idx[(used <= qty[idx]).all(axis=1)]
    return idx


# ---------- 2) 가지치기 ----------
def _in_range(values, rng):
    ok = np.ones(np.shape(values), dtype=bool)
    if rng.get("min") is not None:
        ok &= values >= rng["min"] * (1 - 1e-12)
    if rng.get("max") is not None:
        ok &= values <= rng["max"] * (1 + 1e-12)
    return ok


def quick_values(f_seq, spec, det, binning: int) -> dict:
    """4f 간격일 때 초점거리만으로 정해지는 값 (배열 계산). f_seq: (조합 수, 4) 초점거리.
    field_upper_mm은 시야의 위쪽 한계(센서, 슬릿 높이)이고 렌즈 지름 제한은 전체 계산에서 반영된다."""
    f = np.asarray(f_seq, dtype=float)
    # 4f 릴레이 배율: 짝수 번째 초점거리의 곱 / 홀수 번째 초점거리의 곱
    mag = np.prod(f[:, 1::2], axis=1) / np.prod(f[:, 0::2], axis=1)
    m_total = mag * spec.magnification
    upper = det.sensor_spatial_mm / m_total
    if spec.slit_height_mm:
        upper = np.minimum(upper, spec.slit_height_mm / mag)
    return {"magnification": mag, "total_length_mm": 2 * f.sum(axis=1),
            "pixel_um": det.pixel_um * binning / m_total, "field_upper_mm": upper}


def prefilter(f_seq, spec, det, binning: int, constraints: dict) -> np.ndarray:
    """전체 계산 전에 버릴 수 있는 조합을 거른다. 반환: 남길 조합의 bool 배열."""
    q = quick_values(f_seq, spec, det, binning)
    ok = np.ones(len(q["magnification"]), dtype=bool)
    for key in ("magnification", "total_length_mm", "pixel_um"):
        if key in constraints:
            ok &= _in_range(q[key], constraints[key])
    fmin = constraints.get("field_mm", {}).get("min")
    if fmin is not None:      # 위쪽 한계가 이미 모자라면 전체 계산을 해도 통과 못 함
        ok &= q["field_upper_mm"] >= fmin * (1 - 1e-12)
    return ok


# ---------- 3) 전체 계산 ----------
def min_working_f_number(collection_result, lenses) -> float:
    """렌즈들을 쓰는 F수 중 가장 작은 값 = min(초점거리 / 그 렌즈에서 축상 빔 지름).
    4f 간격의 축상 빔 반지름: L1·L2에서 NA·f1, L3·L4에서 NA·f1·f3/f2 (평행광 구간이 같은 지름)."""
    f = [l.f_mm for l in lenses]
    na = collection_result.na
    out = []
    radius = na * f[0]
    for i in range(0, len(f), 2):          # 렌즈를 두 장씩(4f 한 쌍) 묶어서
        pair = f[i:i + 2]
        out += [fi / (2 * radius) for fi in pair]
        if i + 2 < len(f) and len(pair) == 2:
            radius *= f[i + 2] / f[i + 1]  # 다음 쌍의 평행광 반지름
    return min(out)


def evaluate_combo(profile, catalog, ids, expanders, binning: int, area_mm, ref_signals: dict,
                   aberration_f_number: float = ABERRATION_F_NUMBER) -> list:
    """렌즈 id 4개(시료 쪽부터, 4f 간격) 하나를 익스팬더 배율마다 계산. 반환: 배율마다 dict 한 줄.
    ref_signals: {배율: 기준 조건의 픽셀 신호} (같은 신호 대 잡음비 모드용, 없으면 None)"""
    sc, det = profile.scan, profile.detector
    lenses = [catalog.get(i) for i in ids]
    cr = compute_collection(lenses, profile.spectrometer, det, profile.filters,
                            profile.laser.wavelength_nm)
    f_min = min_working_f_number(cr, lenses)
    rows = []
    for m in expanders:
        # 시료부 렌즈 = 수집 L1 (조명·측정 시간 계산과 같은 정의)
        ir = compute_illumination(profile.laser, profile.illumination, lenses[0].f_mm, cr.gaps_mm[0],
                                  cr.field_mm, cr.slit_width_on_sample_um, cr.pixel_on_sample_um,
                                  profile.sample.max_intensity_w_cm2, m)
        length, limiter = effective_line_length(cr, ir)
        sig = pixel_signal(cr, binning, ir)
        ref = ref_signals.get(m)
        ratio = sig / ref if ref is not None else None
        exp = sc.exposure_s
        if sc.exposure_mode == "same_snr" and exp is not None and ratio is not None:
            exp = exp / ratio
        px = cr.pixel_on_sample_um[binning]
        st = compute_scan_time(list(area_mm), length, sc.step_um if sc.step_um is not None else px,
                               exp, det.min_exposure_s, det.readout_s, sc.line_overhead_s)
        rows.append({
            "lenses": list(ids), "focal_lengths": list(cr.focal_lengths), "expander": m,
            "magnification": cr.magnification, "total_length_mm": cr.total_length_mm,
            "field_mm": cr.field_mm, "field_limiter": cr.field_limiter,
            "binning": binning, "pixel_um": px, "na": cr.na, "stop_name": cr.stop_name,
            "f_match": cr.f_match, "min_f_number": f_min,
            "aberration_warning": f_min < aberration_f_number,
            "signal": sig, "signal_vs_ref": ratio,
            "uniformity": ir.edge_to_center * cr.vignetting_edge,
            "illum_edge_to_center": ir.edge_to_center, "vignetting_edge": cr.vignetting_edge,
            "illum_usable_mm": ir.usable_length_mm, "line_length_mm": length, "line_limiter": limiter,
            "line_width_um": ir.line_width_um, "peak_w_cm2": ir.peak_w_cm2,
            "exposure_s": st.exposure_s, "n_strips": st.n_strips, "n_frames": st.n_frames,
            "total_time_s": st.total_time_s,
        })
    return rows


# ---------- 4) 조건 필터 ----------
def passes(row: dict, constraints: dict) -> bool:
    """조건 {열 이름: {"min": 값, "max": 값}}을 모두 만족하는지. 값이 None인 열은 조건을 만족 못 한 것으로 본다."""
    for key, rng in constraints.items():
        if key not in row:
            raise ValueError(f"조합 탐색: 모르는 조건 항목 {key!r}")
        v = row[key]
        if v is None or not bool(_in_range(v, rng)):
            return False
    return True


# ---------- 5) 순위 ----------
def score_rows(rows: list, weights: dict | None = None) -> list:
    """항목별 점수(가장 좋은 조합 = 1)와 가중 평균 점수를 각 줄에 넣고 점수 큰 순으로 정렬해 돌려준다.
    weights: {항목: 가중치} (METRICS 중에서, 안 준 항목은 0). None이면 모두 1."""
    if weights is None:
        weights = {k: 1.0 for k in METRICS}
    for k, w in weights.items():
        if k not in METRICS:
            raise ValueError(f"조합 탐색: 모르는 가중치 항목 {k!r} (가능: {', '.join(METRICS)})")
        if not w >= 0:
            raise ValueError(f"조합 탐색: 가중치 {k}는 0 이상이어야 합니다 (현재 {w!r})")
    w_sum = sum(weights.values())
    if rows and not w_sum > 0:
        raise ValueError("조합 탐색: 가중치가 모두 0입니다")
    for name in METRICS:
        key, higher = _METRIC_KEY[name]
        vals = [r[key] for r in rows if r[key] is not None]
        best = (max(vals) if higher else min(vals)) if vals else None
        for r in rows:
            v = r[key]
            if v is None or best is None:
                s = 0.0                      # 계산 못 한 항목은 0점
            elif higher:
                s = v / best if best > 0 else 0.0
            else:
                s = best / v if v > 0 else 0.0
            r.setdefault("scores", {})[name] = s   # setdefault: 없으면 빈 dict를 만들어 넣고 돌려줌
    for r in rows:
        r["score"] = sum(weights.get(k, 0.0) * r["scores"][k] for k in METRICS) / w_sum
    # 점수 큰 순, 같으면 총 길이 짧은 순 (sorted는 순서가 같은 줄의 원래 순서를 유지)
    return sorted(rows, key=lambda r: (-r["score"], r["total_length_mm"]))


def _metric_text(name: str, r: dict) -> str:
    """항목 이름 + 계산값 (숫자는 계산 결과 그대로, 표시 자릿수만 정함)"""
    if name == "signal":
        if r["signal_vs_ref"] is not None:
            return f"신호(기준 대비 {r['signal_vs_ref']:.2f})"
        return f"신호(상대값 {r['signal']:.3g})"
    if name == "field":
        return f"시야({r['field_mm']:.2f} mm)"
    if name == "resolution":
        return f"해상도(시료 픽셀 {r['pixel_um']:.1f} µm)"
    if name == "uniformity":
        return f"균일도(시야 끝/가운데 {r['uniformity']:.2g})"
    t = r["total_time_s"]
    return f"측정 시간({t / 3600:.2f} h)" if t is not None else "측정 시간(계산 불가)"


def pros_cons(r: dict) -> str:
    """장단점 한 줄 (규칙 기반). 항목 점수 ≥ 0.95 → 장점, < 0.7 → 단점. 점수는 통과한 조합 중 최고 대비 비율."""
    sc = r["scores"]
    pros = [k for k in METRICS if sc[k] >= _PRO_LEVEL]
    cons = [k for k in METRICS if sc[k] < _CON_LEVEL]
    if not pros:                              # 뚜렷한 장점이 없으면 가장 나은 항목 하나 (단점에 든 항목은 빼고)
        best = max(METRICS, key=lambda k: sc[k])
        pros = [best] if best not in cons else []
    parts = []
    for k in pros:
        tag = "가장 좋음" if sc[k] >= _BEST_LEVEL else f"최고의 {sc[k] * 100:.0f}%"
        parts.append(f"{_metric_text(k, r)} {tag}")
    text = "장점: " + (", ".join(parts) if parts else "뚜렷한 것 없음")
    if cons:
        text += " / 단점: " + ", ".join(f"{_metric_text(k, r)} 최고의 {sc[k] * 100:.0f}%" for k in cons)
    else:
        text += " / 단점: 뚜렷한 것 없음"
    if r["aberration_warning"]:
        text += f" / 수차 주의(F/{r['min_f_number']:.2f})"
    return text


# ---------- 전체 ----------
class SearchCancelled(Exception):
    """진행 알림 함수(progress)가 False를 돌려줘 탐색을 중간에 그만둠"""


def search_combinations(profile, catalog, constraints: dict | None = None, weights: dict | None = None,
                        top_n: int = 5, expanders=None, binning: int | None = None, area_mm=None,
                        use_quantity: bool = True, aberration_f_number: float = ABERRATION_F_NUMBER,
                        max_evaluate: int | None = None, progress=None) -> dict:
    """조합 탐색 전체. 수집 렌즈 4장(4f 간격) × 익스팬더 배율.
    constraints: {열 이름: {"min": 값, "max": 값}} 예) {"field_mm": {"min": 9}, "pixel_um": {"max": 50},
                 "total_length_mm": {"max": 600}}. 열 이름은 결과 줄(dict)의 숫자 열 아무거나.
    weights    : {"signal", "field", "resolution", "uniformity", "time"} 가중치. None이면 모두 1.
    안 준 값은 프로필에서: 익스팬더 = 프로필의 배율 전부, binning = scan.reference_binning, 면적 = sample.area_mm.
    갈바노는 프로필 값(galvo_scan_deg, null이면 정지) 그대로 쓴다.
    max_evaluate: 전체 계산할 조합 수의 상한 (None = 전부). 넘으면 앞에서부터 그만큼만 계산하고 counts에 표시.
    progress   : 조합 하나를 계산할 때마다 부르는 함수 progress(끝난 수, 전체 수). False를 돌려주면 그만두고
                 SearchCancelled 오류를 낸다 (화면의 진행 표시·취소용).
    반환 dict: top(상위 top_n줄, summary 포함), ranked(통과한 전부, 점수 순), counts(단계별 조합 수),
               failed([(렌즈 id, 이유)]: 상이 안 생기는 등 계산 못 한 조합)."""
    constraints = constraints or {}
    sc = profile.scan
    b = binning if binning is not None else (sc.reference_binning or profile.detector.binning_options[0])
    ms = list(expanders) if expanders is not None else list(profile.illumination.expander_magnifications)
    area = area_mm if area_mm is not None else profile.sample.area_mm

    ids_all = list(catalog.lenses)
    idx = enumerate_sequences(catalog, 4, use_quantity)
    f_all = np.array([l.f_mm for l in catalog.lenses.values()])
    keep = prefilter(f_all[idx], profile.spectrometer, profile.detector, b, constraints) if len(idx) else []
    idx_keep = idx[keep] if len(idx) else idx
    n_pre = len(idx_keep)
    if max_evaluate is not None:
        idx_keep = idx_keep[:max_evaluate]

    ref_signals = {m: reference_signal(profile, catalog, m) for m in ms}
    rows, failed = [], []
    for n, seq in enumerate(idx_keep, start=1):      # enumerate(…, start=1): 1부터 번호를 같이 센다
        ids = [ids_all[i] for i in seq]
        try:
            rows += evaluate_combo(profile, catalog, ids, ms, b, area, ref_signals, aberration_f_number)
        except ValueError as e:       # 상이 안 생기는 조합 등은 건너뛰고 이유만 남김
            failed.append((ids, str(e)))
        if progress is not None and progress(n, len(idx_keep)) is False:
            raise SearchCancelled("조합 탐색을 취소했습니다")
    passed = [r for r in rows if passes(r, constraints)]
    ranked = score_rows(passed, weights)
    for r in ranked:
        r["summary"] = pros_cons(r)
    return {"top": ranked[:top_n], "ranked": ranked, "failed": failed,
            "counts": {"sequences": len(idx), "after_prefilter": n_pre, "evaluated": len(idx_keep),
                       "rows": len(rows), "passed": len(passed)}}
