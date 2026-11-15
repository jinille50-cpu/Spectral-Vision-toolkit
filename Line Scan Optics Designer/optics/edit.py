"""대화형 편집 계산 (GUI 의존 없음): 수집 렌즈의 위치·간격 바꾸기, 삽입, 삭제와 수정안 만들기.

간격 목록은 collection과 같은 정의: [시료→L1, L1→L2, …] (mm). 슬릿은 항상 계산된 상 위치에 둔다.
여기 함수는 받은 목록을 바꾸지 않고 새 목록을 돌려준다.
수정안(propose_changes)은 후보를 하나씩 compute_design으로 계산해 고른다. 숫자는 전부 그 계산값이다.
"""
from __future__ import annotations

from .design import compute_design

MIN_GAP_MM = 1.0      # 요소끼리 겹치지 않게 두는 최소 간격

# 수정 요청에 쓸 수 있는 항목: 이름 → (화면 이름, 단위)
METRICS = {
    "field_mm": ("시야", "mm"), "pixel_um": ("시료 픽셀", "µm"), "magnification": ("배율", ""),
    "total_length_mm": ("총 길이", "mm"), "line_width_um": ("라인 폭", "µm"),
    "line_length_mm": ("라인 길이", "mm"), "signal": ("픽셀 신호", ""),
}
MODES = ("target", "increase", "decrease")
GAP_FACTORS = (0.8, 0.9, 1.1, 1.2)     # 수정안에서 간격 하나를 바꿔 보는 배수
_CALC_ERRORS = (ValueError, KeyError, ZeroDivisionError)


# ---------- 위치·간격·삽입·삭제 ----------
def positions(gaps_mm) -> list:
    """간격 목록 → 시료에서 각 렌즈까지 거리 (누적 합, MATLAB cumsum)"""
    out, z = [], 0.0
    for g in gaps_mm:
        z += g
        out.append(z)
    return out


def move_lens(gaps_mm, index: int, z_mm: float) -> list:
    """index번 렌즈를 시료에서 z_mm 위치로 옮긴다. 다른 렌즈는 제자리(앞뒤 간격 두 개가 바뀜).
    앞뒤 요소를 넘어가지 않게 MIN_GAP_MM 안쪽으로 막는다."""
    gaps = list(gaps_mm)
    zs = positions(gaps)
    z_prev = zs[index - 1] if index > 0 else 0.0
    z = max(z_mm, z_prev + MIN_GAP_MM)
    if index + 1 < len(gaps):
        z = min(z, zs[index + 1] - MIN_GAP_MM)
        if z < z_prev + MIN_GAP_MM:
            raise ValueError("앞뒤 렌즈 사이가 너무 좁아 옮길 수 없습니다")
        gaps[index + 1] = zs[index + 1] - z
    gaps[index] = z - z_prev
    return gaps


def set_gap(gaps_mm, index: int, value_mm: float) -> list:
    """index번 간격(앞 요소 → index번 렌즈)을 바꾼다. 뒤쪽 렌즈는 간격을 지킨 채 같이 밀린다."""
    if value_mm < MIN_GAP_MM:
        raise ValueError(f"간격은 {MIN_GAP_MM:g} mm 이상이어야 합니다")
    gaps = list(gaps_mm)
    gaps[index] = float(value_mm)
    return gaps


def insert_lens(lens_ids, gaps_mm, lens_id: str, z_mm: float) -> tuple:
    """시료에서 z_mm 위치에 렌즈를 끼운다. 다른 렌즈는 제자리. 반환 (렌즈 id 목록, 간격 목록, 끼운 자리)"""
    ids, gaps = list(lens_ids), list(gaps_mm)
    zs = positions(gaps)
    k = sum(1 for z in zs if z < z_mm)          # 새 렌즈 앞에 있는 렌즈 수 = 끼울 자리
    z_prev = zs[k - 1] if k > 0 else 0.0
    if z_mm - z_prev < MIN_GAP_MM or (k < len(zs) and zs[k] - z_mm < MIN_GAP_MM):
        raise ValueError(f"위치 {z_mm:g} mm는 시료나 다른 렌즈와 겹칩니다 ({MIN_GAP_MM:g} mm 이상 띄우세요)")
    if k < len(zs):
        gaps[k] = zs[k] - z_mm
    gaps.insert(k, z_mm - z_prev)
    ids.insert(k, lens_id)
    return ids, gaps, k


def delete_lens(lens_ids, gaps_mm, index: int) -> tuple:
    """index번 렌즈를 뺀다. 다른 렌즈는 제자리(뒤 간격이 합쳐짐). 반환 (렌즈 id 목록, 간격 목록)"""
    ids, gaps = list(lens_ids), list(gaps_mm)
    if len(ids) <= 1:
        raise ValueError("렌즈가 하나뿐이라 지울 수 없습니다")
    if index + 1 < len(gaps):
        gaps[index + 1] += gaps[index]
    del gaps[index], ids[index]
    return ids, gaps


def over_quantity(lens_ids, catalog) -> list:
    """재고 수량보다 많이 쓴 렌즈: [(id, 쓴 수, 재고 수량)]. 수량이 null인 렌즈는 제한 없음"""
    out = []
    for lens_id in dict.fromkeys(lens_ids):     # dict.fromkeys: 순서를 지키며 중복 제거
        q = catalog.get(lens_id).quantity
        n = list(lens_ids).count(lens_id)
        if q is not None and n > q:
            out.append((lens_id, n, q))
    return out


# ---------- 수정안 ----------
def metric_values(d) -> dict:
    """Design에서 METRICS 항목의 값을 꺼낸다 (새 계산 없음)"""
    cr, ir = d.collection, d.illumination
    return {"field_mm": cr.field_mm, "pixel_um": cr.pixel_on_sample_um[d.binning],
            "magnification": cr.magnification, "total_length_mm": cr.total_length_mm,
            "line_width_um": ir.line_width_um, "line_length_mm": ir.line_length_mm, "signal": d.signal}


def _gap_name(index: int) -> str:
    return "시료→L1" if index == 0 else f"L{index}→L{index + 1}"


def _num(v, unit="") -> str:
    return f"{v:.4g}" + (f" {unit}" if unit else "")


def propose_changes(profile, catalog, lens_ids, gaps_mm, expander: float, binning: int, goal: dict,
                    top_n: int = 3) -> dict:
    """지금 상태에서 한 가지만 바꾼 후보(익스팬더 배율 / 렌즈 하나 교체 / 간격 하나)를 모두 계산해
    목표(goal)에 가까워지는 것을 고른다.
    goal: {"metric": METRICS의 이름, "mode": "target"/"increase"/"decrease", "value": 목표값(target일 때)}
    gaps_mm: None이면 자동 간격(프로필 간격 또는 4f) — 렌즈를 바꾸면 4f가 따라 바뀐다.
    반환 {"metric", "current": 지금 값들, "tried": 계산한 후보 수,
          "proposals": [{"text", "lens_ids", "gaps_mm", "expander", "values"}]} (좋은 순서, 바꾸는 곳마다 하나)"""
    metric, mode, target = goal["metric"], goal["mode"], goal.get("value")
    if metric not in METRICS or mode not in MODES:
        raise ValueError(f"모르는 수정 요청입니다 ({metric}, {mode})")
    if mode == "target" and target is None:
        raise ValueError("목표 값이 없습니다")
    ids = list(lens_ids)
    base = compute_design(profile, catalog, ids, expander, binning, gaps_mm)
    cur = metric_values(base)
    base_gaps = list(base.collection.gaps_mm)
    tried = 0

    def evaluate(new_ids, new_gaps, new_m):
        """후보 하나 계산. 계산이 안 되는 후보(상이 안 생김 등)는 None"""
        nonlocal tried                     # nonlocal: 바깥 함수의 변수를 여기서 바꾼다
        tried += 1
        try:
            return metric_values(compute_design(profile, catalog, new_ids, new_m, binning, new_gaps))
        except _CALC_ERRORS:
            return None

    cands = []     # (바꾸는 곳, 바꾼 내용 글, 렌즈, 간격, 배율, 값들)
    for m in profile.illumination.expander_magnifications:
        if abs(m - expander) > 1e-9:
            v = evaluate(ids, gaps_mm, m)
            if v is not None:
                cands.append((("expander",), f"익스팬더 {expander:g}× → {m:g}×", ids, gaps_mm, m, v))
    gap_note = "간격은 4f로 따라감" if gaps_mm is None else "간격 유지"
    for i, old in enumerate(ids):
        for new in catalog.lenses:
            new_ids = ids[:i] + [new] + ids[i + 1:]
            if new == old or over_quantity(new_ids, catalog):
                continue
            v = evaluate(new_ids, gaps_mm, expander)
            if v is not None:
                cands.append((("replace", i), f"L{i + 1} 교체 {old} → {new} ({gap_note})", new_ids, gaps_mm,
                              expander, v))
    for i, g in enumerate(base_gaps):
        def with_gap(value, i=i):          # i=i: 지금의 i 값을 함수 안에 붙잡아 둔다
            new_gaps = base_gaps[:i] + [round(value, 2)] + base_gaps[i + 1:]
            return new_gaps, evaluate(ids, new_gaps, expander)
        points = [(1.0, cur)]
        for f in GAP_FACTORS:
            if g * f < MIN_GAP_MM:
                continue
            new_gaps, v = with_gap(g * f)
            points.append((f, v))
            if v is not None:
                cands.append((("gap", i), f"간격 {_gap_name(i)} {g:.4g} → {new_gaps[i]:.4g} mm", ids, new_gaps,
                              expander, v))
        if mode != "target":
            continue
        points.sort(key=lambda p: p[0])
        # 목표값이 이웃한 두 점 사이에 있으면 그 사이를 이분법으로 좁혀 목표에 맞는 간격을 찾는다
        for (fa, va), (fb, vb) in zip(points, points[1:]):
            if va is None or vb is None or (va[metric] - target) * (vb[metric] - target) >= 0:
                continue
            for _ in range(10):
                fm = (fa + fb) / 2
                _, vm = with_gap(g * fm)
                if vm is None:
                    break
                if (va[metric] - target) * (vm[metric] - target) <= 0:
                    fb = fm
                else:
                    fa, va = fm, vm
            new_gaps, v = with_gap(g * (fa + fb) / 2)
            if v is not None:
                cands.append((("gap", i), f"간격 {_gap_name(i)} {g:.4g} → {new_gaps[i]:.4g} mm", ids, new_gaps,
                              expander, v))

    now = cur[metric]
    if mode == "target":
        good = [c for c in cands if abs(c[5][metric] - target) < abs(now - target) * (1 - 1e-9)]
        good.sort(key=lambda c: abs(c[5][metric] - target))
    elif mode == "increase":
        good = [c for c in cands if c[5][metric] > now * (1 + 1e-9)]
        good.sort(key=lambda c: -c[5][metric])
    else:
        good = [c for c in cands if c[5][metric] < now * (1 - 1e-9)]
        good.sort(key=lambda c: c[5][metric])

    name, unit = METRICS[metric]
    proposals, seen = [], set()
    for place, change, new_ids, new_gaps, m, v in good:
        if place in seen:                  # 바꾸는 곳마다 가장 좋은 것 하나만
            continue
        seen.add(place)
        text = f"{change}: {name} {_num(now)} → {_num(v[metric], unit)}"
        if mode == "target":
            text += f" (목표 {_num(target, unit)})"
        side = [f"{METRICS[k][0]} {_num(cur[k])} → {_num(v[k], METRICS[k][1])}"
                for k in ("field_mm", "magnification", "total_length_mm", "line_width_um", "signal")
                if k != metric and abs(v[k] - cur[k]) > 1e-9 * abs(cur[k])]
        if side:
            text += " · " + ", ".join(side)
        proposals.append({"text": text, "lens_ids": list(new_ids),
                          "gaps_mm": None if new_gaps is None else list(new_gaps), "expander": m, "values": v})
        if len(proposals) >= top_n:
            break
    return {"metric": metric, "current": cur, "tried": tried, "proposals": proposals}
