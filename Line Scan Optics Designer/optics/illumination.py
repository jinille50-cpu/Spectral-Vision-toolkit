"""조명 계산 (가우시안 빔 ABCD, 얇은 렌즈, 수차 없음).

경로: 레이저 → 익스팬더(배율 m, 이상적 무초점) → 갈바노 → 원통형 렌즈 → 시료부 렌즈(수집 L1) → 시료
축 2개를 따로 추적한다 (원통형 렌즈는 x축에만 굴절력).
  x = 라인 방향 (원통형 렌즈가 x로 퍼뜨림 → 라인 길이 ≈ D·f_s/f_c). 갈바노도 x로 훑는다(삼각파)
  y = 라인 폭 방향 (시료부 렌즈가 모음 → 라인 폭 ≈ λf_s/(π w))
갈바노 각도는 고정값이 없어도 된다: 훑기 폭(sweep_mm)을 주면 필요한 광학 전각을 역계산한다.
  시료에서 훑기 폭 = |B|·(광학 전각), B = 갈바노→시료 x축 광선 행렬의 B (원통형 렌즈가 갈바노 바로 뒤면 f_s)
갈바노 사양(프로필): 반사율은 시료 파워에 곱하고, 빔 지름·V/° 설정에 따른 사용 가능한 광학 스캔각을 넘으면 경고.

q 파라미터: q = z + i·z_R. 렌즈 ABCD [[1,0],[-1/f,1]] → q' = q/(1 − q/f), 자유 공간 → q' = q + d.
익스팬더(무초점, 배율 m) → q' = m²·q (빔 반지름 m배, 발산각 1/m).
빔 반지름 w는 1/e² 기준. 발산각이 회절 한계보다 크면 M² = θ/θ_회절 로 넣는다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# np.vectorize: 숫자 하나용 함수(math.erf)를 배열에도 쓸 수 있게 감싸는 것 (MATLAB의 arrayfun 비슷)
_erf = np.vectorize(math.erf)

E2 = math.exp(-2)   # 1/e² 세기


# ---------- 가우시안 빔 ----------
def q_waist(w0_mm: float, lam_mm: float, m2: float = 1.0) -> complex:
    """허리 위치의 q (1j = 허수 단위 i)"""
    return 1j * math.pi * w0_mm ** 2 / (m2 * lam_mm)


def q_lens(q: complex, f_mm: float) -> complex:
    return q / (1 - q / f_mm)


def w_of_q(q: complex, lam_mm: float, m2: float = 1.0) -> float:
    """q → 1/e² 반지름 (mm)"""
    return math.sqrt(-m2 * lam_mm / (math.pi * (1 / q).imag))


def beam_m2(w0_mm: float, lam_mm: float, divergence_mrad: float | None) -> float:
    """발산 전각(mrad)으로 M². 0/None 또는 회절 한계보다 작으면 1."""
    if not divergence_mrad:
        return 1.0
    theta_diff = lam_mm / (math.pi * w0_mm)        # 회절 한계 반각 (rad)
    return max(1.0, divergence_mrad * 1e-3 / 2 / theta_diff)


# ---------- 라인 방향 세기 분포 ----------
def line_profile(x_mm, w_mm: float, sweep_mm: float = 0.0):
    """라인 방향 세기 (가운데 = 1).
    sweep_mm > 0: 갈바노 삼각파로 라인 방향으로 sweep_mm(전폭)만큼 훑을 때 시간 평균.
    삼각파는 속도가 일정 → 머무는 시간이 [-a, a]에서 고름 → 가우시안과 사각형의 합성곱."""
    x = np.asarray(x_mm, dtype=float)
    if sweep_mm <= 0:
        return np.exp(-2 * x ** 2 / w_mm ** 2)
    a, r2 = sweep_mm / 2, math.sqrt(2) / w_mm
    return 0.5 * (_erf(r2 * (x + a)) - _erf(r2 * (x - a))) / math.erf(r2 * a)


def sweep_peak_factor(w_mm: float, sweep_mm: float) -> float:
    """삼각파 훑기에서 가운데 시간 평균 세기 / 정지 빔 최대 세기"""
    if sweep_mm <= 0:
        return 1.0
    a = sweep_mm / 2
    return math.sqrt(math.pi / 2) * w_mm / (2 * a) * math.erf(math.sqrt(2) * a / w_mm)


def full_width(w_mm: float, sweep_mm: float, level: float) -> float:
    """세기가 가운데의 level배가 되는 전폭 (mm). 이분법(bisection)으로 찾음."""
    lo, hi = 0.0, sweep_mm / 2 + 5 * w_mm
    for _ in range(80):
        mid = (lo + hi) / 2
        if float(line_profile(mid, w_mm, sweep_mm)) > level:
            lo = mid
        else:
            hi = mid
    return 2 * lo


def fraction_within(half_mm: float, w_mm: float, sweep_mm: float) -> float:
    """라인 방향 [-half, half] 안에 들어오는 빛 비율"""
    if sweep_mm <= 0:
        return math.erf(math.sqrt(2) * half_mm / w_mm)
    xmax = sweep_mm / 2 + 6 * w_mm
    x = np.linspace(-xmax, xmax, 20001)
    p = line_profile(x, w_mm, sweep_mm)
    inside = np.abs(x) <= half_mm
    return float(np.trapezoid(p * inside, x) / np.trapezoid(p, x))  # trapezoid: MATLAB trapz와 같음


def required_sweep_mm(w_mm: float, target_mm: float, level: float) -> float:
    """세기 ≥ level 인 가운데 길이가 target_mm가 되는 훑기 전폭. 정지 빔으로 이미 되면 0. 이분법."""
    if full_width(w_mm, 0.0, level) >= target_mm:
        return 0.0
    lo, hi = 0.0, target_mm + 10 * w_mm
    for _ in range(60):
        mid = (lo + hi) / 2
        if full_width(w_mm, mid, level) < target_mm:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------- 클리핑 ----------
def clip_rect(wx_mm, wy_mm, half_x_mm, half_y_mm) -> float:
    """직사각형 개구(가운데 정렬)를 지나는 가우시안 빛 비율. 두 축이 독립이라 곱."""
    r2 = math.sqrt(2)
    return math.erf(r2 * half_x_mm / wx_mm) * math.erf(r2 * half_y_mm / wy_mm)


def clip_circle(wx_mm, wy_mm, radius_mm, y_offset_mm: float = 0.0, n: int = 401) -> float:
    """원형 개구를 지나는 타원 가우시안 빛 비율 (빔 중심이 y로 y_offset만큼 벗어남). 격자 적분."""
    t = np.linspace(-1, 1, n) * radius_mm
    X, Y = np.meshgrid(t, t)
    inside = X ** 2 + Y ** 2 <= radius_mm ** 2
    I = np.exp(-2 * X ** 2 / wx_mm ** 2 - 2 * (Y - y_offset_mm) ** 2 / wy_mm ** 2)
    dA = (t[1] - t[0]) ** 2
    total = math.pi * wx_mm * wy_mm / 2       # 가우시안 전체 적분
    return float(min(1.0, (I * inside).sum() * dA / total))


# ---------- 갈바노 스캔각 제한 ----------
def galvo_angle_limits(illum, beam_diameter_mm: float, v_per_deg: float | None = None) -> dict | None:
    """갈바노에서 빔 지름과 V/° 설정으로 쓸 수 있는 광학 스캔각. 사양을 하나도 모르면 None.
    기계각 한계 = min(최대 기계각, 입력 전압 / (V/°)), 광학각 = 기계각 × 2.
    빔 지름 표는 '이 지름 이하' 줄 중 가장 작은 줄을 쓴다 (사이 값은 큰 쪽 빔 줄 = 보수적).
    반환 값의 각도는 모두 도(°):
      mech_half_deg        설정으로 정해지는 기계각 ±
      setting_optical_half_deg  그 광학각 ±
      plus_deg, minus_deg  쓸 수 있는 광학각 +쪽 / -쪽 (빔 지름 표와 설정 중 작은 값)
      symmetric_full_deg   가운데(0°) 기준 대칭으로 훑을 때 광학 전각 = 2 × min(+, -)
      offset_full_deg      훑는 가운데를 옮길 때 광학 전각 = (+) + (-)
      beam_over_max        빔이 허용 최대 빔(또는 표의 가장 큰 빔)보다 큼"""
    v = v_per_deg if v_per_deg is not None else illum.galvo_v_per_deg
    mech = [illum.galvo_max_mech_deg] if illum.galvo_max_mech_deg is not None else []
    if illum.galvo_input_v is not None and v is not None:
        mech.append(illum.galvo_input_v / v)
    mech_half = min(mech) if mech else None
    rows = illum.galvo_beam_scan_limits
    if mech_half is None and rows is None and illum.galvo_max_beam_mm is None:
        return None
    tol = 1e-9                                  # 7.0000000001 같은 반올림 오차 여유
    row = None
    over = illum.galvo_max_beam_mm is not None and beam_diameter_mm > illum.galvo_max_beam_mm + tol
    if rows is not None:
        # next(...): 조건에 맞는 첫 줄. 없으면 None
        row = next((r for r in rows if beam_diameter_mm <= r[0] + tol), None)
        if row is None:
            row, over = rows[-1], True          # 표보다 큰 빔 → 가장 큰 빔 줄을 쓰고 경고
    plus = [row[1]] if row is not None else []
    minus = [row[2]] if row is not None else []
    if mech_half is not None:
        plus.append(2 * mech_half)
        minus.append(2 * mech_half)
    p, m = (min(plus), min(minus)) if plus else (None, None)
    return {"beam_mm": beam_diameter_mm, "v_per_deg": v, "mech_half_deg": mech_half,
            "setting_optical_half_deg": 2 * mech_half if mech_half is not None else None,
            "beam_row_mm": row[0] if row is not None else None,
            "plus_deg": p, "minus_deg": m,
            "symmetric_full_deg": 2 * min(p, m) if p is not None else None,
            "offset_full_deg": p + m if p is not None else None,
            "beam_over_max": over}


def galvo_limits_by_setting(illum, beam_diameter_mm: float) -> dict:
    """V/° 설정마다 쓸 수 있는 스캔각. 반환 {V/°: galvo_angle_limits 결과}"""
    return {v: galvo_angle_limits(illum, beam_diameter_mm, v) for v in illum.galvo_v_per_deg_options or []}


# ---------- 결과 ----------
@dataclass
class BeamPoint:
    name: str
    z_mm: float          # 갈바노에서 거리 (익스팬더 앞 레이저 출구 = 0으로 같이 둠)
    wx_mm: float         # 1/e² 반지름, 라인 방향
    wy_mm: float         # 1/e² 반지름, 폭(스캔) 방향


@dataclass
class IlluminationResult:
    expander: float
    m2: float
    points: list                      # BeamPoint 목록 (각 지점 빔 크기)
    line_length_mm: float             # 라인 방향 1/e² 전폭 (삼각파 훑기 포함)
    usable_length_mm: float           # 세기 ≥ usable_level 인 가운데 길이
    usable_level: float
    line_width_um: float              # 폭 방향 1/e² 전폭 (ABCD)
    line_width_fwhm_um: float
    line_width_approx_um: float       # 2·λf_s/(π w) 근사 (1/e² 전폭)
    sweep_mm: float
    field_mm: float                   # 수집 시야
    edge_to_center: float             # 시야 끝 세기 / 가운데
    fraction_in_field: float          # 시야 안 빛 비율 (라인 방향)
    clip_galvo: float                 # 갈바노 통과 비율 (스캔 끝 기준, 나쁜 쪽)
    clip_galvo_center: float
    clip_cyl: float                   # 원통형 렌즈 통과 비율 (스캔 끝 기준)
    clip_cyl_center: float
    power_on_sample_w: float          # 스캔 가운데 기준
    peak_w_cm2: float
    mean_w_cm2: float                 # 파워 / (1/e² 길이 × 1/e² 폭)
    max_w_cm2: float | None
    over_limit: bool | None           # None = 허용값 모름
    slit_on_sample_um: float
    narrower_than_slit: bool          # 라인 1/e² 폭 < 슬릿 투영 폭
    scan_gap: dict                    # binning → {"step_um", "gap", "min_over_max"}
    galvo_to_sample_lens_mm: float
    sample_lens_f_mm: float
    telecentric_ok: bool              # 갈바노가 시료부 렌즈 앞 초점에 있는지 (4f 조건)
    telecentric_error_deg: float      # 스캔 끝에서 시료 입사각
    sweep_per_rad_mm: float           # 갈바노 광학각 1 rad당 시료 라인 방향 이동 (x축 행렬의 B)
    galvo_optical_full_deg: float     # 이 훑기 폭에 쓰인 갈바노 광학 전각 (훑지 않으면 0)
    galvo_reflectance: float = 1.0    # 시료 파워에 곱한 갈바노 반사율
    galvo_beam_mm: float = 0.0        # 갈바노에서 빔 지름 (1/e², 익스팬더 뒤)
    galvo_limits: dict | None = None  # galvo_angle_limits 결과 (사양 모르면 None)
    galvo_over_limit: bool | None = None   # 쓰인 광학 전각이 대칭 제한을 넘는지 (None = 제한 모름)
    notes: list = field(default_factory=list)


def stepped_coverage(width_radius_um: float, step_um: float) -> float:
    """라인을 step 간격으로 찍었을 때 (멈춤-노출) 세기 합의 최소/최대 비율"""
    k = np.arange(-20, 21)
    def s(y):
        return float(np.exp(-2 * (y - k * step_um) ** 2 / width_radius_um ** 2).sum())
    return s(step_um / 2) / s(0.0)


def compute_illumination(laser, illum, sample_lens_f_mm: float, sample_dist_mm: float,
                         field_mm: float, slit_on_sample_um: float, pixel_on_sample_um: dict,
                         max_w_cm2: float | None = None, expander: float = 1.0,
                         sweep_mm: float | None = None, usable_level: float | None = None,
                         telecentric_tol_mm: float = 1.0) -> IlluminationResult:
    """조명 계산 전체.
    sample_dist_mm: 시료부 렌즈 → 시료 (수집 간격 g0)
    pixel_on_sample_um: binning → 시료 픽셀 (스캔 스텝 = 픽셀 크기로 봄)
    sweep_mm: 라인 방향 삼각파 훑기 전폭 (0 = 정지). None이면 illum.galvo_scan_deg로 정하고, 그것도 없으면 0
    usable_level: 쓸 만한 가운데 기준. None이면 illum.usable_level (기본 0.5)"""
    if usable_level is None:
        usable_level = illum.usable_level_value
    notes = []
    if laser.beam_diameter_mm is None:
        raise ValueError("laser.beam_diameter_mm 가 없어 조명 계산을 할 수 없습니다")
    if illum.cylindrical_f_mm is None:
        raise ValueError("illumination.cylindrical_f_mm 가 없어 조명 계산을 할 수 없습니다")
    lam = laser.wavelength_nm * 1e-6        # mm
    w0 = laser.beam_diameter_mm / 2
    m2 = beam_m2(w0, lam, laser.divergence_mrad)
    if not laser.divergence_mrad:
        notes.append("발산각 0 → 회절 한계 가우시안(M²=1)으로 계산")
    f_c, f_s = illum.cylindrical_f_mm, sample_lens_f_mm
    d_gs = illum.galvo_to_sample_lens_mm if illum.galvo_to_sample_lens_mm is not None else f_s
    d_cs = illum.cyl_to_sample_lens_mm if illum.cyl_to_sample_lens_mm is not None else d_gs
    d_gc = d_gs - d_cs

    # 레이저 출구(허리) → 익스팬더 → 갈바노 (레이저~갈바노 거리는 0으로 근사: 평행광)
    qx = qy = q_waist(w0, lam, m2)
    pts = [BeamPoint("레이저 출구", 0.0, w0, w0)]
    qx, qy = expander ** 2 * qx, expander ** 2 * qy
    z = 0.0
    pts.append(BeamPoint("갈바노 (익스팬더 뒤)", z, w_of_q(qx, lam, m2), w_of_q(qy, lam, m2)))
    qx, qy, z = qx + d_gc, qy + d_gc, z + d_gc
    pts.append(BeamPoint("원통형 렌즈", z, w_of_q(qx, lam, m2), w_of_q(qy, lam, m2)))
    w_cyl = (pts[-1].wx_mm, pts[-1].wy_mm)
    qx = q_lens(qx, f_c)                     # x축에만 굴절
    qx, qy, z = qx + d_cs, qy + d_cs, z + d_cs
    pts.append(BeamPoint("시료부 렌즈", z, w_of_q(qx, lam, m2), w_of_q(qy, lam, m2)))
    qx, qy = q_lens(qx, f_s), q_lens(qy, f_s)
    qx, qy, z = qx + sample_dist_mm, qy + sample_dist_mm, z + sample_dist_mm
    wx, wy = w_of_q(qx, lam, m2), w_of_q(qy, lam, m2)
    pts.append(BeamPoint("시료", z, wx, wy))

    # 갈바노 → 시료 x축 광선 행렬 (갈바노에서 각 θ로 꺾인 광선: 시료 위치 = B·θ, 시료 입사각 = D·θ)
    def _prop(d):
        return np.array([[1.0, d], [0.0, 1.0]])
    def _lens(f):
        return np.array([[1.0, 0.0], [-1.0 / f, 1.0]])
    # @ : 행렬 곱 (MATLAB의 *). 빛이 지나는 순서의 반대로 곱한다
    Mx = _prop(sample_dist_mm) @ _lens(f_s) @ _prop(d_cs) @ _lens(f_c) @ _prop(d_gc)
    Bx, Dx = float(Mx[0, 1]), float(Mx[1, 1])
    if sweep_mm is None:
        half_opt = math.radians(illum.galvo_scan_deg) / 2 if illum.galvo_scan_deg else 0.0
        sweep_mm = 2 * half_opt * abs(Bx)
    elif sweep_mm > 0 and abs(Bx) > 1e-9:
        half_opt = sweep_mm / (2 * abs(Bx))
    else:
        half_opt = 0.0
        if sweep_mm > 0:
            notes.append("갈바노 각으로 시료에서 라인이 움직이지 않는 배치(B=0) → 갈바노 각 계산 불가")

    # 라인 길이, 분포
    L = full_width(wx, sweep_mm, E2)
    usable = full_width(wx, sweep_mm, usable_level)
    edge = float(line_profile(field_mm / 2, wx, sweep_mm))
    frac = fraction_within(field_mm / 2, wx, sweep_mm)

    # 라인 폭
    width = 2 * wy * 1e3
    fwhm = width * math.sqrt(math.log(2) / 2)
    w_g = pts[1].wy_mm
    approx = 2 * m2 * lam * f_s / (math.pi * w_g) * 1e3

    # 클리핑: 갈바노 (가로 = 스캔 방향, 입사각만큼 길게 비침. 갈바노에서 빔이 둥글어 축 이름은 결과와 무관)
    if illum.galvo_mirror_mm is not None:
        h, wd = illum.galvo_mirror_mm
        inc0 = math.radians(illum.galvo_incidence_deg)
        inc1 = inc0 + half_opt / 2           # 기계각 = 광학각/2
        if inc1 >= math.pi / 2:
            raise ValueError("갈바노 입사각 + 스캔 반각이 90°를 넘습니다")
        gx, gy = pts[1].wx_mm, pts[1].wy_mm
        clip_g0 = clip_rect(gx, gy, h / 2, wd / 2 * math.cos(inc0))
        clip_g = clip_rect(gx, gy, h / 2, wd / 2 * math.cos(inc1))
    else:
        clip_g0 = clip_g = 1.0
        notes.append("갈바노 크기 모름 → 클리핑 1로 둠")
    # 원통형 렌즈: 스캔 끝에서 빔이 스캔 방향으로 d_gc·tan(반각) 만큼 벗어남 (렌즈 앞 빔이 둥글어 축은 무관)
    if illum.cylindrical_diameter_mm is not None:
        r = illum.cylindrical_diameter_mm / 2
        clip_c0 = clip_circle(*w_cyl, r)
        clip_c = clip_circle(*w_cyl, r, d_gc * math.tan(half_opt))
    else:
        clip_c0 = clip_c = 1.0
        notes.append("원통형 렌즈 지름 모름 → 클리핑 1로 둠")

    # 갈바노 스캔각 제한 (익스팬더 뒤 빔 지름 = 1/e² 지름으로 봄)
    galvo_beam = 2 * max(pts[1].wx_mm, pts[1].wy_mm)
    used_full = math.degrees(2 * half_opt)
    lim = galvo_angle_limits(illum, galvo_beam)
    galvo_over = None
    if lim is not None:
        if lim["beam_over_max"]:
            notes.append(f"경고: 갈바노에서 빔 지름 {galvo_beam:.2f} mm가 허용 최대 빔보다 큼")
        if lim["symmetric_full_deg"] is not None:
            galvo_over = used_full > lim["symmetric_full_deg"] + 1e-9
            if galvo_over:
                notes.append(f"경고: 갈바노 광학 전각 {used_full:.2f}°가 사용 가능한 "
                             f"{lim['symmetric_full_deg']:.2f}°(빔 {galvo_beam:.2f} mm, 대칭 기준)를 넘음")

    # 세기 (power_w는 시료단 값으로 입력됨, 갈바노 반사율과 클리핑만 곱함)
    P = laser.power_w * illum.galvo_reflectance * clip_g0 * clip_c0
    peak = 2 * P / (math.pi * wx * wy) * sweep_peak_factor(wx, sweep_mm) * 100   # W/mm² → W/cm²
    mean = P / (L * width * 1e-3) * 100
    over = None if max_w_cm2 is None else peak > max_w_cm2
    if max_w_cm2 is None:
        notes.append("허용 세기 모름(null) → 경고 없이 W/cm²만 계산")

    # 스캔 스텝 빈틈 (스텝 = 시료 픽셀, 멈춤-노출 방식)
    gaps = {}
    for b, step in pixel_on_sample_um.items():
        gaps[b] = {"step_um": step, "gap": fwhm < step,
                   "min_over_max": stepped_coverage(width / 2, step)}

    # 4f(텔레센트릭) 조건: 스캔해도 시료에 수직 입사(D=0)인지.
    # 원통형 렌즈가 갈바노 바로 뒤면 D = 1 − d_gs/f_s → 갈바노가 시료부 렌즈 앞 초점(거리 f_s)일 때 만족
    tele_err = math.degrees(half_opt * Dx)
    tele_ok = abs(Dx) * f_s <= telecentric_tol_mm
    if illum.galvo_to_sample_lens_mm is None:
        notes.append("갈바노–시료부 렌즈 거리 모름 → f_s(조건 만족)로 가정")

    return IlluminationResult(
        expander=expander, m2=m2, points=pts, line_length_mm=L, usable_length_mm=usable,
        usable_level=usable_level, line_width_um=width, line_width_fwhm_um=fwhm,
        line_width_approx_um=approx, sweep_mm=sweep_mm, field_mm=field_mm, edge_to_center=edge,
        fraction_in_field=frac, clip_galvo=clip_g, clip_galvo_center=clip_g0, clip_cyl=clip_c,
        clip_cyl_center=clip_c0, power_on_sample_w=P, peak_w_cm2=peak, mean_w_cm2=mean,
        max_w_cm2=max_w_cm2, over_limit=over, slit_on_sample_um=slit_on_sample_um,
        narrower_than_slit=width < slit_on_sample_um, scan_gap=gaps,
        galvo_to_sample_lens_mm=d_gs, sample_lens_f_mm=f_s, telecentric_ok=tele_ok,
        telecentric_error_deg=tele_err, sweep_per_rad_mm=Bx,
        galvo_optical_full_deg=used_full, galvo_reflectance=illum.galvo_reflectance,
        galvo_beam_mm=galvo_beam, galvo_limits=lim, galvo_over_limit=galvo_over, notes=notes,
    )


def check_galvo_angle(result: IlluminationResult, optical_full_deg: float | None) -> dict:
    """필요한 갈바노 광학 전각이 사용 가능한 각(빔 지름·V/° 설정 반영) 안인지.
    반환 {"optical_full_deg", "limit_full_deg"(대칭), "limit_offset_full_deg"(가운데 옮김),
          "over_limit", "within_offset", "warning"}. 제한이나 각을 모르면 over_limit = None."""
    lim = result.galvo_limits
    sym = lim["symmetric_full_deg"] if lim is not None else None
    off = lim["offset_full_deg"] if lim is not None else None
    over = within = warning = None
    if sym is not None and optical_full_deg is not None:
        over = optical_full_deg > sym + 1e-9
        within = optical_full_deg <= off + 1e-9
        if over:
            warning = (f"필요한 갈바노 광학 전각 {optical_full_deg:.2f}°가 사용 가능한 {sym:.2f}°"
                       f"(빔 {result.galvo_beam_mm:.2f} mm, V/° {lim['v_per_deg']})를 넘음")
            if within:
                warning += f" — 훑는 가운데를 옮기면 {off:.2f}°까지 가능"
    return {"optical_full_deg": optical_full_deg, "limit_full_deg": sym, "limit_offset_full_deg": off,
            "over_limit": over, "within_offset": within, "warning": warning}


def required_galvo_scan(result: IlluminationResult, target_mm: float | None = None) -> dict:
    """쓸 만한 가운데 길이를 target_mm(기본 = 수집 시야)로 만드는 데 필요한 훑기 폭과 갈바노 광학 전각.
    반환 {"target_mm", "sweep_mm", "optical_full_deg"}. 각을 못 구하면(B=0) optical_full_deg = None.
    정지 빔으로 이미 목표를 넘으면 0."""
    target = target_mm if target_mm is not None else result.field_mm
    sweep = required_sweep_mm(result.points[-1].wx_mm, target, result.usable_level)
    b = abs(result.sweep_per_rad_mm)
    if sweep == 0:
        deg = 0.0
    else:
        deg = math.degrees(sweep / b) if b > 1e-9 else None
    return {"target_mm": target, "sweep_mm": sweep, "optical_full_deg": deg}


def slit_crossing_expander(laser, illum, sample_lens_f_mm, sample_dist_mm, slit_on_sample_um,
                           lo: float = 0.01, hi: float = 1000.0) -> float | None:
    """라인 1/e² 폭이 슬릿 투영 폭과 같아지는 익스팬더 배율 (이보다 크면 슬릿보다 좁음)."""
    def width(m):
        return compute_illumination(laser, illum, sample_lens_f_mm, sample_dist_mm, 1.0,
                                    slit_on_sample_um, {}, expander=m).line_width_um
    if (width(lo) - slit_on_sample_um) * (width(hi) - slit_on_sample_um) > 0:
        return None
    a, b = math.log(lo), math.log(hi)      # 로그 눈금에서 이분법
    for _ in range(60):
        mid = (a + b) / 2
        if width(math.exp(mid)) > slit_on_sample_um:
            a = mid
        else:
            b = mid
    return math.exp((a + b) / 2)


def compare_expanders(laser, illum, sample_lens_f_mm, sample_dist_mm, field_mm, slit_on_sample_um,
                      pixel_on_sample_um, max_w_cm2=None, magnifications=None, sweep_mm=None):
    """익스팬더 배율별 결과 목록 + 슬릿 폭 교차 배율"""
    mags = magnifications if magnifications is not None else illum.expander_magnifications
    rows = [compute_illumination(laser, illum, sample_lens_f_mm, sample_dist_mm, field_mm,
                                 slit_on_sample_um, pixel_on_sample_um, max_w_cm2, m, sweep_mm)
            for m in mags]
    m_cross = slit_crossing_expander(laser, illum, sample_lens_f_mm, sample_dist_mm, slit_on_sample_um)
    return rows, m_cross


def compute_illumination_from_profile(profile, catalog, collection_result, expander=None,
                                      sweep_mm: float | None = None) -> IlluminationResult:
    """프로필 + 재고 + 수집 결과로 조명 계산. 시료부 렌즈 = 수집 L1."""
    l1 = catalog.get(profile.collection.lenses[0])
    m = expander if expander is not None else profile.illumination.expander_magnifications[0]
    cr = collection_result
    return compute_illumination(profile.laser, profile.illumination, l1.f_mm, cr.gaps_mm[0],
                                cr.field_mm, cr.slit_width_on_sample_um, cr.pixel_on_sample_um,
                                profile.sample.max_intensity_w_cm2, m, sweep_mm)


def beam_envelope(laser, illum, sample_lens_f_mm: float, sample_dist_mm: float,
                  expander: float = 1.0, n_per_segment: int = 200) -> dict:
    """갈바노 → 시료 사이 빔 반지름(1/e²)을 z를 따라 촘촘히 계산 (그래프용). compute_illumination과 같은 전파.
    반환 {"z_mm", "wx_mm", "wy_mm"(numpy 배열, z = 갈바노에서 거리),
          "elements": [(이름, z_mm)] 갈바노·원통형 렌즈·시료부 렌즈·시료 위치}"""
    lam = laser.wavelength_nm * 1e-6
    w0 = laser.beam_diameter_mm / 2
    m2 = beam_m2(w0, lam, laser.divergence_mrad)
    f_c, f_s = illum.cylindrical_f_mm, sample_lens_f_mm
    d_gs = illum.galvo_to_sample_lens_mm if illum.galvo_to_sample_lens_mm is not None else f_s
    d_cs = illum.cyl_to_sample_lens_mm if illum.cyl_to_sample_lens_mm is not None else d_gs
    d_gc = d_gs - d_cs
    qx = qy = expander ** 2 * q_waist(w0, lam, m2)
    zs, wxs, wys = [], [], []
    z0 = 0.0

    def _segment(qx, qy, length):
        # 구간 안에서 q' = q + d 로 빔 반지름을 모은다. nonlocal: 바깥 함수의 변수 z0를 고쳐 쓴다는 표시
        nonlocal z0
        for d in np.linspace(0.0, length, n_per_segment if length > 0 else 1):
            zs.append(z0 + d)
            wxs.append(w_of_q(qx + d, lam, m2))
            wys.append(w_of_q(qy + d, lam, m2))
        z0 += length
        return qx + length, qy + length

    qx, qy = _segment(qx, qy, d_gc)
    qx = q_lens(qx, f_c)                      # 원통형 렌즈: x축에만 굴절
    qx, qy = _segment(qx, qy, d_cs)
    qx, qy = q_lens(qx, f_s), q_lens(qy, f_s)
    _segment(qx, qy, sample_dist_mm)
    return {"z_mm": np.array(zs), "wx_mm": np.array(wxs), "wy_mm": np.array(wys),
            "elements": [("갈바노", 0.0), ("원통형 렌즈", d_gc), ("시료부 렌즈", d_gs),
                         ("시료", d_gs + sample_dist_mm)]}
