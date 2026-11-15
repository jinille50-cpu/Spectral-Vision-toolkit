"""입력 데이터 모델 (SPEC 입력 8종) + 검증 + JSON 읽기/쓰기.

@dataclass: MATLAB의 struct처럼 이름 붙은 필드를 가진 묶음을 만드는 문법.
__post_init__: 객체가 만들어진 직후 자동으로 불리는 함수 → 여기서 값 검증.
JSON 키 중 "_"로 시작하는 것은 메모(주석)로 보고 무시한다.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


# ---------- 검증 도우미 ----------
def _is_num(v) -> bool:
    # bool도 int의 일종이라 따로 제외
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _positive(name, v, allow_none=False):
    if v is None:
        if allow_none:
            return
        raise ValueError(f"{name}: 값이 필요합니다")
    if not _is_num(v) or v <= 0:
        raise ValueError(f"{name}: 양수여야 합니다 (현재 {v!r})")


def _nonneg(name, v, allow_none=False):
    """0 이상 (0 허용)"""
    if v is None:
        if allow_none:
            return
        raise ValueError(f"{name}: 값이 필요합니다")
    if not _is_num(v) or v < 0:
        raise ValueError(f"{name}: 0 이상이어야 합니다 (현재 {v!r})")


def _fraction(name, v):
    """0 < v <= 1"""
    if not _is_num(v) or not (0 < v <= 1):
        raise ValueError(f"{name}: 0보다 크고 1 이하여야 합니다 (현재 {v!r})")


def _from_dict(cls, d: dict):
    """dict → dataclass. "_" 키는 무시, 모르는 키는 오류."""
    if not isinstance(d, dict):
        raise ValueError(f"{cls.__name__}: 객체(dict)여야 합니다")
    names = {f.name for f in fields(cls)}
    data = {k: v for k, v in d.items() if not k.startswith("_")}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"{cls.__name__}: 모르는 항목 {sorted(unknown)}")
    return cls(**data)  # **dict: 키=값 인자로 풀어서 넘김


# ---------- 1. 레이저 ----------
@dataclass
class Laser:
    wavelength_nm: float
    power_w: float
    beam_diameter_mm: float | None = None   # 1/e² 지름
    divergence_mrad: float | None = None    # 전각(full angle), 0 = 회절 한계(M²=1)로 취급

    def __post_init__(self):
        _positive("laser.wavelength_nm", self.wavelength_nm)
        _positive("laser.power_w", self.power_w)
        _positive("laser.beam_diameter_mm", self.beam_diameter_mm, allow_none=True)
        _nonneg("laser.divergence_mrad", self.divergence_mrad, allow_none=True)


# ---------- 2. 조명 ----------
@dataclass
class Illumination:
    expander_magnifications: list = field(default_factory=lambda: [1.0])
    galvo_mirror_mm: list | None = None     # [세로, 가로] mm. 가로 = 스캔(기울어지는) 방향
    galvo_scan_deg: float | None = None     # 쓰는 광학 스캔 전각(라인 방향 훑기). None = 미정 → 필요한 각을 역계산해 표시
    galvo_incidence_deg: float = 45.0       # 갈바노 가운데 위치에서 입사각
    cylindrical_f_mm: float | None = None
    cylindrical_diameter_mm: float | None = None
    galvo_to_sample_lens_mm: float | None = None  # None이면 시료부 렌즈 f (텔레센트릭 조건)
    cyl_to_sample_lens_mm: float | None = None    # None이면 갈바노 바로 뒤(갈바노와 같은 거리)
    expander_lenses_mm: list | None = None  # 배율마다 [f1, f2] (오목은 음수). 간격 = f1 + f2
    usable_level: float | str = 0.5         # "쓸 만한 가운데" 기준: 세기 ≥ 가운데의 이 비율. 0.5 또는 "1/e"
    # 갈바노 사양 (None = 모름 → 그 제한은 적용 안 함). 각도는 모두 가운데 기준 ±값(반각)
    galvo_model: str = ""
    galvo_reflectance: float = 0.95         # 레이저 파장에서 미러 반사율 → 시료 파워에 곱함
    galvo_max_beam_mm: float | None = None  # 허용 최대 빔 지름
    galvo_max_mech_deg: float | None = None # 최대 기계각 ±. 광학각 = 기계각 × 2
    galvo_input_v: float | None = None      # 입력 전압 범위 ±V
    galvo_v_per_deg: float | None = None    # 지금 쓰는 V/° 설정 (기계각 1°당 전압)
    galvo_v_per_deg_options: list | None = None   # 고를 수 있는 V/° 설정
    galvo_beam_scan_limits: list | None = None    # [[빔 지름 이하(mm), +광학각, -광학각], ...] 빔 지름 오름차순
    # 실측해서 넣는 값 (None = 모름). 지금은 광경로 그림에만 쓴다 (계산은 평행광이라 거리·지름과 무관)
    expander_lens_diameters_mm: list | None = None  # 배율마다 [L1 지름, L2 지름] (mm). 모르는 렌즈는 null
    laser_to_galvo_mm: float | None = None          # 레이저 출구 → 갈바노 거리 (mm)

    @property
    def usable_level_value(self) -> float:
        """usable_level을 숫자로 ("1/e" → 0.368)"""
        return math.exp(-1) if self.usable_level == "1/e" else self.usable_level

    def __post_init__(self):
        if not isinstance(self.expander_magnifications, list) or not self.expander_magnifications:
            raise ValueError("illumination.expander_magnifications: 하나 이상의 배율 목록이어야 합니다")
        for m in self.expander_magnifications:
            _positive("illumination.expander_magnifications", m)
        if self.galvo_mirror_mm is not None:
            if not isinstance(self.galvo_mirror_mm, list) or len(self.galvo_mirror_mm) != 2:
                raise ValueError("illumination.galvo_mirror_mm: [세로, 가로] 두 값이어야 합니다")
            for g in self.galvo_mirror_mm:
                _positive("illumination.galvo_mirror_mm", g)
        if not _is_num(self.galvo_incidence_deg) or not (0 <= self.galvo_incidence_deg < 90):
            raise ValueError("illumination.galvo_incidence_deg: 0 이상 90 미만이어야 합니다")
        _positive("illumination.galvo_scan_deg", self.galvo_scan_deg, allow_none=True)
        _positive("illumination.cylindrical_f_mm", self.cylindrical_f_mm, allow_none=True)
        _positive("illumination.cylindrical_diameter_mm", self.cylindrical_diameter_mm, allow_none=True)
        _positive("illumination.galvo_to_sample_lens_mm", self.galvo_to_sample_lens_mm, allow_none=True)
        _positive("illumination.cyl_to_sample_lens_mm", self.cyl_to_sample_lens_mm, allow_none=True)
        if (self.galvo_to_sample_lens_mm is not None and self.cyl_to_sample_lens_mm is not None
                and self.cyl_to_sample_lens_mm > self.galvo_to_sample_lens_mm):
            raise ValueError("illumination: 원통형 렌즈는 갈바노와 시료부 렌즈 사이에 있어야 합니다")
        if self.expander_lenses_mm is not None:
            if (not isinstance(self.expander_lenses_mm, list)
                    or len(self.expander_lenses_mm) != len(self.expander_magnifications)):
                raise ValueError("illumination.expander_lenses_mm: 배율 목록과 같은 길이여야 합니다")
            # zip: 두 목록을 짝지어 같이 돈다
            for m, pair in zip(self.expander_magnifications, self.expander_lenses_mm):
                if (not isinstance(pair, list) or len(pair) != 2 or not all(_is_num(f) and f != 0 for f in pair)
                        or pair[0] + pair[1] <= 0 or abs(abs(pair[1] / pair[0]) - m) > 1e-6 * m):
                    raise ValueError(f"illumination.expander_lenses_mm: [f1, f2]의 |f2/f1|이 배율 {m}과 같고 "
                                     f"간격 f1+f2가 양수여야 합니다 (현재 {pair!r})")
        if self.usable_level != "1/e" and (not _is_num(self.usable_level) or not (0 < self.usable_level < 1)):
            raise ValueError("illumination.usable_level: 0~1 사이 숫자 또는 '1/e'여야 합니다")
        _fraction("illumination.galvo_reflectance", self.galvo_reflectance)
        for name in ("galvo_max_beam_mm", "galvo_max_mech_deg", "galvo_input_v", "galvo_v_per_deg"):
            _positive(f"illumination.{name}", getattr(self, name), allow_none=True)
        opts = self.galvo_v_per_deg_options
        if opts is not None:
            if not isinstance(opts, list) or not opts:
                raise ValueError("illumination.galvo_v_per_deg_options: 하나 이상의 목록이어야 합니다")
            for v in opts:
                _positive("illumination.galvo_v_per_deg_options", v)
            if self.galvo_v_per_deg is not None and self.galvo_v_per_deg not in opts:
                raise ValueError(f"illumination.galvo_v_per_deg: {opts} 중 하나여야 합니다 "
                                 f"(현재 {self.galvo_v_per_deg!r})")
        rows = self.galvo_beam_scan_limits
        if rows is not None:
            if not isinstance(rows, list) or not rows:
                raise ValueError("illumination.galvo_beam_scan_limits: 하나 이상의 목록이어야 합니다")
            for row in rows:
                if not isinstance(row, list) or len(row) != 3 or not all(_is_num(v) and v > 0 for v in row):
                    raise ValueError("illumination.galvo_beam_scan_limits: 각 줄은 [빔 지름, +광학각, -광학각] "
                                     f"양수 세 값이어야 합니다 (현재 {row!r})")
            if [r[0] for r in rows] != sorted({r[0] for r in rows}):   # {…}: 집합(중복 제거)
                raise ValueError("illumination.galvo_beam_scan_limits: 빔 지름이 작은 것부터 겹치지 않게 적어야 합니다")
        dias = self.expander_lens_diameters_mm
        if dias is not None:
            if not isinstance(dias, list) or len(dias) != len(self.expander_magnifications):
                raise ValueError("illumination.expander_lens_diameters_mm: 배율 목록과 같은 길이여야 합니다")
            for pair in dias:
                if pair is None:
                    continue
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ValueError("illumination.expander_lens_diameters_mm: 배율마다 [L1 지름, L2 지름] 또는 "
                                     f"null이어야 합니다 (현재 {pair!r})")
                for v in pair:
                    _positive("illumination.expander_lens_diameters_mm", v, allow_none=True)
        _positive("illumination.laser_to_galvo_mm", self.laser_to_galvo_mm, allow_none=True)
        if self.laser_to_galvo_mm is not None and self.expander_lenses_mm is not None:
            longest = max(p[0] + p[1] for p in self.expander_lenses_mm)
            if self.laser_to_galvo_mm <= longest:
                raise ValueError(f"illumination.laser_to_galvo_mm: 익스팬더 길이(f1+f2 = {longest:g} mm)보다 "
                                 f"길어야 합니다 (현재 {self.laser_to_galvo_mm!r})")


# ---------- 3. 수집 렌즈 ----------
@dataclass
class Collection:
    lenses: list                 # 재고 id, 시료 쪽부터
    gaps_mm: list | None = None  # [시료→L1, L1→L2, ...], None이면 4f 간격

    def __post_init__(self):
        if not isinstance(self.lenses, list) or not self.lenses:
            raise ValueError("collection.lenses: 렌즈 id 목록이 필요합니다")
        if self.gaps_mm is not None:
            if not isinstance(self.gaps_mm, list) or len(self.gaps_mm) != len(self.lenses):
                raise ValueError("collection.gaps_mm: 렌즈 수와 같은 길이여야 합니다 (시료→L1 포함)")
            for g in self.gaps_mm:
                _positive("collection.gaps_mm", g)


# ---------- 4. 분광기 ----------
@dataclass
class Spectrometer:
    f_number: float
    focal_length_mm: float
    grating_lines_per_mm: float
    slit_width_um: float
    center_shift_cm: float = 0.0          # 검출기 가운데에 오는 라만 이동 (cm⁻¹)
    slit_height_mm: float | None = None
    magnification: float = 1.0            # 슬릿 → 검출기 배율
    order: int = 1
    deviation_deg: float = 0.0            # 입사-회절 사이 각 (0 = Littrow 근사)
    model: str = ""

    def __post_init__(self):
        _positive("spectrometer.f_number", self.f_number)
        _positive("spectrometer.focal_length_mm", self.focal_length_mm)
        _positive("spectrometer.grating_lines_per_mm", self.grating_lines_per_mm)
        _positive("spectrometer.slit_width_um", self.slit_width_um)
        _positive("spectrometer.slit_height_mm", self.slit_height_mm, allow_none=True)
        _positive("spectrometer.magnification", self.magnification)
        if not isinstance(self.order, int) or isinstance(self.order, bool) or self.order < 1:
            raise ValueError("spectrometer.order: 1 이상의 정수여야 합니다")
        if not _is_num(self.center_shift_cm):
            raise ValueError("spectrometer.center_shift_cm: 숫자여야 합니다")
        if not _is_num(self.deviation_deg) or not (0 <= self.deviation_deg < 90):
            raise ValueError("spectrometer.deviation_deg: 0 이상 90 미만이어야 합니다")


# ---------- 5. 검출기 ----------
@dataclass
class Detector:
    pixels_spectral: int
    pixels_spatial: int
    pixel_um: float
    binning_options: list = field(default_factory=lambda: [1])
    min_exposure_s: float | None = None
    readout_s: float | None = None        # 한 장 읽기 시간 (연속 획득이면 노출과 겹침)
    model: str = ""

    def __post_init__(self):
        for name in ("pixels_spectral", "pixels_spatial"):
            v = getattr(self, name)  # getattr: 이름(문자열)으로 필드 값 꺼내기
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise ValueError(f"detector.{name}: 1 이상의 정수여야 합니다")
        _positive("detector.pixel_um", self.pixel_um)
        if not isinstance(self.binning_options, list) or not self.binning_options:
            raise ValueError("detector.binning_options: 목록이 필요합니다")
        for b in self.binning_options:
            if not isinstance(b, int) or isinstance(b, bool) or b < 1 or b > self.pixels_spatial:
                raise ValueError(f"detector.binning_options: 1~픽셀 수 사이 정수여야 합니다 (현재 {b!r})")
        _positive("detector.min_exposure_s", self.min_exposure_s, allow_none=True)
        _positive("detector.readout_s", self.readout_s, allow_none=True)

    @property
    def sensor_spatial_mm(self) -> float:
        """슬릿 방향(공간 축) 센서 길이"""
        return self.pixels_spatial * self.pixel_um * 1e-3

    @property
    def sensor_spectral_mm(self) -> float:
        return self.pixels_spectral * self.pixel_um * 1e-3


# ---------- 6. 필터 ----------
@dataclass
class Filter:
    name: str
    transmission: float

    def __post_init__(self):
        _fraction(f"filters[{self.name}].transmission", self.transmission)


# ---------- 7. 시료 ----------
@dataclass
class Sample:
    max_intensity_w_cm2: float | None = None
    area_mm: list = field(default_factory=lambda: [50.0, 50.0])

    def __post_init__(self):
        _positive("sample.max_intensity_w_cm2", self.max_intensity_w_cm2, allow_none=True)
        if not isinstance(self.area_mm, list) or len(self.area_mm) != 2:
            raise ValueError("sample.area_mm: [가로, 세로] 두 값이어야 합니다")
        for a in self.area_mm:
            _positive("sample.area_mm", a)


# ---------- 측정(스캔) 조건 ----------
EXPOSURE_MODES = ("same_snr", "same_exposure")   # 같은 신호 대 잡음비 / 같은 노출


@dataclass
class Scan:
    exposure_s: float | None = None        # 기본 노출 (기준 조합·기준 binning에서의 값)
    step_um: float | None = None           # 스캔 스텝. None = 시료 픽셀 크기(binning 반영)
    line_overhead_s: float = 0.0           # 줄마다 붙는 고정 시간
    exposure_mode: str = "same_snr"        # 조합 비교 때 노출 정하는 방법
    reference_lenses: list | None = None   # 같은 신호 대 잡음비 모드의 기준 조합 (재고 id)
    reference_binning: int | None = None

    def __post_init__(self):
        _positive("scan.exposure_s", self.exposure_s, allow_none=True)
        _positive("scan.step_um", self.step_um, allow_none=True)
        _nonneg("scan.line_overhead_s", self.line_overhead_s)
        if self.exposure_mode not in EXPOSURE_MODES:
            raise ValueError(f"scan.exposure_mode: {EXPOSURE_MODES} 중 하나여야 합니다")
        if self.reference_lenses is not None and (not isinstance(self.reference_lenses, list)
                                                  or not self.reference_lenses):
            raise ValueError("scan.reference_lenses: 렌즈 id 목록이어야 합니다")
        b = self.reference_binning
        if b is not None and (not isinstance(b, int) or isinstance(b, bool) or b < 1):
            raise ValueError("scan.reference_binning: 1 이상의 정수여야 합니다")


# ---------- 8. 렌즈 재고 ----------
@dataclass
class Lens:
    id: str
    f_mm: float
    diameter_mm: float
    air_glass_surfaces: int = 2
    ravg: float | None = None       # 공기-유리 면당 평균 반사율 (None이면 투과 계산 불가)
    quantity: int | None = None
    maker: str = ""
    kind: str = ""
    bfl_mm: float | None = None
    ar_range_nm: list | None = None

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("lens.id: 이름이 필요합니다")
        _positive(f"lens[{self.id}].f_mm", self.f_mm)
        _positive(f"lens[{self.id}].diameter_mm", self.diameter_mm)
        if not isinstance(self.air_glass_surfaces, int) or self.air_glass_surfaces < 0:
            raise ValueError(f"lens[{self.id}].air_glass_surfaces: 0 이상의 정수여야 합니다")
        if self.ravg is not None and (not _is_num(self.ravg) or not (0 <= self.ravg < 1)):
            raise ValueError(f"lens[{self.id}].ravg: 0 이상 1 미만이어야 합니다")
        if self.quantity is not None and (not isinstance(self.quantity, int) or self.quantity < 0):
            raise ValueError(f"lens[{self.id}].quantity: 0 이상의 정수여야 합니다")
        _positive(f"lens[{self.id}].bfl_mm", self.bfl_mm, allow_none=True)


class LensCatalog:
    """렌즈 재고. id → Lens. 추가/삭제/저장 가능."""

    def __init__(self, lenses=None, notes=None):
        self.lenses: dict[str, Lens] = {}
        self.notes = notes or {}   # "_" 메모 키 보존
        for lens in lenses or []:
            self.add(lens)

    def add(self, lens: Lens):
        if lens.id in self.lenses:
            raise ValueError(f"재고에 같은 id가 이미 있습니다: {lens.id}")
        self.lenses[lens.id] = lens

    def remove(self, lens_id: str):
        if lens_id not in self.lenses:
            raise KeyError(f"재고에 없는 렌즈: {lens_id}")
        del self.lenses[lens_id]

    def get(self, lens_id: str) -> Lens:
        if lens_id not in self.lenses:
            raise KeyError(f"재고에 없는 렌즈: {lens_id}")
        return self.lenses[lens_id]

    @classmethod   # 클래스 자체에서 부르는 함수: LensCatalog.from_dict(...)
    def from_dict(cls, d: dict) -> "LensCatalog":
        notes = {k: v for k, v in d.items() if k.startswith("_")}
        return cls([_from_dict(Lens, x) for x in d.get("lenses", [])], notes)

    def to_dict(self) -> dict:
        return {**self.notes, "lenses": [asdict(x) for x in self.lenses.values()]}

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def load_catalog(path) -> LensCatalog:
    return LensCatalog.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---------- 프로필 (1~7 묶음) ----------
@dataclass
class Profile:
    name: str
    laser: Laser
    illumination: Illumination
    collection: Collection
    spectrometer: Spectrometer
    detector: Detector
    filters: list
    sample: Sample
    scan: Scan = field(default_factory=Scan)   # 프로필에 "scan"이 없으면 기본값

    def check_lenses(self, catalog: LensCatalog):
        """수집 렌즈 id(기준 조합 포함)가 재고에 다 있는지 확인"""
        ids = self.collection.lenses + (self.scan.reference_lenses or [])
        missing = [i for i in ids if i not in catalog.lenses]
        if missing:
            raise ValueError(f"collection.lenses: 재고에 없는 렌즈 {missing}")

    @classmethod
    def from_dict(cls, d: dict) -> "Profile":
        if not isinstance(d, dict):
            raise ValueError("프로필은 객체(dict)여야 합니다")
        need = ["name", "laser", "illumination", "collection", "spectrometer", "detector", "filters", "sample"]
        miss = [k for k in need if k not in d]
        if miss:
            raise ValueError(f"프로필에 없는 항목: {miss}")
        if not isinstance(d["filters"], list):
            raise ValueError("filters: 목록이어야 합니다")
        return cls(
            name=d["name"],
            laser=_from_dict(Laser, d["laser"]),
            illumination=_from_dict(Illumination, d["illumination"]),
            collection=_from_dict(Collection, d["collection"]),
            spectrometer=_from_dict(Spectrometer, d["spectrometer"]),
            detector=_from_dict(Detector, d["detector"]),
            filters=[_from_dict(Filter, x) for x in d["filters"]],
            sample=_from_dict(Sample, d["sample"]),
            scan=_from_dict(Scan, d.get("scan", {})),
        )


def load_profile(path, catalog: LensCatalog | None = None) -> Profile:
    p = Profile.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
    if catalog is not None:
        p.check_lenses(catalog)
    return p
