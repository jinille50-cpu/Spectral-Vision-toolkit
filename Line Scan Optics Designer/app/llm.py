"""LLM(선택 기능): 로컬 Ollama로 1) 말로 한 조건 → 조건·가중치, 2) 추천 이유 설명, 3) 말로 한 수정 요청 → 목표.
Qt 없음.

LLM은 숫자를 만들거나 바꾸지 못한다. 답을 받은 뒤 코드로 대조한다.
  - 조건 변환: 조건 값은 사용자가 말에 쓴 숫자(단위 환산만 허용)와 같아야 받는다. 아니면 그 조건을 버린다.
  - 이유 설명: 글 안의 숫자가 전부 계산 결과(넘겨준 표)에 있어야 받는다. 하나라도 없으면 글 전체를 버린다.
  - 수정 요청: LLM은 "무엇을 어느 쪽으로"만 정한다. 목표값은 말에 쓴 숫자여야 받고, 수정안의 숫자는 코드가 계산한다.
서버가 없으면 check()가 (False, 이유)를 돌려주고, 화면은 LLM 버튼만 꺼 둔다.
"""
from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from pathlib import Path

from . import tables

DEFAULT_SETTINGS = {"ollama_url": "http://localhost:11434", "ollama_model": "gemma4:12b"}

# 조건 항목 → 사용자가 말한 숫자에 곱해도 되는 값 (단위 환산). 항목의 단위는 이름 끝에 있음
CONSTRAINT_FACTORS = {
    "field_mm": (1.0, 10.0, 0.001),              # mm, cm → mm, µm → mm
    "pixel_um": (1.0, 1000.0),                   # µm, mm → µm
    "total_length_mm": (1.0, 10.0, 1000.0),      # mm, cm → mm, m → mm
    "magnification": (1.0,),
    "total_time_h": (1.0, 1 / 60, 1 / 3600),     # 시간, 분 → 시간, 초 → 시간
}
WEIGHT_KEYS = ("signal", "field", "resolution", "uniformity", "time")
WEIGHT_MAX = 10.0

_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")     # 정수 또는 소수 (부호·지수 표기는 안 봄)

PARSE_SYSTEM = """사용자가 말로 한 광학계 조합 탐색 조건을 JSON으로 바꿔라. JSON만 출력한다.
형식: {"constraints": {"항목": {"min": 숫자 또는 null, "max": 숫자 또는 null}}, "weights": {"항목": 숫자}}
constraints 항목 (단위 고정):
  field_mm = 시야 (mm), pixel_um = 시료 픽셀 크기 (µm), total_length_mm = 광학계 총 길이 (mm),
  magnification = 배율, total_time_h = 측정 시간 (시간)
weights 항목 (0~10): signal = 신호, field = 시야, resolution = 해상도, uniformity = 균일도, time = 측정 시간
  중요하다고 한 항목은 크게(예: 3), 안 봐도 된다고 한 항목은 0. 말하지 않은 항목은 넣지 않는다.
규칙: 조건의 숫자는 사용자가 말한 값만 쓴다 (단위 환산만 허용). 말하지 않은 조건은 넣지 않는다."""

# 수정 요청 항목 → 사용자가 말한 숫자에 곱해도 되는 값 (단위 환산). 신호는 단위가 없어 목표값을 받지 않는다
GOAL_FACTORS = {
    "field_mm": (1.0, 10.0, 0.001), "pixel_um": (1.0, 1000.0), "magnification": (1.0,),
    "total_length_mm": (1.0, 10.0, 1000.0), "line_width_um": (1.0, 1000.0),
    "line_length_mm": (1.0, 10.0, 0.001), "signal": (),
}
GOAL_MODES = ("target", "increase", "decrease")

GOAL_SYSTEM = """사용자가 말로 한 광학계 수정 요청을 JSON으로 바꿔라. JSON만 출력한다.
형식: {"metric": "항목", "mode": "target" 또는 "increase" 또는 "decrease", "value": 숫자 또는 null}
metric (단위 고정): field_mm = 시야 (mm), pixel_um = 시료 픽셀 크기 (µm), magnification = 배율,
  total_length_mm = 광학계 총 길이 (mm), line_width_um = 조명 라인 폭 (µm), line_length_mm = 조명 라인 길이 (mm),
  signal = 신호
mode: 값을 정해 말했으면 target (value = 그 값). 더 크게·넓게·길게·굵게는 increase,
  더 작게·좁게·짧게·가늘게는 decrease (value = null)
규칙: value는 사용자가 말한 숫자만 쓴다 (단위 환산만 허용). 요청이 여러 개면 첫 번째만 바꾼다."""

EXPLAIN_SYSTEM = """너는 광학계 조합 탐색 결과를 설명하는 조수다.
숫자는 아래 '계산 결과'에 적힌 것만 그대로 옮겨 쓴다. 새로 계산하거나 반올림하거나 단위를 바꾸지 않는다.
계산 결과에 없는 숫자는 쓰지 않는다. 한국어로 3~4문장, 목록이나 마크다운 없이 쓴다."""


class LLMError(Exception):
    """서버 연결 실패, 답 형식 오류 등 LLM 쪽 문제"""


# ---------- 설정 ----------
def load_settings(path) -> dict:
    """settings.json에서 서버 주소와 모델을 읽는다. 파일이 없거나 읽지 못하면 기본값."""
    out = dict(DEFAULT_SETTINGS)
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    if isinstance(data, dict):
        for key in out:
            if isinstance(data.get(key), str) and data[key].strip():
                out[key] = data[key].strip()
    return out


def save_settings(path, settings: dict):
    """서버 주소와 모델을 settings.json에 저장. 파일에 다른 항목이 있으면 그대로 둔다."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data.update({key: settings[key] for key in DEFAULT_SETTINGS})
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# ---------- Ollama ----------
class OllamaClient:
    def __init__(self, url: str, model: str, timeout_s: float = 120.0, check_timeout_s: float = 1.5):
        self.url = url
        self.model = model
        self.timeout_s = timeout_s                # 답을 기다리는 시간
        self.check_timeout_s = check_timeout_s    # 서버가 있는지 볼 때는 짧게
        # 로컬 서버라 시스템 프록시 설정을 거치지 않게 한다
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request(self, path: str, payload: dict | None, timeout: float) -> dict:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        try:
            req = urllib.request.Request(self.url.rstrip("/") + path, data=data,
                                         headers={"Content-Type": "application/json"})
            with self._opener.open(req, timeout=timeout) as resp:
                out = json.loads(resp.read().decode("utf-8"))
        except (OSError, ValueError) as e:        # 연결 거부·시간 초과(OSError), 주소 오류·JSON 아님(ValueError)
            raise LLMError(f"Ollama 요청 실패 ({self.url}): {e}") from None
        if not isinstance(out, dict):
            raise LLMError("Ollama 답 형식이 다릅니다")
        return out

    def check(self) -> tuple:
        """서버와 모델이 있는지. 반환 (쓸 수 있는지, 화면에 보일 글)"""
        try:
            data = self._request("/api/tags", None, self.check_timeout_s)
        except LLMError:
            return False, f"Ollama 서버에 연결되지 않습니다 ({self.url}). LLM 기능만 꺼 둡니다"
        names = [m.get("name", "") for m in data.get("models", []) if isinstance(m, dict)]
        if self.model in names or self.model + ":latest" in names:
            return True, f"Ollama 연결됨, 모델 {self.model}"
        return False, f"Ollama 서버는 있지만 모델 {self.model}이 없습니다 (ollama pull {self.model})"

    def chat(self, system: str, user: str, json_mode: bool = False, max_tokens: int = 400) -> str:
        payload = {"model": self.model, "stream": False, "think": False,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                   "options": {"temperature": 0, "num_predict": max_tokens}}
        if json_mode:
            payload["format"] = "json"
        data = self._request("/api/chat", payload, self.timeout_s)
        if data.get("error"):
            raise LLMError(f"Ollama 오류: {data['error']}")
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise LLMError("Ollama 답이 비어 있습니다")
        return content.strip()


# ---------- 숫자 대조 ----------
def numbers_in(text: str) -> list:
    """글 안의 숫자를 적힌 글자 그대로 뽑는다. 예) "시야 6.65 mm, F/1.80" → ["6.65", "1.80"]"""
    return _NUMBER.findall(text)


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))


def _is_number(v) -> bool:
    # bool은 int의 한 종류라 따로 뺀다 (True가 1로 통과하지 않게)
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_conditions(data, user_text: str) -> tuple:
    """LLM이 준 JSON을 검사한다. 반환 (조건, 가중치, 버린 것 메모 목록)
    조건 {항목: {"min": 값, "max": 값}} (단위는 항목 이름대로, 측정 시간은 시간), 가중치 {항목: 0~10}.
    조건 값은 user_text에 있는 숫자 × 허용 환산 배수와 같을 때만 받는다."""
    if not isinstance(data, dict):
        raise LLMError("LLM 답이 JSON 객체가 아닙니다")
    said = [float(n) for n in numbers_in(user_text)]
    constraints, weights, notes = {}, {}, []
    raw_c = data.get("constraints") or {}
    raw_w = data.get("weights") or {}
    if not isinstance(raw_c, dict) or not isinstance(raw_w, dict):
        raise LLMError("LLM 답의 constraints/weights 형식이 다릅니다")
    for key, rng in raw_c.items():
        if key not in CONSTRAINT_FACTORS or not isinstance(rng, dict):
            notes.append(f"모르는 조건 {key} 버림")
            continue
        kept = {}
        for name in ("min", "max"):
            v = rng.get(name)
            if v is None:
                continue
            if not _is_number(v) or v <= 0:
                notes.append(f"{key} {name} 값이 숫자가 아니라 버림")
            elif not any(_same(v, n * f) for n in said for f in CONSTRAINT_FACTORS[key]):
                notes.append(f"{key} {name} = {v:g}은 말에 없는 숫자라 버림")
            else:
                kept[name] = float(v)
        if "min" in kept and "max" in kept and kept["min"] > kept["max"]:
            notes.append(f"{key} 최소가 최대보다 커서 버림")
            kept = {}
        if kept:
            constraints[key] = kept
    for key, v in raw_w.items():
        if key not in WEIGHT_KEYS:
            notes.append(f"모르는 가중치 {key} 버림")
        elif not _is_number(v) or not 0 <= v <= WEIGHT_MAX:
            notes.append(f"가중치 {key} 값이 0~{WEIGHT_MAX:g} 숫자가 아니라 버림")
        else:
            weights[key] = float(v)
    return constraints, weights, notes


def parse_conditions(client, user_text: str) -> tuple:
    """말로 한 조건 → (조건, 가중치, 메모). LLM 답은 validate_conditions로 걸러서 돌려준다."""
    answer = client.chat(PARSE_SYSTEM, user_text, json_mode=True, max_tokens=300)
    start, end = answer.find("{"), answer.rfind("}")     # 앞뒤에 다른 글이 붙어도 { … } 부분만
    try:
        data = json.loads(answer[start:end + 1])
    except ValueError:
        raise LLMError("LLM 답을 JSON으로 읽지 못했습니다") from None
    return validate_conditions(data, user_text)


def validate_goal(data, user_text: str) -> dict:
    """LLM이 준 수정 요청 JSON을 검사한다. 반환 {"metric", "mode", "value"} (target이 아니면 value = None).
    목표값은 user_text에 있는 숫자 × 허용 환산 배수와 같을 때만 받는다. 아니면 LLMError."""
    if not isinstance(data, dict):
        raise LLMError("LLM 답이 JSON 객체가 아닙니다")
    metric, mode, value = data.get("metric"), data.get("mode"), data.get("value")
    if metric not in GOAL_FACTORS:
        raise LLMError(f"바꿀 항목을 알아듣지 못했습니다 ({metric})")
    if mode not in GOAL_MODES:
        raise LLMError(f"바꿀 방향을 알아듣지 못했습니다 ({mode})")
    if mode != "target":
        return {"metric": metric, "mode": mode, "value": None}
    said = [float(n) for n in numbers_in(user_text)]
    if not _is_number(value) or value <= 0:
        raise LLMError("목표 값이 숫자가 아닙니다")
    if not any(_same(value, n * f) for n in said for f in GOAL_FACTORS[metric]):
        raise LLMError(f"목표 값 {value:g}은 말에 없는 숫자라 버렸습니다")
    return {"metric": metric, "mode": mode, "value": float(value)}


def parse_goal(client, user_text: str) -> dict:
    """말로 한 수정 요청 → {"metric", "mode", "value"}. LLM 답은 validate_goal로 걸러서 돌려준다.
    수정안의 숫자는 이 목표를 받아 코드(optics.edit.propose_changes)가 계산한다."""
    answer = client.chat(GOAL_SYSTEM, user_text, json_mode=True, max_tokens=100)
    start, end = answer.find("{"), answer.rfind("}")     # 앞뒤에 다른 글이 붙어도 { … } 부분만
    try:
        data = json.loads(answer[start:end + 1])
    except ValueError:
        raise LLMError("LLM 답을 JSON으로 읽지 못했습니다") from None
    return validate_goal(data, user_text)


def search_facts(search: dict, conditions_text: str = "") -> str:
    """조합 탐색 결과(상위 줄) → LLM에 넘길 '계산 결과' 글. 화면의 표와 같은 글자를 쓴다."""
    rows = tables.search_rows(search["top"])
    c = search["counts"]
    lines = [f"조합 탐색: 수집 렌즈 4장(4f 간격) × 익스팬더 배율. 조건을 통과한 {c['passed']}줄 중 "
             f"상위 {len(rows)}줄. 점수는 항목별로 가장 좋은 조합 대비 비율의 가중 평균(최고 1)."]
    if conditions_text:
        lines.append(conditions_text)
    for row in rows:
        lines.append(" | ".join(f"{h}: {v}" for h, v in zip(tables.SEARCH_HEADERS, row) if v != ""))
    return "\n".join(lines)


def invented_numbers(text: str, facts: str) -> list:
    """text의 숫자 중 facts에 없는 것 (적힌 글자 그대로). 비어 있으면 통과."""
    known = [float(n) for n in numbers_in(facts)]
    return [n for n in numbers_in(text) if not any(_same(float(n), k) for k in known)]


def explain_recommendation(client, facts: str, rank: int) -> tuple:
    """rank위 조합의 추천 이유를 LLM에 묻는다. 반환 (글, 계산 결과에 없는 숫자 목록).
    목록이 비어 있지 않으면 그 글은 쓰면 안 된다."""
    user = (f"계산 결과:\n{facts}\n\n{rank}위 조합이 왜 이 순위인지, 다른 줄과 비교해 장점과 단점을 설명해라.")
    text = client.chat(EXPLAIN_SYSTEM, user, max_tokens=400)
    return text, invented_numbers(text, facts)
