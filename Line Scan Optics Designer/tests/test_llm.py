"""LLM(선택 기능) 테스트: 설정, 숫자 대조, Ollama 호출. 진짜 Ollama 서버는 쓰지 않는다.
(이 컴퓨터 안에 가짜 서버를 잠깐 띄우거나, 가짜 client를 넣는다)"""
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app import llm
from app.main_window import CATALOG_PATH, PROFILE_DIR
from optics import load_catalog, load_profile, search_combinations


class FakeClient:
    """chat()이 정해 둔 글을 돌려주는 가짜. 받은 질문은 calls에 남긴다"""
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def chat(self, system, user, json_mode=False, max_tokens=400):
        self.calls.append((system, user, json_mode))
        return self.answer


# ---------- 설정 ----------
def test_settings_default_and_roundtrip(tmp_path):
    path = tmp_path / "settings.json"
    assert llm.load_settings(path) == {"ollama_url": "http://localhost:11434", "ollama_model": "gemma4:12b"}
    path.write_text('{"other": 1, "ollama_model": "  "}', encoding="utf-8")
    assert llm.load_settings(path)["ollama_model"] == "gemma4:12b"          # 빈 값은 기본값
    llm.save_settings(path, {"ollama_url": "http://127.0.0.1:1234", "ollama_model": "m:1"})
    assert llm.load_settings(path) == {"ollama_url": "http://127.0.0.1:1234", "ollama_model": "m:1"}
    assert json.loads(path.read_text(encoding="utf-8"))["other"] == 1        # 다른 항목은 그대로
    path.write_text("깨진 파일", encoding="utf-8")
    assert llm.load_settings(path)["ollama_url"] == "http://localhost:11434"


# ---------- 조건 변환 검증 ----------
def test_conditions_keep_only_numbers_the_user_said():
    text = "시야 9 mm 이상, 총 길이 90 cm 이하, 30분 안에 끝나게. 신호가 제일 중요"
    data = {"constraints": {"field_mm": {"min": 9, "max": None},
                            "total_length_mm": {"max": 900},          # 90 cm → 900 mm (환산 허용)
                            "total_time_h": {"max": 0.5},             # 30분 → 0.5 h
                            "pixel_um": {"max": 50}},                 # 말에 없는 숫자
            "weights": {"signal": 3, "field": 1}}
    constraints, weights, notes = llm.validate_conditions(data, text)
    assert constraints == {"field_mm": {"min": 9.0}, "total_length_mm": {"max": 900.0},
                           "total_time_h": {"max": 0.5}}
    assert weights == {"signal": 3.0, "field": 1.0}
    assert len(notes) == 1 and "pixel_um" in notes[0] and "말에 없는 숫자" in notes[0]


def test_conditions_reject_changed_number():
    # 사용자는 9라고 했는데 LLM이 10으로 바꾼 경우
    constraints, _, notes = llm.validate_conditions({"constraints": {"field_mm": {"min": 10}}}, "시야 9 mm 이상")
    assert constraints == {} and "말에 없는 숫자" in notes[0]


def test_conditions_reject_bad_keys_and_values():
    data = {"constraints": {"na": {"min": 5}, "magnification": {"min": "2"}, "field_mm": {"min": 9, "max": 5},
                            "pixel_um": {"max": True}},
            "weights": {"speed": 2, "signal": 11, "time": -1, "field": "3", "resolution": 0}}
    constraints, weights, notes = llm.validate_conditions(data, "2 5 9 11 1 3")
    assert constraints == {} and weights == {"resolution": 0.0}
    assert len(notes) == 8
    with pytest.raises(llm.LLMError):
        llm.validate_conditions([1, 2], "1 2")
    with pytest.raises(llm.LLMError):
        llm.validate_conditions({"constraints": [9]}, "9")


def test_parse_conditions_reads_json_inside_text():
    client = FakeClient('```json\n{"constraints": {"field_mm": {"min": 9}}, "weights": {"field": 2}}\n```')
    constraints, weights, notes = llm.parse_conditions(client, "시야 9 mm 이상, 시야 중요")
    assert constraints == {"field_mm": {"min": 9.0}} and weights == {"field": 2.0} and notes == []
    assert client.calls[0][2] is True                       # JSON 모드로 불렀는지
    with pytest.raises(llm.LLMError):
        llm.parse_conditions(FakeClient("JSON이 아닌 답"), "시야 9 mm 이상")


# ---------- 추천 이유 검증 ----------
@pytest.fixture(scope="module")
def search():
    catalog = load_catalog(CATALOG_PATH)
    profile = load_profile(PROFILE_DIR / "system1_532_kymera193i_ixon888.json", catalog)
    return search_combinations(profile, catalog, top_n=3)


def test_facts_use_table_text(search):
    facts = llm.search_facts(search, "적용한 조건: 없음")
    top = search["top"][0]
    assert f"시야 (mm): {top['field_mm']:.2f}" in facts
    assert f"점수: {top['score']:.3f}" in facts
    assert top["summary"] in facts and "적용한 조건: 없음" in facts
    assert facts.count("순위: ") == 3


def test_explanation_numbers_must_come_from_facts(search):
    facts = llm.search_facts(search)
    top = search["top"][0]
    good = f"1위 조합은 시야가 {top['field_mm']:.2f} mm이고 점수가 {top['score']:.3f}로 가장 높습니다."
    text, invented = llm.explain_recommendation(FakeClient(good), facts, 1)
    assert text == good and invented == []
    # 계산 결과에 없는 숫자(지어낸 값, 반올림한 값)가 있으면 걸린다
    bad = f"1위 조합은 시야가 {top['field_mm'] + 1.234:.3f} mm로 약 77.7% 더 넓습니다."
    client = FakeClient(bad)
    _, invented = llm.explain_recommendation(client, facts, 1)
    assert invented == [f"{top['field_mm'] + 1.234:.3f}", "77.7"]
    assert facts in client.calls[0][1] and "1위" in client.calls[0][1]


def test_numbers_in():
    assert llm.numbers_in("시야 6.65 mm, F/1.80, AC508-100-A 3×, cm⁻¹") == ["6.65", "1.80", "508", "100", "3"]
    assert llm.invented_numbers("1.8과 6.650", "6.65, 1.80") == []        # 같은 값이면 자릿수 표기는 달라도 됨


# ---------- Ollama 호출 (가짜 서버) ----------
class _Handler(BaseHTTPRequestHandler):
    def _send(self, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"models": [{"name": "gemma4:12b"}, {"name": "other:latest"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(req)
        if req["model"] == "broken":
            self._send({"error": "model not found"})
        else:
            self._send({"message": {"role": "assistant", "content": " 답 "}})

    def log_message(self, *args):      # 테스트 출력에 접속 기록을 찍지 않게
        pass


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)       # 포트 0 = 비어 있는 포트를 알아서 고름
    srv.requests = []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def test_client_check_and_chat(server):
    url = f"http://127.0.0.1:{server.server_port}"
    client = llm.OllamaClient(url, "gemma4:12b", timeout_s=5, check_timeout_s=2)
    assert client.check() == (True, "Ollama 연결됨, 모델 gemma4:12b")
    assert llm.OllamaClient(url, "other").check()[0] is True                 # 이름 뒤 :latest 생략
    ok, text = llm.OllamaClient(url, "없는모델").check()
    assert ok is False and "ollama pull" in text
    assert client.chat("시스템", "질문", json_mode=True) == "답"
    req = server.requests[0]
    assert req["stream"] is False and req["format"] == "json" and req["options"]["temperature"] == 0
    assert [m["role"] for m in req["messages"]] == ["system", "user"]
    with pytest.raises(llm.LLMError):
        llm.OllamaClient(url, "broken", timeout_s=5).chat("s", "u")


def test_client_without_server_reports_unavailable():
    with socket.socket() as s:         # 잠깐 열었다 닫은 포트 = 아무도 듣지 않는 포트
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    client = llm.OllamaClient(f"http://127.0.0.1:{port}", "gemma4:12b", timeout_s=1, check_timeout_s=1)
    ok, text = client.check()
    assert ok is False and "연결되지 않습니다" in text
    with pytest.raises(llm.LLMError):
        client.chat("s", "u")
    assert llm.OllamaClient("주소가 아님", "m", check_timeout_s=1).check()[0] is False


# ---------- 수정 요청 변환 검증 ----------
def test_goal_keeps_only_numbers_the_user_said():
    ok = llm.validate_goal({"metric": "field_mm", "mode": "target", "value": 8}, "시야를 8 mm로")
    assert ok == {"metric": "field_mm", "mode": "target", "value": 8.0}
    cm = llm.validate_goal({"metric": "total_length_mm", "mode": "target", "value": 900}, "총 길이를 90 cm로")
    assert cm["value"] == 900.0                                             # 단위 환산은 허용
    with pytest.raises(llm.LLMError, match="말에 없는 숫자"):
        llm.validate_goal({"metric": "field_mm", "mode": "target", "value": 9}, "시야를 8 mm로")
    with pytest.raises(llm.LLMError):
        llm.validate_goal({"metric": "signal", "mode": "target", "value": 2}, "신호를 2로")   # 신호는 목표값 없음
    with pytest.raises(llm.LLMError):
        llm.validate_goal({"metric": "weight", "mode": "increase"}, "가볍게")
    with pytest.raises(llm.LLMError):
        llm.validate_goal({"metric": "field_mm", "mode": "about", "value": 8}, "시야를 8 mm쯤")
    # 방향만 말한 요청은 LLM이 숫자를 붙여도 버린다
    assert llm.validate_goal({"metric": "line_width_um", "mode": "decrease", "value": 5}, "라인을 더 가늘게") == {
        "metric": "line_width_um", "mode": "decrease", "value": None}


def test_parse_goal_reads_json_from_answer():
    client = FakeClient('답: {"metric": "line_width_um", "mode": "decrease", "value": null}')
    assert llm.parse_goal(client, "라인을 더 가늘게")["mode"] == "decrease"
    assert client.calls[0][2] is True                                       # JSON 형식으로 요청
    with pytest.raises(llm.LLMError):
        llm.parse_goal(FakeClient("모르겠습니다"), "라인을 더 가늘게")
