from fastapi.testclient import TestClient

from app import main

client = TestClient(main.app)

HEADERS = {"X-API-Key": "test-key"}
AUDIO = ("hello.wav", b"fake-audio-bytes", "audio/wav")
FAKE_RESULT = {"text": "Hello Teralink", "language": "en", "duration_seconds": 1.5}


def test_health_is_public():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_stt_requires_api_key():
    response = client.post("/stt", files={"file": AUDIO})
    assert response.status_code == 401


def test_stt_rejects_wrong_api_key():
    response = client.post("/stt", files={"file": AUDIO}, headers={"X-API-Key": "wrong"})
    assert response.status_code == 401


def test_stt_returns_transcript(monkeypatch):
    monkeypatch.setattr(main, "transcribe_audio", lambda data: FAKE_RESULT)
    response = client.post("/stt", files={"file": AUDIO}, headers=HEADERS)
    assert response.status_code == 200
    assert response.json() == FAKE_RESULT


def test_stt_rejects_unsupported_format():
    response = client.post(
        "/stt", files={"file": ("notes.txt", b"text", "text/plain")}, headers=HEADERS
    )
    assert response.status_code == 422


def test_stt_rejects_empty_file():
    response = client.post(
        "/stt", files={"file": ("empty.wav", b"", "audio/wav")}, headers=HEADERS
    )
    assert response.status_code == 422


def test_stt_returns_500_when_model_fails(monkeypatch):
    def fail(data):
        raise RuntimeError("model crashed")

    monkeypatch.setattr(main, "transcribe_audio", fail)
    response = client.post("/stt", files={"file": AUDIO}, headers=HEADERS)
    assert response.status_code == 500