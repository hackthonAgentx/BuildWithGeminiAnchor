# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import io
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from google.adk.live import AudioChunk
from google.genai import types

from app.api import reading
from app.fast_api_app import app


@pytest.mark.asyncio
async def test_synthesis_produces_playable_pcm_wave(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []

    class FakeTTS:
        def __init__(self, **kwargs):
            pass

        async def __call__(self, source, *, cancel):
            async for text in source:
                seen.append(text)
            yield AudioChunk(
                blob=types.Blob(data=b"\x00\x00\x01\x00", mime_type="audio/pcm")
            )

    monkeypatch.setattr(reading, "GeminiTTS", FakeTTS)
    monkeypatch.setattr(reading, "cascade_tts_model", lambda: "test-model")
    result = await reading._synthesize("Hello.")
    assert seen == ["Hello."]
    with wave.open(io.BytesIO(result), "rb") as wav:
        assert wav.getframerate() == 24000
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.readframes(2) == b"\x00\x00\x01\x00"


def test_speech_endpoint_validates_and_does_not_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synth = AsyncMock(return_value=b"wave-data")
    monkeypatch.setattr(reading, "_synthesize", synth)
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/v1/reading/speech", json={"text": " "}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/reading/speech", json={"text": "a" * 501}
            ).status_code
            == 422
        )
        response = client.post(
            "/api/v1/reading/speech", json={"text": "Hello."}
        )
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.content == b"wave-data"
    synth.assert_awaited_once_with("Hello.")


def test_voice_preview_uses_the_requested_voice_and_rejects_unknown_voices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synth = AsyncMock(return_value=b"wave-data")
    monkeypatch.setattr(reading, "_synthesize", synth)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/voice/preview", json={"voice_name": "Kore"}
        )
        invalid = client.post(
            "/api/v1/voice/preview", json={"voice_name": "unknown"}
        )
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.content == b"wave-data"
    synth.assert_awaited_once_with(
        "Hello, I am ANCHOR. We can take this one step at a time.",
        voice_name="Kore",
    )
    assert invalid.status_code == 422


def test_voice_preview_reports_synthesis_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        reading, "_synthesize", AsyncMock(side_effect=ValueError("No audio"))
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/voice/preview", json={"voice_name": "Kore"}
        )
    assert response.status_code == 502


def test_definition_endpoint_rejects_phrases_and_handles_empty_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generate = AsyncMock(return_value=SimpleNamespace(text="A clear meaning."))
    client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    )
    monkeypatch.setattr(
        reading,
        "Gemini",
        lambda **kwargs: SimpleNamespace(model="test", api_client=client),
    )
    monkeypatch.setattr(reading, "grounding_model", lambda: "test")
    with TestClient(app) as http:
        assert (
            http.post(
                "/api/v1/reading/define", json={"word": "two words"}
            ).status_code
            == 422
        )
        response = http.post("/api/v1/reading/define", json={"word": "clear"})
        assert response.json() == {"definition": "A clear meaning."}
        assert response.headers["cache-control"] == "no-store"
        generate.return_value = SimpleNamespace(text=None)
        assert (
            http.post(
                "/api/v1/reading/define", json={"word": "unknown"}
            ).status_code
            == 502
        )


def test_speech_error_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        reading, "_synthesize", AsyncMock(side_effect=ValueError("No audio"))
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/reading/speech", json={"text": "Hello."}
        )
    assert response.status_code == 502
    assert "could not read" in response.json()["detail"]


def test_reading_endpoints_are_not_enabled_for_remote_deployments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents

    monkeypatch.setattr(documents, "is_remote_deployment", lambda: True)
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/v1/reading/speech", json={"text": "Hello"}
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/v1/reading/define", json={"word": "hello"}
            ).status_code
            == 404
        )
