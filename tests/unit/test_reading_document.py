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
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from google.genai import types
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.fast_api_app import app
from app.tools import document_tools, reading_document


def _pdf_with_text_and_blank_page() -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 14 Tf 50 250 Td (First page) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    writer.add_blank_page(width=300, height=300)
    result = io.BytesIO()
    writer.write(result)
    return result.getvalue()


@pytest.mark.asyncio
async def test_pdf_extracts_text_and_transcribes_scanned_pages_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ocr = AsyncMock(return_value="Second page")
    monkeypatch.setattr(reading_document, "_transcribe", ocr)
    document = document_tools.parse_document(
        "document.pdf", _pdf_with_text_and_blank_page()
    )
    result = await reading_document.extract_for_reading(document)
    assert result.text == "First page\n\nSecond page"
    assert "Gemini" in result.warning
    assert ocr.await_count == 1
    assert ocr.await_args.args[1] == "application/pdf"


@pytest.mark.asyncio
async def test_image_transcription_and_empty_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ocr = AsyncMock(return_value="An image caption")
    monkeypatch.setattr(reading_document, "_transcribe", ocr)
    document = document_tools.parse_document(
        "image.png", b"\x89PNG\r\n\x1a\nplaceholder"
    )
    result = await reading_document.extract_for_reading(document)
    assert result.text == "An image caption"
    assert "may make mistakes" in result.warning
    ocr.assert_awaited_once_with(document.data, "image/png")
    ocr.return_value = ""
    with pytest.raises(document_tools.DocumentError, match="No readable text"):
        await reading_document.extract_for_reading(document)


@pytest.mark.asyncio
async def test_large_text_is_rejected_without_truncating() -> None:
    document = document_tools.parse_document(
        "long.txt", b"a" * (reading_document.MAX_READING_CHARACTERS + 1)
    )
    with pytest.raises(document_tools.DocumentError, match="too long"):
        await reading_document.extract_for_reading(document)


@pytest.mark.asyncio
async def test_incomplete_ocr_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = SimpleNamespace(
        candidates=[
            SimpleNamespace(finish_reason=types.FinishReason.MAX_TOKENS)
        ],
        text="Incomplete transcription",
    )
    generate = AsyncMock(return_value=response)
    client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    )
    monkeypatch.setattr(
        reading_document,
        "Gemini",
        lambda **kwargs: SimpleNamespace(model="test", api_client=client),
    )
    monkeypatch.setattr(reading_document, "grounding_model", lambda: "test")
    with pytest.raises(reading_document.ReadingServiceError, match="complete"):
        await reading_document._transcribe(b"image", "image/png")


@pytest.mark.asyncio
async def test_scanned_page_limit_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(reading_document, "MAX_OCR_PAGES", 1)
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.add_blank_page(width=100, height=100)
    output = io.BytesIO()
    writer.write(output)
    document = document_tools.parse_document("scanned.pdf", output.getvalue())
    with pytest.raises(document_tools.DocumentError, match="scanned pages"):
        await reading_document.extract_for_reading(document)


def test_document_reader_requires_matching_browser_and_honors_removal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents

    service = SimpleNamespace(
        get_session=AsyncMock(return_value=SimpleNamespace())
    )
    monkeypatch.setattr(documents, "get_session_service", lambda: service)
    browser, other, session = str(uuid4()), str(uuid4()), str(uuid4())
    with TestClient(app) as client:
        upload = client.post(
            "/api/v1/document",
            params={
                "browser_id": browser,
                "session_id": session,
                "filename": "notes.txt",
            },
            headers={"content-type": "application/octet-stream"},
            content=b"First paragraph.\n\nSecond paragraph.",
        )
        assert upload.status_code == 200
        assert (
            client.post(
                "/api/v1/document/reading", json={"browser_id": other}
            ).status_code
            == 404
        )
        result = client.post(
            "/api/v1/document/reading", json={"browser_id": browser}
        )
        assert result.status_code == 200
        assert result.headers["cache-control"] == "no-store"
        assert result.json()["text"] == "First paragraph.\n\nSecond paragraph."
        assert (
            client.request(
                "DELETE", "/api/v1/document", json={"browser_id": browser}
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/v1/document/reading", json={"browser_id": browser}
            ).status_code
            == 404
        )
