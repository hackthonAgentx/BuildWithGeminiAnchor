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
from docx import Document
from fastapi.testclient import TestClient

from app.fast_api_app import app
from app.tools import document_tools as docs


def test_word_text_and_table_are_extracted() -> None:
    word = Document()
    word.add_paragraph("Project notes")
    table = word.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Cost"
    table.cell(0, 1).text = "12 dollars"
    stream = io.BytesIO()
    word.save(stream)

    document = docs.parse_document("notes.docx", stream.getvalue())

    assert document.mime_type == "text/plain"
    assert "Project notes" in document.data.decode()
    assert "Cost\t12 dollars" in document.data.decode()


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("bad.pdf", b"not a pdf"),
        ("bad.png", b"not an image"),
        ("bad.docx", b"not a word document"),
        ("bad.txt", b"\xff"),
        ("bad.exe", b"content"),
    ],
)
def test_invalid_files_are_rejected(name: str, data: bytes) -> None:
    with pytest.raises(docs.DocumentError):
        docs.parse_document(name, data)


@pytest.mark.asyncio
async def test_documents_are_scoped_and_expire() -> None:
    document = docs.parse_document("notes.txt", b"Private text")
    docs.store("alice", "browser-a", document)
    docs.bind("alice", "session-a", "browser-a")
    try:
        assert docs.document_for_session("alice", "session-a") == document
        assert docs.document_for_session("bob", "session-a") is None
        assert docs.document_for_session("alice", "session-b") is None
        docs._expire(("alice", "browser-a"))
        assert docs.document_for_session("alice", "session-a") is None
    finally:
        docs.clear("alice", "browser-a")


def test_upload_rejects_an_invalid_session_and_can_be_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents

    session_id = str(uuid4())

    async def get_session(*, app_name: str, user_id: str, session_id: str):
        if app_name == "app" and user_id == "local" and session_id == valid_id:
            return SimpleNamespace(id=valid_id)
        return None

    valid_id = session_id
    service = SimpleNamespace(get_session=AsyncMock(side_effect=get_session))
    monkeypatch.setattr(documents, "get_session_service", lambda: service)
    browser = str(uuid4())
    with TestClient(app) as client:
        params = {
            "browser_id": browser,
            "session_id": "missing",
            "filename": "notes.txt",
        }
        headers = {"content-type": "application/octet-stream"}
        response = client.post(
            "/api/v1/document", params=params, content=b"hello", headers=headers
        )
        assert response.status_code == 404

        params["session_id"] = session_id
        response = client.post(
            "/api/v1/document", params=params, content=b"hello", headers=headers
        )
        assert response.status_code == 200, response.text
        assert docs.document_for_session("local", session_id) is not None
        response = client.request(
            "DELETE",
            "/api/v1/document",
            content=f'{{"browser_id":"{browser}"}}',
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 200
        assert docs.document_for_session("local", session_id) is None


def test_upload_without_live_session_can_be_read_and_bound_later(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents

    session_id, browser = str(uuid4()), str(uuid4())
    service = SimpleNamespace(
        get_session=AsyncMock(return_value=SimpleNamespace(id=session_id))
    )
    monkeypatch.setattr(documents, "get_session_service", lambda: service)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/document",
            params={"browser_id": browser, "filename": "notes.txt"},
            content=b"First paragraph.\n\nSecond paragraph.",
            headers={"content-type": "application/octet-stream"},
        )
        assert response.status_code == 200
        service.get_session.assert_not_awaited()
        assert docs.document_for_session("local", session_id) is None

        reading = client.post(
            "/api/v1/document/reading", json={"browser_id": browser}
        )
        assert reading.status_code == 200
        assert reading.json()["text"] == "First paragraph.\n\nSecond paragraph."

        lease = client.post(
            "/api/v1/document/lease",
            json={"browser_id": browser, "session_id": session_id},
        )
        assert lease.status_code == 200
        assert docs.document_for_session("local", session_id) is not None
        assert (
            client.request(
                "DELETE", "/api/v1/document", json={"browser_id": browser}
            ).status_code
            == 200
        )
