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

"""Temporary downloadable files created by the voice agent."""

from __future__ import annotations

import io
import re
import secrets
import time
from dataclasses import dataclass, replace

from docx import Document
from google.adk.tools import ToolContext
from openpyxl import Workbook

from app.auth.identity import acting_user_id
from app.auth.providers import is_remote_deployment

_TTL_SECONDS = 3600
_MAX_FILES = 50
_MAX_TEXT = 100_000
_files: dict[str, GeneratedFile] = {}
_WORD_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)


@dataclass(frozen=True)
class GeneratedFile:
    id: str
    user_id: str
    session_id: str
    name: str
    mime_type: str
    data: bytes
    expires_at: float


def _prune() -> None:
    now = time.monotonic()
    for key in [key for key, file in _files.items() if file.expires_at <= now]:
        del _files[key]


def files_for_session(user_id: str, session_id: str) -> list[GeneratedFile]:
    _prune()
    return [
        file
        for file in _files.values()
        if file.user_id == user_id and file.session_id == session_id
    ]


def discard_for_session(user_id: str, session_id: str) -> None:
    for file in files_for_session(user_id, session_id):
        del _files[file.id]


def file_for_session(
    file_id: str, user_id: str, session_id: str
) -> GeneratedFile | None:
    _prune()
    file = _files.get(file_id)
    if file and file.user_id == user_id and file.session_id == session_id:
        return file
    return None


def _save(
    title: str, extension: str, mime_type: str, data: bytes, session_id: str
) -> str:
    _prune()
    if len(_files) >= _MAX_FILES:
        return "File capacity is full. Please try again later."
    name = re.sub(r"[^\w .-]", "_", title, flags=re.UNICODE).strip(" .")
    name = (name[:80].strip(" .") or "ANCHOR document") + extension
    file = GeneratedFile(
        id=secrets.token_urlsafe(24),
        user_id=acting_user_id(),
        session_id=session_id,
        name=name,
        mime_type=mime_type,
        data=data,
        expires_at=time.monotonic() + _TTL_SECONDS,
    )
    _files[file.id] = file
    return f"Created {name}. The download is available on screen for one hour."


async def create_word_document(
    title: str, content: str, tool_context: ToolContext
) -> str:
    """Create a downloadable Word document from the requested text.

    Args:
        title: Short document title.
        content: Complete document text, with blank lines between paragraphs.
    """
    if is_remote_deployment():
        return "File creation is currently available only in the local trial."
    if not content.strip() or len(content) > _MAX_TEXT:
        return "Provide document text of up to 100,000 characters."
    data = _word_bytes(title, content)
    return _save(
        title,
        ".docx",
        _WORD_MIME,
        data,
        tool_context.session.id,
    )


def _word_bytes(title: str, content: str) -> bytes:
    document = Document()
    document.add_heading(title[:200], level=1)
    for paragraph in content.split("\n\n"):
        document.add_paragraph(paragraph)
    output = io.BytesIO()
    document.save(output)
    return output.getvalue()


def word_draft(file: GeneratedFile) -> tuple[str, str]:
    if file.mime_type != _WORD_MIME:
        raise ValueError("Only generated Word documents can be edited.")
    document = Document(io.BytesIO(file.data))
    paragraphs = [paragraph.text for paragraph in document.paragraphs]
    return (paragraphs[0] if paragraphs else "", "\n\n".join(paragraphs[1:]))


def update_word_draft(file: GeneratedFile, title: str, content: str) -> None:
    if file.mime_type != _WORD_MIME:
        raise ValueError("Only generated Word documents can be edited.")
    if (
        not title.strip()
        or len(title) > 200
        or not content.strip()
        or len(content) > _MAX_TEXT
    ):
        raise ValueError(
            "Provide a title up to 200 characters and text up to 100,000 characters."
        )
    _files[file.id] = replace(file, data=_word_bytes(title, content))


async def create_excel_document(
    title: str, rows: list[list[str]], tool_context: ToolContext
) -> str:
    """Create a downloadable Excel workbook from rows of text.

    Args:
        title: Short workbook title.
        rows: Rows of cell text, including a header row when appropriate.
    """
    if is_remote_deployment():
        return "File creation is currently available only in the local trial."
    if (
        not rows
        or len(rows) > 1000
        or any(len(row) > 50 for row in rows)
        or sum(len(value) for row in rows for value in row) > _MAX_TEXT
    ):
        return "Provide up to 1,000 rows, 50 columns, and 100,000 characters."
    workbook = Workbook()
    sheet = workbook.active
    if sheet is None:
        raise RuntimeError("The Excel workbook has no worksheet.")
    for row in rows:
        sheet.append(row)
        for cell in sheet[sheet.max_row]:
            cell.data_type = "s"
    output = io.BytesIO()
    workbook.save(output)
    return _save(
        title,
        ".xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        output.getvalue(),
        tool_context.session.id,
    )
