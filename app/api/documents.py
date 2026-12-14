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

"""Local-trial document upload and browser-session lease."""

from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel

from app.app_utils.services import get_session_service
from app.auth.identity import acting_user_id
from app.auth.providers import is_remote_deployment
from app.tools import document_tools
from app.tools.reading_document import ReadingServiceError, extract_for_reading

router = APIRouter()


class BrowserSession(BaseModel):
    browser_id: UUID
    session_id: str | None = None


def _local_only() -> None:
    if is_remote_deployment():
        raise HTTPException(
            status_code=404,
            detail="Document uploads are only available locally.",
        )


async def _check_session(user_id: str, session_id: str) -> None:
    session = await get_session_service().get_session(
        app_name="app", user_id=user_id, session_id=session_id
    )
    if session is None:
        raise HTTPException(status_code=404, detail="Live session not found.")


@router.post("/document/lease")
async def lease_document(req: BrowserSession) -> dict[str, str | None]:
    _local_only()
    user_id = acting_user_id()
    browser_id = str(req.browser_id)
    document = document_tools.touch(user_id, browser_id)
    if document and req.session_id:
        await _check_session(user_id, req.session_id)
        document_tools.bind(user_id, req.session_id, browser_id)
    return {"name": document.name if document else None}


@router.post("/document")
async def upload_document(
    request: Request,
    browser_id: UUID,
    filename: str = Query(max_length=255),
    session_id: str | None = None,
) -> dict[str, str]:
    _local_only()
    if request.headers.get("content-type") != "application/octet-stream":
        raise HTTPException(
            status_code=415, detail="Invalid upload content type."
        )
    user_id = acting_user_id()
    browser = str(browser_id)
    if session_id is not None:
        await _check_session(user_id, session_id)
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > document_tools.MAX_DOCUMENT_BYTES:
            raise HTTPException(
                status_code=413, detail="Maximum file size is 10 MB."
            )
        data.extend(chunk)
    try:
        document = document_tools.parse_document(filename, bytes(data))
        document_tools.store(user_id, browser, document)
        if session_id is not None:
            document_tools.bind(user_id, session_id, browser)
    except document_tools.DocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"name": document.name}


@router.delete("/document")
async def delete_document(req: BrowserSession) -> dict[str, bool]:
    _local_only()
    document_tools.clear(acting_user_id(), str(req.browser_id))
    return {"ok": True}


@router.post("/document/reading")
async def document_for_reading(
    req: BrowserSession, response: Response
) -> dict[str, str]:
    _local_only()
    user_id = acting_user_id()
    browser_id = str(req.browser_id)
    document = document_tools.touch(user_id, browser_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Upload a document first.")
    try:
        result = await extract_for_reading(document)
    except document_tools.DocumentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ReadingServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if document_tools.touch(user_id, browser_id) is not document:
        raise HTTPException(
            status_code=409, detail="The document changed. Please try again."
        )
    response.headers["Cache-Control"] = "no-store"
    return {
        "name": document.name,
        "text": result.text,
        "warning": result.warning,
    }
