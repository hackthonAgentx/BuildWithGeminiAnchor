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

"""List and download files created during the local voice session."""

from urllib.parse import quote

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from app.api.documents import _check_session, _local_only
from app.auth.identity import acting_user_id
from app.tools.generated_files import (
    file_for_session,
    files_for_session,
    update_word_draft,
    word_draft,
)

router = APIRouter()


class WordDraft(BaseModel):
    session_id: str
    title: str
    content: str


@router.get("/generated-files/{file_id}/draft")
async def get_word_draft(
    file_id: str, session_id: str, response: Response
) -> dict[str, str]:
    _local_only()
    user_id = acting_user_id()
    await _check_session(user_id, session_id)
    file = file_for_session(file_id, user_id, session_id)
    if file is None:
        raise HTTPException(
            status_code=404, detail="File not found or expired."
        )
    try:
        title, content = word_draft(file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    response.headers["Cache-Control"] = "no-store"
    return {"title": title, "content": content}


@router.put("/generated-files/{file_id}/draft")
async def save_word_draft(file_id: str, draft: WordDraft) -> dict[str, bool]:
    _local_only()
    user_id = acting_user_id()
    await _check_session(user_id, draft.session_id)
    file = file_for_session(file_id, user_id, draft.session_id)
    if file is None:
        raise HTTPException(
            status_code=404, detail="File not found or expired."
        )
    try:
        update_word_draft(file, draft.title, draft.content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"saved": True}


@router.get("/generated-files")
async def list_generated_files(session_id: str) -> list[dict[str, str]]:
    _local_only()
    user_id = acting_user_id()
    await _check_session(user_id, session_id)
    return [
        {"id": file.id, "name": file.name}
        for file in files_for_session(user_id, session_id)
    ]


@router.get("/generated-files/{file_id}")
async def download_generated_file(file_id: str, session_id: str) -> Response:
    _local_only()
    user_id = acting_user_id()
    await _check_session(user_id, session_id)
    file = file_for_session(file_id, user_id, session_id)
    if file is None:
        raise HTTPException(
            status_code=404, detail="File not found or expired."
        )
    return Response(
        content=file.data,
        media_type=file.mime_type,
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(file.name)}",
            "Cache-Control": "no-store",
        },
    )
