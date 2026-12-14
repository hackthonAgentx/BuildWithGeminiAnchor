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

"""User review and one-time approval for local Google Tasks creation."""

from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from app.api.documents import _check_session, _local_only
from app.app_utils.http_client import default_http_transport
from app.auth.identity import acting_user_id
from app.tools import task_tools
from app.tools.look_tools import LookError
from app.user_settings import load_user_settings, save_user_settings
from workspace_mcp._google import GoogleApi, GoogleApiError

router = APIRouter()


class TaskDecision(BaseModel):
    session_id: str


class CreateTaskDecision(TaskDecision):
    revision: int = Field(ge=0)


class DeletionRequest(TaskDecision):
    list_id: str = Field(min_length=1, max_length=1024)
    task_id: str = Field(min_length=1, max_length=1024)


class FocusTask(BaseModel):
    title: str = Field(min_length=1, max_length=1024)
    list_name: str = Field(max_length=1024)
    next_step: str = Field(max_length=4000)


@router.get("/tasks/list")
async def list_tasks(
    session_id: str, response: Response, page_token: str = ""
) -> dict:
    _local_only()
    user_id = acting_user_id()
    await _check_session(user_id, session_id)
    response.headers["Cache-Control"] = "no-store"
    return await task_tools.list_tasks_for_session(
        user_id, session_id, page_token
    )


@router.get("/tasks/focus")
async def get_focus_task(response: Response) -> dict:
    _local_only()
    response.headers["Cache-Control"] = "no-store"
    settings = await load_user_settings()
    return {"task": settings.get("anchor.focus_task")}


@router.put("/tasks/focus")
async def save_focus_task(task: FocusTask) -> dict[str, bool]:
    _local_only()
    if not task.title.strip():
        raise HTTPException(status_code=400, detail="A task title is required.")
    await save_user_settings({"anchor.focus_task": task.model_dump()})
    return {"saved": True}


@router.delete("/tasks/focus")
async def clear_focus_task() -> dict[str, bool]:
    _local_only()
    await save_user_settings({"anchor.focus_task": None})
    return {"cleared": True}


@router.get("/tasks/pending")
async def list_pending_tasks(
    session_id: str, response: Response
) -> list[dict[str, str | int]]:
    _local_only()
    user_id = acting_user_id()
    await _check_session(user_id, session_id)
    response.headers["Cache-Control"] = "no-store"
    return [
        {
            "id": task.id,
            "title": task.title,
            "notes": task.notes,
            "due_date": task.due_date,
            "revision": task.revision,
        }
        for task in task_tools.pending_for_session(user_id, session_id)
    ]


@router.get("/tasks/deletions")
async def list_pending_deletions(
    session_id: str, response: Response
) -> list[dict[str, str | bool]]:
    _local_only()
    user_id = acting_user_id()
    await _check_session(user_id, session_id)
    response.headers["Cache-Control"] = "no-store"
    return [
        {
            "id": task.id,
            "title": task.title,
            "list_name": task.list_name,
            "list_id": task.list_id,
            "task_id": task.task_id,
            "status": task.status,
            "due": task.due,
            "notes": task.notes,
            "assigned": task.assigned,
        }
        for task in task_tools.pending_deletions_for_session(
            user_id, session_id
        )
    ]


@router.post("/tasks/deletions")
async def prepare_deletion(request: DeletionRequest) -> dict[str, str | bool]:
    _local_only()
    user_id = acting_user_id()
    await _check_session(user_id, request.session_id)
    result = await task_tools.prepare_task_deletion(
        user_id, request.session_id, request.list_id, request.task_id
    )
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    task = next(
        (
            task
            for task in task_tools.pending_deletions_for_session(
                user_id, request.session_id
            )
            if task.id == result["id"]
        ),
        None,
    )
    if task is None:
        raise HTTPException(status_code=404, detail="Task review expired.")
    return {
        "id": task.id,
        "title": task.title,
        "list_name": task.list_name,
        "list_id": task.list_id,
        "task_id": task.task_id,
        "status": task.status,
        "due": task.due,
        "notes": task.notes,
        "assigned": task.assigned,
    }


@router.post("/tasks/deletions/{deletion_id}/confirm")
async def confirm_deletion(
    deletion_id: str, decision: TaskDecision
) -> dict[str, bool]:
    _local_only()
    user_id = acting_user_id()
    await _check_session(user_id, decision.session_id)
    task = task_tools.take_pending_deletion(
        deletion_id, user_id, decision.session_id
    )
    if task is None:
        raise HTTPException(
            status_code=404, detail="Task review not found or expired."
        )
    try:
        token = await task_tools.tasks_token()
        async with GoogleApi(token, transport=default_http_transport()) as api:
            base = "https://tasks.googleapis.com/tasks/v1"
            list_path = quote(task.list_id, safe="")
            task_path = quote(task.task_id, safe="")
            current_list = await api.get(f"{base}/users/@me/lists/{list_path}")
            current = await api.get(
                f"{base}/lists/{list_path}/tasks/{task_path}"
            )
            if (
                not isinstance(current_list, dict)
                or current_list.get("title") != task.list_name
                or not isinstance(current, dict)
                or current.get("title") != task.title
                or current.get("status", "") != task.status
                or current.get("due", "") != task.due
                or current.get("notes", "") != task.notes
                or ("assignmentInfo" in current) != task.assigned
                or (
                    "assignmentInfo" in current
                    and not isinstance(current["assignmentInfo"], dict)
                )
                or current.get("deleted")
            ):
                raise HTTPException(
                    status_code=409,
                    detail="The task or list changed. Review it again before deleting.",
                )
            await api.delete(f"{base}/lists/{list_path}/tasks/{task_path}")
    except LookError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GoogleApiError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not confirm task deletion: {exc}. Check Google Tasks before retrying.",
        ) from exc
    return {"deleted": True}


@router.post("/tasks/deletions/{deletion_id}/cancel")
async def cancel_deletion(
    deletion_id: str, decision: TaskDecision
) -> dict[str, bool]:
    _local_only()
    user_id = acting_user_id()
    await _check_session(user_id, decision.session_id)
    if (
        task_tools.take_pending_deletion(
            deletion_id, user_id, decision.session_id
        )
        is None
    ):
        raise HTTPException(
            status_code=404, detail="Task review not found or expired."
        )
    return {"cancelled": True}


@router.post("/tasks/pending/{task_id}/create")
async def create_task(
    task_id: str, decision: CreateTaskDecision
) -> dict[str, bool]:
    _local_only()
    user_id = acting_user_id()
    await _check_session(user_id, decision.session_id)
    current = next(
        (
            task
            for task in task_tools.pending_for_session(
                user_id, decision.session_id
            )
            if task.id == task_id
        ),
        None,
    )
    if current is not None and current.revision != decision.revision:
        raise HTTPException(
            status_code=409,
            detail="The task changed. Review the latest version first.",
        )
    task = task_tools.take_pending(task_id, user_id, decision.session_id)
    if task is None:
        raise HTTPException(
            status_code=404, detail="Task not found or expired."
        )
    try:
        token = await task_tools.tasks_token()
        async with GoogleApi(token, transport=default_http_transport()) as api:
            task_list = await api.get(
                "https://tasks.googleapis.com/tasks/v1/users/@me/lists/@default",
                params={"fields": "id"},
            )
            if not isinstance(task_list, dict) or not task_list.get("id"):
                raise HTTPException(
                    status_code=502,
                    detail="Could not find the default Google Tasks list.",
                )
            list_id = quote(str(task_list["id"]), safe="")
            body = {"title": task.title, "notes": task.notes}
            if task.due_date:
                body["due"] = f"{task.due_date}T00:00:00.000Z"
            result = await api.post(
                f"https://tasks.googleapis.com/tasks/v1/lists/{list_id}/tasks",
                json=body,
            )
    except LookError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GoogleApiError as exc:
        raise HTTPException(
            status_code=502,
            detail=(
                f"Could not confirm task creation: {exc}. Check Google Tasks "
                "before retrying."
            ),
        ) from exc
    if not isinstance(result, dict) or not result.get("id"):
        raise HTTPException(
            status_code=502,
            detail="Could not confirm task creation. Check Google Tasks before retrying.",
        )
    return {"created": True}


@router.post("/tasks/pending/{task_id}/cancel")
async def cancel_task(task_id: str, decision: TaskDecision) -> dict[str, bool]:
    _local_only()
    user_id = acting_user_id()
    await _check_session(user_id, decision.session_id)
    if task_tools.take_pending(task_id, user_id, decision.session_id) is None:
        raise HTTPException(
            status_code=404, detail="Task not found or expired."
        )
    return {"cancelled": True}
