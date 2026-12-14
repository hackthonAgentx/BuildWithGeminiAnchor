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

"""Local Google Tasks reading and requests awaiting explicit approval."""

import secrets
import time
from dataclasses import dataclass, replace
from datetime import date
from typing import Any
from urllib.parse import quote

from google.adk.tools import ToolContext

from app.app_utils.http_client import default_http_transport
from app.auth.identity import acting_user_id
from app.auth.providers import app_for_server, is_remote_deployment
from app.tools.look_tools import LookError, _token
from workspace_mcp import gmail
from workspace_mcp._google import GoogleApi, GoogleApiError

_TTL_SECONDS = 300
_MAX_PENDING = 20
_PAGE_SIZE = 3
_MAX_REQUESTS_PER_PAGE = 25
_MAX_LISTS = 2000
_TASKS_SCOPE = "https://www.googleapis.com/auth/tasks"
_pending: dict[str, "PendingTask"] = {}
_pending_deletions: dict[str, "PendingDeletion"] = {}
_pages: dict[str, "TaskPage"] = {}


@dataclass(frozen=True)
class PendingTask:
    id: str
    user_id: str
    session_id: str
    title: str
    notes: str
    due_date: str
    expires_at: float
    revision: int = 0


@dataclass(frozen=True)
class PendingDeletion:
    id: str
    user_id: str
    session_id: str
    list_id: str
    list_name: str
    task_id: str
    title: str
    status: str
    due: str
    notes: str
    assigned: bool
    expires_at: float


@dataclass(frozen=True)
class TaskPage:
    user_id: str
    session_id: str
    lists: list[tuple[str, str]]
    list_index: int
    task_page_token: str
    expires_at: float


def _prune() -> None:
    now = time.monotonic()
    for key in [
        key for key, task in _pending.items() if task.expires_at <= now
    ]:
        del _pending[key]
    for key in [
        key
        for key, task in _pending_deletions.items()
        if task.expires_at <= now
    ]:
        del _pending_deletions[key]


def pending_for_session(user_id: str, session_id: str) -> list[PendingTask]:
    _prune()
    return [
        task
        for task in _pending.values()
        if task.user_id == user_id and task.session_id == session_id
    ]


def take_pending(
    task_id: str, user_id: str, session_id: str
) -> PendingTask | None:
    _prune()
    task = _pending.get(task_id)
    if task and task.user_id == user_id and task.session_id == session_id:
        return _pending.pop(task_id)
    return None


def pending_deletions_for_session(
    user_id: str, session_id: str
) -> list[PendingDeletion]:
    _prune()
    return [
        task
        for task in _pending_deletions.values()
        if task.user_id == user_id and task.session_id == session_id
    ]


def take_pending_deletion(
    deletion_id: str, user_id: str, session_id: str
) -> PendingDeletion | None:
    _prune()
    task = _pending_deletions.get(deletion_id)
    if task and task.user_id == user_id and task.session_id == session_id:
        return _pending_deletions.pop(deletion_id)
    return None


async def tasks_token() -> str:
    token = await _token(gmail.server)
    app = app_for_server(gmail.server.name)
    if app and _TASKS_SCOPE in app.missing_scopes:
        raise LookError(
            "Google Tasks needs permission. Open Settings → Apps → Google "
            "and select Grant access."
        )
    return token


async def list_google_tasks(
    tool_context: ToolContext, page_token: str = ""
) -> dict[str, Any]:
    """List open and completed Google Tasks across all lists.

    Args:
        page_token: Empty for the first page; use next_page_token for more.
    """
    return await list_tasks_for_session(
        acting_user_id(), tool_context.session.id, page_token
    )


async def list_tasks_for_session(
    user_id: str, session_id: str, page_token: str = ""
) -> dict[str, Any]:
    if is_remote_deployment():
        return {"error": "Google Tasks is available only in the local trial."}
    now = time.monotonic()
    for key in [key for key, page in _pages.items() if page.expires_at <= now]:
        del _pages[key]
    if page_token:
        page = _pages.get(page_token)
        if not page or page.user_id != user_id or page.session_id != session_id:
            return {
                "error": "Task page expired or unavailable. Start the list again."
            }
    else:
        page = None
    try:
        token = await tasks_token()
        async with GoogleApi(token, transport=default_http_transport()) as api:
            if page is None:
                lists: list[tuple[str, str]] = []
                list_token = ""
                seen_tokens: set[str] = set()
                while True:
                    params: dict[str, Any] = {
                        "maxResults": 1000,
                        "fields": "items(id,title),nextPageToken",
                    }
                    if list_token:
                        params["pageToken"] = list_token
                    result = await api.get(
                        "https://tasks.googleapis.com/tasks/v1/users/@me/lists",
                        params=params,
                    )
                    for item in _page_items(result):
                        if (
                            not isinstance(item.get("id"), str)
                            or not item["id"]
                        ):
                            raise ValueError(
                                "Google returned a list without an ID."
                            )
                        lists.append((item["id"], str(item.get("title") or "")))
                    if len(lists) > _MAX_LISTS:
                        raise ValueError("Google returned too many task lists.")
                    list_token = _next_token(result)
                    if not list_token:
                        break
                    if list_token in seen_tokens:
                        raise ValueError(
                            "Google returned a repeated list page."
                        )
                    if len(seen_tokens) >= _MAX_REQUESTS_PER_PAGE:
                        raise ValueError("Google returned too many list pages.")
                    seen_tokens.add(list_token)
                page = TaskPage(
                    user_id, session_id, lists, 0, "", now + _TTL_SECONDS
                )
            items: list[dict[str, str]] = []
            index, task_token = page.list_index, page.task_page_token
            checked = 0
            while (
                index < len(page.lists)
                and len(items) < _PAGE_SIZE
                and checked < _MAX_REQUESTS_PER_PAGE
            ):
                list_id, list_title = page.lists[index]
                params = {
                    "maxResults": _PAGE_SIZE - len(items),
                    "showCompleted": "true",
                    "showHidden": "true",
                    "showAssigned": "true",
                    "showDeleted": "false",
                    "fields": "items(id,title,status,due),nextPageToken",
                }
                if task_token:
                    params["pageToken"] = task_token
                result = await api.get(
                    f"https://tasks.googleapis.com/tasks/v1/lists/{quote(list_id, safe='')}/tasks",
                    params=params,
                )
                checked += 1
                tasks = _page_items(result)
                if len(tasks) > _PAGE_SIZE - len(items):
                    raise ValueError(
                        "Google returned too many tasks in one page."
                    )
                for task in tasks:
                    if not isinstance(task.get("id"), str) or not task["id"]:
                        raise ValueError(
                            "Google returned a task without an ID."
                        )
                    items.append(
                        {
                            "id": task["id"],
                            "list_id": list_id,
                            "list": list_title,
                            "title": str(task.get("title") or ""),
                            "status": str(task.get("status") or ""),
                            "due": str(task.get("due") or ""),
                        }
                    )
                next_token = _next_token(result)
                if next_token and next_token == task_token:
                    raise ValueError("Google returned a repeated task page.")
                if next_token:
                    task_token = next_token
                else:
                    index += 1
                    task_token = ""
    except LookError as exc:
        return {"error": str(exc)}
    except (GoogleApiError, ValueError) as exc:
        return {"error": f"Could not list Google Tasks: {exc}"}
    next_page_token = ""
    if index < len(page.lists):
        if len(_pages) >= _MAX_PENDING and not page_token:
            return {"error": "Too many task pages are open. Try again later."}
        next_page_token = secrets.token_urlsafe(24)
        _pages[next_page_token] = TaskPage(
            user_id,
            session_id,
            page.lists,
            index,
            task_token,
            time.monotonic() + _TTL_SECONDS,
        )
    if page_token:
        _pages.pop(page_token, None)
    return {"tasks": items, "next_page_token": next_page_token}


def _page_items(result: Any) -> list[dict[str, Any]]:
    if not isinstance(result, dict):
        raise ValueError("Google returned an invalid response.")
    items = result.get("items", [])
    if not isinstance(items, list) or not all(
        isinstance(item, dict) for item in items
    ):
        raise ValueError("Google returned an invalid task page.")
    return items


def _next_token(result: dict[str, Any]) -> str:
    token = result.get("nextPageToken", "")
    if not isinstance(token, str):
        raise ValueError("Google returned an invalid page token.")
    return token


async def request_google_task_deletion(
    list_id: str, task_id: str, tool_context: ToolContext
) -> str:
    """Prepare a listed Google Task for on-screen deletion approval.

    Args:
        list_id: The task's list_id returned by list_google_tasks.
        task_id: The task's id returned by list_google_tasks.
    """
    result = await prepare_task_deletion(
        acting_user_id(), tool_context.session.id, list_id, task_id
    )
    if "error" in result:
        return result["error"]
    return (
        "The task has not been deleted. Ask the user to review its title and "
        "list and choose Delete task or Cancel on screen."
    )


async def prepare_task_deletion(
    user_id: str, session_id: str, list_id: str, task_id: str
) -> dict[str, str]:
    if is_remote_deployment():
        return {"error": "Google Tasks is available only in the local trial."}
    if any(
        not value.strip() or value in (".", "..") or len(value) > 1024
        for value in (list_id, task_id)
    ):
        return {"error": "Select a valid Google Task to delete."}
    base = "https://tasks.googleapis.com/tasks/v1"
    list_path = quote(list_id, safe="")
    task_path = quote(task_id, safe="")
    try:
        token = await tasks_token()
        async with GoogleApi(token, transport=default_http_transport()) as api:
            task_list = await api.get(f"{base}/users/@me/lists/{list_path}")
            task = await api.get(f"{base}/lists/{list_path}/tasks/{task_path}")
    except LookError as exc:
        return {"error": str(exc)}
    except GoogleApiError as exc:
        return {"error": f"Could not review Google Task: {exc}"}
    if (
        not isinstance(task_list, dict)
        or not isinstance(task_list.get("title"), str)
        or not task_list["title"].strip()
        or not isinstance(task, dict)
        or not isinstance(task.get("title"), str)
        or not task["title"].strip()
        or any(
            not isinstance(task.get(key, ""), str)
            for key in ("status", "due", "notes")
        )
        or (
            "assignmentInfo" in task
            and not isinstance(task["assignmentInfo"], dict)
        )
        or task.get("deleted")
    ):
        return {"error": "Could not identify the task and list for review."}
    pending = pending_deletions_for_session(user_id, session_id)
    for existing in pending:
        if existing.list_id == list_id and existing.task_id == task_id:
            return {"id": existing.id}
    if len(_pending_deletions) >= _MAX_PENDING:
        return {"error": "Too many task deletions are awaiting review."}
    deletion = PendingDeletion(
        id=secrets.token_urlsafe(24),
        user_id=user_id,
        session_id=session_id,
        list_id=list_id,
        list_name=task_list["title"],
        task_id=task_id,
        title=task["title"],
        status=task.get("status", ""),
        due=task.get("due", ""),
        notes=task.get("notes", ""),
        assigned="assignmentInfo" in task,
        expires_at=time.monotonic() + _TTL_SECONDS,
    )
    _pending_deletions[deletion.id] = deletion
    return {"id": deletion.id}


async def request_google_task(
    title: str,
    notes: str,
    tool_context: ToolContext,
    due_date: str = "",
    separate: bool = False,
) -> str:
    """Prepare a task for approval before adding it to the default Google Tasks list.

    Args:
        title: Task title requested by the user.
        notes: Details requested by the user, or an empty string.
        due_date: Optional due date in YYYY-MM-DD format; no time is stored.
        separate: True only when the user explicitly wants another task.
    """
    if is_remote_deployment():
        return "Google Tasks is available only in the local trial."
    title, notes, due_date = title.strip(), notes.strip(), due_date.strip()
    if not title or len(title) > 1024 or len(notes) > 8192:
        return "Provide a task title up to 1024 characters and notes up to 8192 characters."
    if due_date:
        try:
            if date.fromisoformat(due_date).isoformat() != due_date:
                raise ValueError
        except ValueError:
            return "Provide the due date as a valid YYYY-MM-DD date, or leave it empty."
    try:
        await tasks_token()
    except LookError as exc:
        return str(exc)
    _prune()
    if not separate and pending_for_session(
        acting_user_id(), tool_context.session.id
    ):
        return (
            "A task is already awaiting review. To change it use "
            "revise_google_task; if the user explicitly wants another task, "
            "call request_google_task with separate=true. If unclear, ask. "
            "No new task was created."
        )
    if len(_pending) >= _MAX_PENDING:
        return "Too many tasks are awaiting review. Try again later."
    task = PendingTask(
        id=secrets.token_urlsafe(24),
        user_id=acting_user_id(),
        session_id=tool_context.session.id,
        title=title,
        notes=notes,
        due_date=due_date,
        expires_at=time.monotonic() + _TTL_SECONDS,
    )
    _pending[task.id] = task
    return (
        "The task has not been created. Ask the user to review it and choose "
        f"Create task or Cancel on screen. Pending task ID: {task.id}."
    )


async def revise_google_task(
    tool_context: ToolContext,
    task_id: str = "",
    title: str | None = None,
    notes: str | None = None,
    due_date: str | None = None,
) -> str:
    """Revise a task awaiting approval without creating a Google Task.

    Args:
        task_id: Pending task ID, or empty when only one task is pending.
        title: Replacement title, or omit to leave unchanged.
        notes: Replacement notes; an empty string clears them.
        due_date: Replacement date in YYYY-MM-DD format; empty clears it.
    """
    if is_remote_deployment():
        return "Google Tasks is available only in the local trial."
    tasks = pending_for_session(acting_user_id(), tool_context.session.id)
    if task_id:
        tasks = [task for task in tasks if task.id == task_id]
    if not tasks:
        return "The pending task was not found or has expired."
    if len(tasks) != 1:
        return "More than one task is pending. Ask which one to revise."
    if title is None and notes is None and due_date is None:
        return "Provide at least one changed task field."
    task = tasks[0]
    new_title = task.title if title is None else title.strip()
    new_notes = task.notes if notes is None else notes.strip()
    new_due = task.due_date if due_date is None else due_date.strip()
    if not new_title or len(new_title) > 1024 or len(new_notes) > 8192:
        return "Provide a task title up to 1024 characters and notes up to 8192 characters."
    if new_due:
        try:
            if date.fromisoformat(new_due).isoformat() != new_due:
                raise ValueError
        except ValueError:
            return "Provide the due date as a valid YYYY-MM-DD date, or leave it empty."
    _pending[task.id] = replace(
        task,
        title=new_title,
        notes=new_notes,
        due_date=new_due,
        revision=task.revision + 1,
        expires_at=time.monotonic() + _TTL_SECONDS,
    )
    return (
        f"Updated the existing on-screen task (pending task ID: {task.id}). "
        "It has not been created. Ask the user to review it and choose "
        "Create task or Cancel on screen."
    )
