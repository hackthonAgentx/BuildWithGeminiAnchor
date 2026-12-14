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

import asyncio
import io
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from docx import Document
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from app.fast_api_app import app
from app.tools import generated_files, gmail_tools, task_tools


@pytest.fixture(autouse=True)
def clear_trial_data():
    generated_files._files.clear()
    gmail_tools._pending.clear()
    task_tools._pending.clear()
    task_tools._pending_deletions.clear()
    task_tools._pages.clear()
    yield
    generated_files._files.clear()
    gmail_tools._pending.clear()
    task_tools._pending.clear()
    task_tools._pending_deletions.clear()
    task_tools._pages.clear()


@pytest.mark.asyncio
async def test_clear_screen_discards_only_current_session_temporary_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.tools import document_tools, navigation_tools

    monkeypatch.setattr(task_tools, "tasks_token", AsyncMock(return_value="t"))
    monkeypatch.setattr(gmail_tools, "_token", AsyncMock(return_value="t"))
    dismiss = MagicMock()
    monkeypatch.setattr(
        navigation_tools,
        "active_context_cards",
        lambda: [{"surfaceId": "current-card"}],
    )
    monkeypatch.setattr(navigation_tools, "dismiss_context_card", dismiss)
    monkeypatch.setattr(navigation_tools, "set_focus", MagicMock())
    current = SimpleNamespace(session=SimpleNamespace(id="clear-one"))
    other = SimpleNamespace(session=SimpleNamespace(id="clear-other"))
    for context in (current, other):
        await task_tools.request_google_task("Task", "", context)
        await gmail_tools.create_gmail_draft(
            "a@example.test", "Subject", "Body", context
        )
        await generated_files.create_word_document("Test", "Text", context)
    deletion = task_tools.PendingDeletion(
        id="pending-delete",
        user_id="local",
        session_id="clear-one",
        list_id="list",
        list_name="Tasks",
        task_id="task",
        title="Task",
        status="needsAction",
        due="",
        notes="",
        assigned=False,
        expires_at=float("inf"),
    )
    task_tools._pending_deletions[deletion.id] = deletion
    document = document_tools.UploadedDocument("note.txt", "text/plain", b"x")
    document_tools.store("local", "browser-one", document)
    document_tools.bind("local", "clear-one", "browser-one")
    document_tools.store("local", "browser-other", document)
    document_tools.bind("local", "clear-other", "browser-other")

    assert await navigation_tools.clear_screen(current) == {"ok": True}
    assert not task_tools.pending_for_session("local", "clear-one")
    assert not gmail_tools.pending_for_session("local", "clear-one")
    assert not task_tools.pending_deletions_for_session("local", "clear-one")
    assert not generated_files.files_for_session("local", "clear-one")
    assert document_tools.document_for_session("local", "clear-one") is None
    assert len(task_tools.pending_for_session("local", "clear-other")) == 1
    assert len(gmail_tools.pending_for_session("local", "clear-other")) == 1
    assert len(generated_files.files_for_session("local", "clear-other")) == 1
    assert (
        document_tools.document_for_session("local", "clear-other") == document
    )
    dismiss.assert_called_once_with("current-card")
    document_tools.clear("local", "browser-other")


@pytest.mark.asyncio
async def test_discard_one_review_preserves_others_and_refuses_ambiguity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.tools import navigation_tools

    monkeypatch.setattr(task_tools, "tasks_token", AsyncMock(return_value="t"))
    monkeypatch.setattr(gmail_tools, "_token", AsyncMock(return_value="t"))
    current = SimpleNamespace(session=SimpleNamespace(id="discard-one"))
    other = SimpleNamespace(session=SimpleNamespace(id="discard-other"))
    await task_tools.request_google_task("Budget", "", current)
    await task_tools.request_google_task("Shopping", "", current, separate=True)
    await task_tools.request_google_task("Budget", "", other)
    await gmail_tools.create_gmail_draft(
        "a@example.test", "Hi", "Body", current
    )

    ambiguous = await navigation_tools.discard_pending_review("task", current)
    assert ambiguous["ok"] is False
    result = await navigation_tools.discard_pending_review(
        "task", current, title="Budget"
    )
    assert result["ok"] is True
    assert [
        task.title
        for task in task_tools.pending_for_session("local", "discard-one")
    ] == ["Shopping"]
    assert len(task_tools.pending_for_session("local", "discard-other")) == 1
    assert len(gmail_tools.pending_for_session("local", "discard-one")) == 1
    email = await navigation_tools.discard_pending_review(
        "email", current, title="Hi"
    )
    assert email["ok"] is True
    assert not gmail_tools.pending_for_session("local", "discard-one")
    assert len(task_tools.pending_for_session("local", "discard-one")) == 1


@pytest.mark.asyncio
async def test_list_tasks_paginates_all_lists_and_includes_completed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        task_tools, "tasks_token", AsyncMock(return_value="token")
    )
    monkeypatch.setattr(task_tools, "_PAGE_SIZE", 2)
    api = MagicMock()
    api.__aenter__.return_value = api
    api.get = AsyncMock(
        side_effect=[
            {
                "items": [{"id": "list/one", "title": "Work"}],
                "nextPageToken": "more-lists",
            },
            {"items": [{"id": "two", "title": "Home"}]},
            {
                "items": [
                    {"id": "first", "title": "First", "status": "needsAction"}
                ],
                "nextPageToken": "more-tasks",
            },
            {"items": [{"id": "done", "title": "Done", "status": "completed"}]},
            {
                "items": [
                    {"id": "third", "title": "Third", "status": "needsAction"}
                ]
            },
        ]
    )
    monkeypatch.setattr(task_tools, "GoogleApi", lambda *args, **kwargs: api)
    context = SimpleNamespace(session=SimpleNamespace(id="session-a"))
    first = await task_tools.list_google_tasks(context)
    assert [task["title"] for task in first["tasks"]] == ["First", "Done"]
    assert first["tasks"][1]["status"] == "completed"
    assert first["next_page_token"]
    assert (
        api.get.call_args_list[1].kwargs["params"]["pageToken"] == "more-lists"
    )
    task_request = api.get.call_args_list[2]
    assert "list%2Fone" in task_request.args[0]
    assert task_request.kwargs["params"]["showCompleted"] == "true"
    assert task_request.kwargs["params"]["showHidden"] == "true"
    assert task_request.kwargs["params"]["showAssigned"] == "true"
    other = SimpleNamespace(session=SimpleNamespace(id="other"))
    denied = await task_tools.list_google_tasks(other, first["next_page_token"])
    assert "error" in denied
    second = await task_tools.list_google_tasks(
        context, first["next_page_token"]
    )
    assert second["tasks"] == [
        {
            "id": "third",
            "list_id": "two",
            "list": "Home",
            "title": "Third",
            "status": "needsAction",
            "due": "",
        }
    ]
    assert second["next_page_token"] == ""
    assert "error" in await task_tools.list_google_tasks(
        context, first["next_page_token"]
    )


@pytest.mark.asyncio
async def test_task_deletion_requires_session_scoped_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents, task_trial

    monkeypatch.setattr(
        task_tools, "tasks_token", AsyncMock(return_value="token")
    )
    api = MagicMock()
    api.__aenter__.return_value = api
    api.get = AsyncMock(
        side_effect=[
            {"title": "Work"},
            {"title": "Review", "assignmentInfo": {"surfaceType": "DOCUMENT"}},
            {"title": "Work"},
            {"title": "Review", "assignmentInfo": {"surfaceType": "DOCUMENT"}},
        ]
    )
    api.delete = AsyncMock(return_value={})
    monkeypatch.setattr(task_tools, "GoogleApi", lambda *args, **kwargs: api)
    monkeypatch.setattr(task_trial, "GoogleApi", lambda *args, **kwargs: api)
    monkeypatch.setattr(
        documents,
        "get_session_service",
        lambda: SimpleNamespace(
            get_session=AsyncMock(return_value=SimpleNamespace())
        ),
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/tasks/deletions",
            json={
                "session_id": "one",
                "list_id": "list/one",
                "task_id": "task/one",
            },
        )
        assert response.status_code == 200
        review = response.json()
        assert (review["title"], review["list_name"], review["assigned"]) == (
            "Review",
            "Work",
            True,
        )
        api.delete.assert_not_awaited()
        assert (
            client.get(
                "/api/v1/tasks/deletions", params={"session_id": "other"}
            ).json()
            == []
        )
        monkeypatch.setattr(task_trial, "acting_user_id", lambda: "other-user")
        assert (
            client.get(
                "/api/v1/tasks/deletions", params={"session_id": "one"}
            ).json()
            == []
        )
        assert (
            client.post(
                f"/api/v1/tasks/deletions/{review['id']}/confirm",
                json={"session_id": "one"},
            ).status_code
            == 404
        )
        monkeypatch.setattr(task_trial, "acting_user_id", lambda: "local")
        url = f"/api/v1/tasks/deletions/{review['id']}"
        assert (
            client.post(
                f"{url}/confirm", json={"session_id": "other"}
            ).status_code
            == 404
        )
        api.delete.assert_not_awaited()
        assert client.post(
            f"{url}/confirm", json={"session_id": "one"}
        ).json() == {"deleted": True}
        assert (
            client.post(
                f"{url}/confirm", json={"session_id": "one"}
            ).status_code
            == 404
        )
    api.delete.assert_awaited_once_with(
        "https://tasks.googleapis.com/tasks/v1/lists/list%2Fone/tasks/task%2Fone"
    )


@pytest.mark.asyncio
async def test_task_deletion_cancel_and_failure_do_not_repeat_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents, task_trial
    from workspace_mcp._google import GoogleApiError

    monkeypatch.setattr(
        task_tools, "tasks_token", AsyncMock(return_value="token")
    )
    api = MagicMock()
    api.__aenter__.return_value = api
    api.get = AsyncMock(
        side_effect=[
            {"title": "Work"},
            {"title": "Review"},
            {"title": "Work"},
            {"title": "Review"},
            {"title": "Work"},
            {"title": "Review"},
        ]
    )
    api.delete = AsyncMock(side_effect=GoogleApiError(0, "connection lost"))
    monkeypatch.setattr(task_tools, "GoogleApi", lambda *args, **kwargs: api)
    monkeypatch.setattr(task_trial, "GoogleApi", lambda *args, **kwargs: api)
    monkeypatch.setattr(
        documents,
        "get_session_service",
        lambda: SimpleNamespace(
            get_session=AsyncMock(return_value=SimpleNamespace())
        ),
    )
    context = SimpleNamespace(session=SimpleNamespace(id="one"))
    result = await task_tools.request_google_task_deletion(
        "list", "task", context
    )
    assert "not been deleted" in result
    task = task_tools.pending_deletions_for_session("local", "one")[0]
    with TestClient(app) as client:
        url = f"/api/v1/tasks/deletions/{task.id}"
        assert (
            client.post(f"{url}/cancel", json={"session_id": "one"}).status_code
            == 200
        )
        assert (
            client.post(
                f"{url}/confirm", json={"session_id": "one"}
            ).status_code
            == 404
        )
        api.delete.assert_not_awaited()
        await task_tools.request_google_task_deletion("list", "task", context)
        task = task_tools.pending_deletions_for_session("local", "one")[0]
        url = f"/api/v1/tasks/deletions/{task.id}/confirm"
        response = client.post(url, json={"session_id": "one"})
        assert response.status_code == 502
        assert "Check Google Tasks before retrying" in response.json()["detail"]
        assert client.post(url, json={"session_id": "one"}).status_code == 404
    api.delete.assert_awaited_once()


@pytest.mark.asyncio
async def test_task_deletion_rejects_changed_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents, task_trial

    monkeypatch.setattr(
        task_tools, "tasks_token", AsyncMock(return_value="token")
    )
    api = MagicMock()
    api.__aenter__.return_value = api
    api.get = AsyncMock(
        side_effect=[
            {"title": "Work"},
            {"title": "Original"},
            {"title": "Work"},
            {"title": "Renamed"},
        ]
    )
    api.delete = AsyncMock()
    monkeypatch.setattr(task_tools, "GoogleApi", lambda *args, **kwargs: api)
    monkeypatch.setattr(task_trial, "GoogleApi", lambda *args, **kwargs: api)
    monkeypatch.setattr(
        documents,
        "get_session_service",
        lambda: SimpleNamespace(
            get_session=AsyncMock(return_value=SimpleNamespace())
        ),
    )
    context = SimpleNamespace(session=SimpleNamespace(id="one"))
    await task_tools.request_google_task_deletion("list", "task", context)
    task = task_tools.pending_deletions_for_session("local", "one")[0]
    with TestClient(app) as client:
        response = client.post(
            f"/api/v1/tasks/deletions/{task.id}/confirm",
            json={"session_id": "one"},
        )
    assert response.status_code == 409
    assert "Review it again" in response.json()["detail"]
    api.delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_tasks_reports_google_errors_without_claiming_an_empty_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from workspace_mcp._google import GoogleApiError

    monkeypatch.setattr(
        task_tools, "tasks_token", AsyncMock(return_value="token")
    )
    api = MagicMock()
    api.__aenter__.return_value = api
    api.get = AsyncMock(side_effect=GoogleApiError(403, "Permission denied"))
    monkeypatch.setattr(task_tools, "GoogleApi", lambda *args, **kwargs: api)
    context = SimpleNamespace(session=SimpleNamespace(id="session-a"))
    result = await task_tools.list_google_tasks(context)
    assert "error" in result
    assert "tasks" not in result


@pytest.mark.asyncio
async def test_list_tasks_reports_missing_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        task_tools, "tasks_token", AsyncMock(return_value="token")
    )
    api = MagicMock()
    api.__aenter__.return_value = api
    api.get = AsyncMock(
        side_effect=[
            {"items": [{"id": "list", "title": "Work"}]},
            {"items": [{"title": "Task without ID"}]},
        ]
    )
    monkeypatch.setattr(task_tools, "GoogleApi", lambda *args, **kwargs: api)
    result = await task_tools.list_google_tasks(
        SimpleNamespace(session=SimpleNamespace(id="one"))
    )
    assert "without an ID" in result["error"]
    assert "tasks" not in result


def test_task_deletion_tool_is_registered() -> None:
    from app.agent import root_agent

    tool = next(
        tool
        for tool in root_agent.tools
        if getattr(tool, "name", "") == "request_google_task_deletion"
    )
    declaration = tool._get_declaration()
    assert set(declaration.parameters_json_schema["properties"]) == {
        "list_id",
        "task_id",
    }


@pytest.mark.asyncio
async def test_task_revision_updates_one_review_and_rejects_stale_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents, task_trial

    monkeypatch.setattr(
        task_tools, "tasks_token", AsyncMock(return_value="token")
    )
    api = MagicMock()
    api.__aenter__.return_value = api
    api.get = AsyncMock(return_value={"id": "default-list"})
    api.post = AsyncMock(return_value={"id": "created-task"})
    monkeypatch.setattr(task_trial, "GoogleApi", lambda *args, **kwargs: api)
    monkeypatch.setattr(
        documents,
        "get_session_service",
        lambda: SimpleNamespace(
            get_session=AsyncMock(return_value=SimpleNamespace())
        ),
    )
    context = SimpleNamespace(session=SimpleNamespace(id="task-revision"))
    await task_tools.request_google_task("Budget", "", context)
    (original,) = task_tools.pending_for_session("local", "task-revision")
    blocked = await task_tools.request_google_task("Budget", "Details", context)
    assert "no new task" in blocked.lower()
    assert len(task_tools.pending_for_session("local", "task-revision")) == 1
    result = await task_tools.revise_google_task(context, notes="Details")
    assert "updated" in result.lower()
    (revised,) = task_tools.pending_for_session("local", "task-revision")
    assert (revised.id, revised.title, revised.notes, revised.revision) == (
        original.id,
        "Budget",
        "Details",
        1,
    )
    api.post.assert_not_awaited()
    with TestClient(app) as client:
        url = f"/api/v1/tasks/pending/{original.id}/create"
        assert client.post(
            url, json={"session_id": "task-revision", "revision": 0}
        ).status_code == 409
        api.post.assert_not_awaited()
        pending = client.get(
            "/api/v1/tasks/pending", params={"session_id": "task-revision"}
        ).json()
        assert pending[0]["revision"] == 1
        assert client.post(
            url, json={"session_id": "task-revision", "revision": 1}
        ).status_code == 200
    api.post.assert_awaited_once_with(
        "https://tasks.googleapis.com/tasks/v1/lists/default-list/tasks",
        json={"title": "Budget", "notes": "Details"},
    )


@pytest.mark.asyncio
async def test_task_revision_requires_unambiguous_scoped_pending_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        task_tools, "tasks_token", AsyncMock(return_value="token")
    )
    first = SimpleNamespace(session=SimpleNamespace(id="first"))
    other = SimpleNamespace(session=SimpleNamespace(id="other"))
    await task_tools.request_google_task("One", "Original", first)
    (one,) = task_tools.pending_for_session("local", "first")
    await task_tools.request_google_task("Two", "", first, separate=True)
    assert "which" in (await task_tools.revise_google_task(first, notes="x"))
    assert "not found" in (
        await task_tools.revise_google_task(other, task_id=one.id, notes="x")
    ).lower()
    assert "valid YYYY-MM-DD" in (
        await task_tools.revise_google_task(
            first, task_id=one.id, due_date="2030-02-30"
        )
    )
    assert task_tools.pending_for_session("local", "first")[0] == one
    await task_tools.revise_google_task(first, task_id=one.id, notes="")
    assert task_tools.pending_for_session("local", "first")[0].notes == ""


@pytest.mark.asyncio
async def test_google_task_requires_one_time_session_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents, task_trial

    monkeypatch.setattr(
        task_tools, "tasks_token", AsyncMock(return_value="token")
    )
    post = AsyncMock(return_value={"id": "created-task"})
    api = MagicMock()
    api.post = post
    api.get = AsyncMock(return_value={"id": "default-list"})
    api.__aenter__.return_value = api
    monkeypatch.setattr(task_trial, "GoogleApi", lambda *args, **kwargs: api)
    service = SimpleNamespace(
        get_session=AsyncMock(return_value=SimpleNamespace())
    )
    monkeypatch.setattr(documents, "get_session_service", lambda: service)
    context = SimpleNamespace(session=SimpleNamespace(id="session-a"))
    result = await task_tools.request_google_task(
        "Review alert", "Tomorrow", context
    )
    assert "not been created" in result
    post.assert_not_awaited()
    task = task_tools.pending_for_session("local", "session-a")[0]
    with TestClient(app) as client:
        base = f"/api/v1/tasks/pending/{task.id}"
        assert (
            client.get(
                "/api/v1/tasks/pending", params={"session_id": "session-a"}
            ).json()[0]["title"]
            == "Review alert"
        )
        assert (
            client.post(
                f"{base}/create", json={"session_id": "other", "revision": 0}
            ).status_code
            == 404
        )
        post.assert_not_awaited()
        assert (
            client.post(
                f"{base}/create",
                json={"session_id": "session-a", "revision": 0},
            ).status_code
            == 200
        )
        assert (
            client.post(
                f"{base}/create",
                json={"session_id": "session-a", "revision": 0},
            ).status_code
            == 404
        )
    post.assert_awaited_once_with(
        "https://tasks.googleapis.com/tasks/v1/lists/default-list/tasks",
        json={"title": "Review alert", "notes": "Tomorrow"},
    )


@pytest.mark.asyncio
async def test_google_task_due_date_is_validated_reviewed_and_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents, task_trial

    monkeypatch.setattr(
        task_tools, "tasks_token", AsyncMock(return_value="token")
    )
    api = MagicMock()
    api.__aenter__.return_value = api
    api.get = AsyncMock(return_value={"id": "default-list"})
    api.post = AsyncMock(return_value={"id": "created-task"})
    monkeypatch.setattr(task_trial, "GoogleApi", lambda *args, **kwargs: api)
    monkeypatch.setattr(
        documents,
        "get_session_service",
        lambda: SimpleNamespace(
            get_session=AsyncMock(return_value=SimpleNamespace())
        ),
    )
    context = SimpleNamespace(session=SimpleNamespace(id="session-date"))
    invalid = await task_tools.request_google_task(
        "Review", "", context, "2030-02-30"
    )
    assert "valid YYYY-MM-DD" in invalid
    assert not task_tools.pending_for_session("local", "session-date")
    await task_tools.request_google_task("Review", "", context, "2030-02-28")
    task = task_tools.pending_for_session("local", "session-date")[0]
    with TestClient(app) as client:
        pending = client.get(
            "/api/v1/tasks/pending", params={"session_id": "session-date"}
        ).json()
        assert pending[0]["due_date"] == "2030-02-28"
        assert (
            client.post(
                f"/api/v1/tasks/pending/{task.id}/create",
                json={"session_id": "session-date", "revision": 0},
            ).status_code
            == 200
        )
    assert (
        api.post.await_args.kwargs["json"]["due"] == "2030-02-28T00:00:00.000Z"
    )


@pytest.mark.asyncio
async def test_cancelled_task_is_not_created_and_missing_scope_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents

    monkeypatch.setattr(task_tools, "_token", AsyncMock(return_value="token"))
    monkeypatch.setattr(
        task_tools,
        "app_for_server",
        lambda name: SimpleNamespace(missing_scopes=[task_tools._TASKS_SCOPE]),
    )
    context = SimpleNamespace(session=SimpleNamespace(id="session-a"))
    result = await task_tools.request_google_task("Review alert", "", context)
    assert "Grant access" in result
    assert not task_tools.pending_for_session("local", "session-a")
    monkeypatch.setattr(task_tools, "app_for_server", lambda name: None)
    service = SimpleNamespace(
        get_session=AsyncMock(return_value=SimpleNamespace())
    )
    monkeypatch.setattr(documents, "get_session_service", lambda: service)
    await task_tools.request_google_task("Review alert", "", context)
    task = task_tools.pending_for_session("local", "session-a")[0]
    with TestClient(app) as client:
        base = f"/api/v1/tasks/pending/{task.id}"
        assert (
            client.post(
                f"{base}/cancel", json={"session_id": "session-a"}
            ).status_code
            == 200
        )
        assert (
            client.post(
                f"{base}/create",
                json={"session_id": "session-a", "revision": 0},
            ).status_code
            == 404
        )


@pytest.mark.asyncio
async def test_failed_task_creation_does_not_allow_automatic_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents, task_trial
    from workspace_mcp._google import GoogleApiError

    monkeypatch.setattr(
        task_tools, "tasks_token", AsyncMock(return_value="token")
    )
    api = MagicMock()
    api.__aenter__.return_value = api
    api.get = AsyncMock(return_value={"id": "default-list"})
    api.post = AsyncMock(side_effect=GoogleApiError(0, "connection lost"))
    monkeypatch.setattr(task_trial, "GoogleApi", lambda *args, **kwargs: api)
    service = SimpleNamespace(
        get_session=AsyncMock(return_value=SimpleNamespace())
    )
    monkeypatch.setattr(documents, "get_session_service", lambda: service)
    context = SimpleNamespace(session=SimpleNamespace(id="session-a"))
    await task_tools.request_google_task("Review alert", "", context)
    task = task_tools.pending_for_session("local", "session-a")[0]
    with TestClient(app) as client:
        url = f"/api/v1/tasks/pending/{task.id}/create"
        response = client.post(
            url, json={"session_id": "session-a", "revision": 0}
        )
        assert response.status_code == 502
        assert "Check Google Tasks before retrying" in response.json()["detail"]
        assert (
            client.post(
                url, json={"session_id": "session-a", "revision": 0}
            ).status_code
            == 404
        )
    api.post.assert_awaited_once()


@pytest.mark.asyncio
async def test_created_documents_are_session_scoped_and_safe() -> None:
    context = SimpleNamespace(session=SimpleNamespace(id="session-a"))
    await generated_files.create_word_document(
        "Notes", "First.\n\nSecond.", context
    )
    await generated_files.create_excel_document(
        "Budget", [["Item", "Cost"], ["Example", "=1+1"]], context
    )
    files = generated_files.files_for_session("local", "session-a")
    assert len(files) == 2
    assert generated_files.files_for_session("local", "session-b") == []
    assert (
        generated_files.file_for_session(files[0].id, "other", "session-a")
        is None
    )

    doc = Document(io.BytesIO(files[0].data))
    assert [paragraph.text for paragraph in doc.paragraphs] == [
        "Notes",
        "First.",
        "Second.",
    ]
    sheet = load_workbook(io.BytesIO(files[1].data)).active
    assert sheet is not None
    assert sheet["B2"].value == "=1+1"
    assert sheet["B2"].data_type == "s"


@pytest.mark.asyncio
async def test_download_requires_matching_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents

    service = SimpleNamespace(
        get_session=AsyncMock(return_value=SimpleNamespace())
    )
    monkeypatch.setattr(documents, "get_session_service", lambda: service)
    context = SimpleNamespace(session=SimpleNamespace(id="session-a"))
    await generated_files.create_word_document("Notes", "Hello", context)
    file = generated_files.files_for_session("local", "session-a")[0]
    with TestClient(app) as client:
        url = f"/api/v1/generated-files/{file.id}"
        assert (
            client.get(url, params={"session_id": "other"}).status_code == 404
        )
        response = client.get(url, params={"session_id": "session-a"})
        assert response.status_code == 200
        assert response.content == file.data
        assert response.headers["cache-control"] == "no-store"


@pytest.mark.asyncio
async def test_word_draft_review_is_session_scoped_and_changes_only_on_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents

    monkeypatch.setattr(
        documents,
        "get_session_service",
        lambda: SimpleNamespace(
            get_session=AsyncMock(return_value=SimpleNamespace())
        ),
    )
    context = SimpleNamespace(session=SimpleNamespace(id="session-word"))
    await generated_files.create_word_document("Original", "First.", context)
    await generated_files.create_excel_document("Sheet", [["A"]], context)
    files = generated_files.files_for_session("local", "session-word")
    word, spreadsheet = files
    with TestClient(app) as client:
        url = f"/api/v1/generated-files/{word.id}/draft"
        assert (
            client.get(url, params={"session_id": "other"}).status_code == 404
        )
        response = client.get(url, params={"session_id": "session-word"})
        assert response.json() == {"title": "Original", "content": "First."}
        assert response.headers["cache-control"] == "no-store"
        assert (
            client.get(
                f"/api/v1/generated-files/{spreadsheet.id}/draft",
                params={"session_id": "session-word"},
            ).status_code
            == 400
        )
        update = {
            "session_id": "session-word",
            "title": "Edited",
            "content": "New text.",
        }
        assert (
            client.put(url, json={**update, "session_id": "other"}).status_code
            == 404
        )
        assert (
            generated_files.file_for_session(
                word.id, "local", "session-word"
            ).data
            == word.data
        )
        assert client.put(url, json=update).status_code == 200
        result = client.get(
            f"/api/v1/generated-files/{word.id}",
            params={"session_id": "session-word"},
        )
        assert [
            p.text for p in Document(io.BytesIO(result.content)).paragraphs
        ] == ["Edited", "New text."]


@pytest.mark.asyncio
async def test_email_send_requires_one_time_user_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents

    monkeypatch.setattr(
        gmail_tools, "_token", AsyncMock(return_value="test-token")
    )
    sender = AsyncMock(
        return_value={"structuredContent": {"message_id": "sent"}}
    )
    monkeypatch.setattr(gmail_tools, "_call", sender)
    service = SimpleNamespace(
        get_session=AsyncMock(return_value=SimpleNamespace())
    )
    monkeypatch.setattr(documents, "get_session_service", lambda: service)
    context = SimpleNamespace(session=SimpleNamespace(id="session-a"))

    response = await gmail_tools.request_email_send(
        "recipient@example.test", "Test", "Hello", context
    )
    assert "not been sent" in response
    sender.assert_not_awaited()
    email = gmail_tools.pending_for_session("local", "session-a")[0]
    with TestClient(app) as client:
        url = f"/api/v1/gmail/pending/{email.id}/send"
        assert client.post(url, json={"session_id": "other"}).status_code == 404
        sender.assert_not_awaited()
        assert (
            client.post(url, json={"session_id": "session-a"}).status_code
            == 200
        )
        assert (
            client.post(url, json={"session_id": "session-a"}).status_code
            == 404
        )
    sender.assert_awaited_once_with(
        "send_message",
        {"to": "recipient@example.test", "subject": "Test", "body": "Hello"},
    )


@pytest.mark.asyncio
async def test_spoken_revision_updates_the_same_draft_and_rejects_stale_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents

    monkeypatch.setattr(gmail_tools, "_token", AsyncMock(return_value="token"))
    creator = AsyncMock(return_value={"structuredContent": {"draft_id": "d"}})
    monkeypatch.setattr(gmail_tools, "_call", creator)
    monkeypatch.setattr(
        documents,
        "get_session_service",
        lambda: SimpleNamespace(
            get_session=AsyncMock(return_value=SimpleNamespace())
        ),
    )
    context = SimpleNamespace(session=SimpleNamespace(id="draft-session"))
    await gmail_tools.create_gmail_draft(
        "a@example.test", "Original", "Hello", context
    )
    original = gmail_tools.pending_for_session("local", "draft-session")[0]
    result = await gmail_tools.revise_gmail_draft(
        context, draft_id=original.id, body="A more formal message"
    )
    assert "updated" in result.lower()
    (revised,) = gmail_tools.pending_for_session("local", "draft-session")
    assert revised.id == original.id
    assert (revised.to, revised.subject, revised.body, revised.revision) == (
        "a@example.test",
        "Original",
        "A more formal message",
        1,
    )
    creator.assert_not_awaited()
    with TestClient(app) as client:
        url = f"/api/v1/gmail/pending/{original.id}/draft"
        stale = client.post(
            url,
            json={
                "session_id": "draft-session",
                "to": "a@example.test",
                "subject": "Original",
                "body": "Hello",
                "revision": 0,
            },
        )
        assert stale.status_code == 409
        assert (
            client.get(
                "/api/v1/gmail/pending", params={"session_id": "draft-session"}
            ).json()[0]["revision"]
            == 1
        )
        assert (
            client.post(
                url, json={"session_id": "draft-session", "revision": 1}
            ).status_code
            == 200
        )
    creator.assert_awaited_once_with(
        "create_draft",
        {
            "to": "a@example.test",
            "subject": "Original",
            "body": "A more formal message",
        },
    )


def test_spoken_revision_tool_is_registered_with_user_facing_arguments() -> (
    None
):
    from app.agent import root_agent

    tool = next(
        tool
        for tool in root_agent.tools
        if getattr(tool, "name", "") == "revise_gmail_draft"
    )
    declaration = tool._get_declaration()
    assert declaration is not None
    schema = declaration.parameters_json_schema
    assert schema is not None
    assert "body" in schema["properties"]
    assert "tool_context" not in schema["properties"]


@pytest.mark.asyncio
async def test_concurrent_draft_requests_do_not_create_duplicate_reviews(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def delayed_token(_server):
        await asyncio.sleep(0)
        return "token"

    monkeypatch.setattr(gmail_tools, "_token", delayed_token)
    context = SimpleNamespace(session=SimpleNamespace(id="concurrent"))
    results = await asyncio.gather(
        gmail_tools.create_gmail_draft(
            "a@example.test", "One", "First", context
        ),
        gmail_tools.create_gmail_draft(
            "a@example.test", "Two", "Second", context
        ),
    )
    assert len(gmail_tools.pending_for_session("local", "concurrent")) == 1
    assert (
        sum("no new email was created" in result.lower() for result in results)
        == 1
    )


@pytest.mark.asyncio
async def test_spoken_revision_never_guesses_or_changes_another_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gmail_tools, "_token", AsyncMock(return_value="token"))
    first = SimpleNamespace(session=SimpleNamespace(id="first"))
    other = SimpleNamespace(session=SimpleNamespace(id="other"))
    await gmail_tools.create_gmail_draft(
        "a@example.test", "One", "First", first
    )
    blocked = await gmail_tools.create_gmail_draft(
        "b@example.test", "Two", "Second", first
    )
    assert "no new email was created" in blocked.lower()
    assert len(gmail_tools.pending_for_session("local", "first")) == 1
    await gmail_tools.create_gmail_draft(
        "b@example.test", "Two", "Second", first, separate=True
    )
    before = gmail_tools.pending_for_session("local", "first")
    assert (
        "which"
        in (await gmail_tools.revise_gmail_draft(first, body="New")).lower()
    )
    assert (
        "not found"
        in (
            await gmail_tools.revise_gmail_draft(
                other, draft_id=before[0].id, body="New"
            )
        ).lower()
    )
    assert gmail_tools.pending_for_session("local", "first") == before


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["send", "draft"])
async def test_email_edits_are_validated_and_applied_only_on_approval(
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    from app.api import documents

    monkeypatch.setattr(
        gmail_tools, "_token", AsyncMock(return_value="test-token")
    )
    call = AsyncMock(
        return_value={"structuredContent": {"message_id": "m", "draft_id": "d"}}
    )
    monkeypatch.setattr(gmail_tools, "_call", call)
    monkeypatch.setattr(
        documents,
        "get_session_service",
        lambda: SimpleNamespace(
            get_session=AsyncMock(return_value=SimpleNamespace())
        ),
    )
    context = SimpleNamespace(session=SimpleNamespace(id="session-edits"))
    if action == "send":
        await gmail_tools.request_email_send(
            "a@example.test", "Original", "Original", context
        )
    else:
        await gmail_tools.create_gmail_draft(
            "a@example.test", "Original", "Original", context
        )
    email = gmail_tools.pending_for_session("local", "session-edits")[0]
    with TestClient(app) as client:
        url = f"/api/v1/gmail/pending/{email.id}/{action}"
        invalid = client.post(
            url, json={"session_id": "session-edits", "body": "partial"}
        )
        assert invalid.status_code == 422
        call.assert_not_awaited()
        edits = {
            "to": "b@example.test",
            "subject": "Updated",
            "body": "Changed",
        }
        wrong = client.post(url, json={"session_id": "other", **edits})
        assert wrong.status_code == 404
        assert (
            client.post(
                url, json={"session_id": "session-edits", **edits}
            ).status_code
            == 200
        )
        assert (
            client.post(
                url, json={"session_id": "session-edits", **edits}
            ).status_code
            == 404
        )
    call.assert_awaited_once_with(
        "send_message" if action == "send" else "create_draft", edits
    )


@pytest.mark.asyncio
async def test_cancelled_email_cannot_be_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents

    monkeypatch.setattr(
        gmail_tools, "_token", AsyncMock(return_value="test-token")
    )
    sender = AsyncMock()
    monkeypatch.setattr(gmail_tools, "_call", sender)
    service = SimpleNamespace(
        get_session=AsyncMock(return_value=SimpleNamespace())
    )
    monkeypatch.setattr(documents, "get_session_service", lambda: service)
    context = SimpleNamespace(session=SimpleNamespace(id="session-a"))
    await gmail_tools.request_email_send(
        "a@example.test", "Test", "Hello", context
    )
    email = gmail_tools.pending_for_session("local", "session-a")[0]
    with TestClient(app) as client:
        base = f"/api/v1/gmail/pending/{email.id}"
        assert (
            client.post(
                f"{base}/cancel", json={"session_id": "session-a"}
            ).status_code
            == 200
        )
        assert (
            client.post(
                f"{base}/send", json={"session_id": "session-a"}
            ).status_code
            == 404
        )
    sender.assert_not_awaited()


@pytest.mark.asyncio
async def test_gmail_draft_requires_explicit_one_time_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents

    monkeypatch.setattr(
        gmail_tools, "_token", AsyncMock(return_value="test-token")
    )
    creator = AsyncMock(return_value={"structuredContent": {"draft_id": "d"}})
    monkeypatch.setattr(gmail_tools, "_call", creator)
    service = SimpleNamespace(
        get_session=AsyncMock(return_value=SimpleNamespace())
    )
    monkeypatch.setattr(documents, "get_session_service", lambda: service)
    context = SimpleNamespace(session=SimpleNamespace(id="session-a"))
    result = await gmail_tools.create_gmail_draft(
        "a@example.test", "Test", "Hello", context
    )
    assert "not been saved" in result
    creator.assert_not_awaited()
    email = gmail_tools.pending_for_session("local", "session-a")[0]
    with TestClient(app) as client:
        base = f"/api/v1/gmail/pending/{email.id}"
        assert (
            client.get(
                "/api/v1/gmail/pending", params={"session_id": "session-a"}
            ).json()[0]["action"]
            == "draft"
        )
        assert (
            client.post(
                f"{base}/draft", json={"session_id": "other"}
            ).status_code
            == 404
        )
        creator.assert_not_awaited()
        assert (
            client.post(
                f"{base}/draft", json={"session_id": "session-a"}
            ).status_code
            == 200
        )
        assert (
            client.post(
                f"{base}/draft", json={"session_id": "session-a"}
            ).status_code
            == 404
        )
    creator.assert_awaited_once_with(
        "create_draft",
        {"to": "a@example.test", "subject": "Test", "body": "Hello"},
    )


@pytest.mark.asyncio
async def test_cancelled_draft_cannot_be_saved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents

    monkeypatch.setattr(
        gmail_tools, "_token", AsyncMock(return_value="test-token")
    )
    creator = AsyncMock()
    monkeypatch.setattr(gmail_tools, "_call", creator)
    service = SimpleNamespace(
        get_session=AsyncMock(return_value=SimpleNamespace())
    )
    monkeypatch.setattr(documents, "get_session_service", lambda: service)
    context = SimpleNamespace(session=SimpleNamespace(id="session-a"))
    await gmail_tools.create_gmail_draft(
        "a@example.test", "Test", "Hello", context
    )
    email = gmail_tools.pending_for_session("local", "session-a")[0]
    with TestClient(app) as client:
        base = f"/api/v1/gmail/pending/{email.id}"
        assert (
            client.post(
                f"{base}/cancel", json={"session_id": "session-a"}
            ).status_code
            == 200
        )
        assert (
            client.post(
                f"{base}/draft", json={"session_id": "session-a"}
            ).status_code
            == 404
        )
    creator.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prepared", "chosen"), [("draft", "send"), ("send", "draft")]
)
async def test_one_review_card_can_be_saved_or_sent(
    monkeypatch: pytest.MonkeyPatch, prepared: str, chosen: str
) -> None:
    from app.api import documents

    monkeypatch.setattr(gmail_tools, "_token", AsyncMock(return_value="token"))
    call = AsyncMock(
        return_value={"structuredContent": {"message_id": "m", "draft_id": "d"}}
    )
    monkeypatch.setattr(gmail_tools, "_call", call)
    monkeypatch.setattr(
        documents,
        "get_session_service",
        lambda: SimpleNamespace(
            get_session=AsyncMock(return_value=SimpleNamespace())
        ),
    )
    context = SimpleNamespace(session=SimpleNamespace(id="one-card"))
    prepare = {
        "draft": gmail_tools.create_gmail_draft,
        "send": gmail_tools.request_email_send,
    }
    await prepare[prepared]("a@example.test", "Hi", "First", context)
    other = "send" if prepared == "draft" else "draft"
    again = await prepare[other]("a@example.test", "Hi", "First", context)
    assert "no new email was created" in again.lower()
    (email,) = gmail_tools.pending_for_session("local", "one-card")
    await gmail_tools.revise_gmail_draft(context, body="Revised")
    with TestClient(app) as client:
        url = f"/api/v1/gmail/pending/{email.id}/{chosen}"
        stale = client.post(url, json={"session_id": "one-card", "revision": 0})
        assert stale.status_code == 409
        assert (
            client.post(
                url, json={"session_id": "one-card", "revision": 1}
            ).status_code
            == 200
        )
    call.assert_awaited_once_with(
        "send_message" if chosen == "send" else "create_draft",
        {"to": "a@example.test", "subject": "Hi", "body": "Revised"},
    )


@pytest.mark.asyncio
async def test_send_failure_is_not_replayed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import documents

    monkeypatch.setattr(
        gmail_tools, "_token", AsyncMock(return_value="test-token")
    )
    sender = AsyncMock(
        return_value={"isError": True, "content": [{"text": "timeout"}]}
    )
    monkeypatch.setattr(gmail_tools, "_call", sender)
    service = SimpleNamespace(
        get_session=AsyncMock(return_value=SimpleNamespace())
    )
    monkeypatch.setattr(documents, "get_session_service", lambda: service)
    context = SimpleNamespace(session=SimpleNamespace(id="session-a"))
    await gmail_tools.request_email_send(
        "a@example.test", "Test", "Hello", context
    )
    email = gmail_tools.pending_for_session("local", "session-a")[0]
    with TestClient(app) as client:
        url = f"/api/v1/gmail/pending/{email.id}/send"
        response = client.post(url, json={"session_id": "session-a"})
        assert response.status_code == 502
        assert "Sent folder" in response.json()["detail"]
        assert (
            client.post(url, json={"session_id": "session-a"}).status_code
            == 404
        )
    sender.assert_awaited_once()
