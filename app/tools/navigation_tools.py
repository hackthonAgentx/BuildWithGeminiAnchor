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

"""The `navigate` voice tool: opens home, a project, a thread, or a connected app's page.

The UI watches `/run_live` for `navigate` tool calls and switches
the stage on the spot; `set_focus` updates `OPEN ON SCREEN` server-side so follow-up
turns resolve pronouns ("this", "it") to what was opened.
"""

from __future__ import annotations

from google.adk.tools import ToolContext

from app.auth.identity import acting_user_id
from app.auth.providers import configured_apps
from app.context_cards import active_context_cards, dismiss_context_card
from app.projects import project_thread
from app.threads.registry import get_thread_registry
from app.tools import document_tools, generated_files, gmail_tools, task_tools
from app.voice.focus import set_focus


async def clear_screen(tool_context: ToolContext) -> dict[str, bool]:
    """Clear the screen and discard this session's temporary files and reviews.

    Only call when the user explicitly asks to clear the screen. This does not
    delete Google data or saved conversation history.
    """
    user_id = acting_user_id()
    session_id = tool_context.session.id
    for email in gmail_tools.pending_for_session(user_id, session_id):
        gmail_tools.take_pending(email.id, user_id, session_id)
    for task in task_tools.pending_for_session(user_id, session_id):
        task_tools.take_pending(task.id, user_id, session_id)
    for deletion in task_tools.pending_deletions_for_session(
        user_id, session_id
    ):
        task_tools.take_pending_deletion(deletion.id, user_id, session_id)
    generated_files.discard_for_session(user_id, session_id)
    document_tools.clear_session(user_id, session_id)
    for card in active_context_cards():
        dismiss_context_card(card["surfaceId"])
    set_focus(view="home", notify=False)
    return {"ok": True}


async def discard_pending_review(
    kind: str,
    tool_context: ToolContext,
    review_id: str = "",
    title: str = "",
) -> dict[str, str | bool]:
    """Discard one pending task or email review without changing Google data.

    Args:
        kind: "task", "email", or "task deletion".
        review_id: Exact pending review ID when known.
        title: Exact task title or email subject, when needed to identify it.
    """
    user_id = acting_user_id()
    session_id = tool_context.session.id
    category = kind.strip().lower()
    if category == "task":
        reviews = task_tools.pending_for_session(user_id, session_id)
        candidates = [(task.id, task.title) for task in reviews]
    elif category == "email":
        emails = gmail_tools.pending_for_session(user_id, session_id)
        candidates = [(email.id, email.subject) for email in emails]
    elif category == "task deletion":
        deletions = task_tools.pending_deletions_for_session(
            user_id, session_id
        )
        candidates = [(deletion.id, deletion.title) for deletion in deletions]
    else:
        return {
            "ok": False,
            "message": "Specify a task, email, or task deletion review.",
        }
    if review_id:
        candidates = [item for item in candidates if item[0] == review_id]
    if title.strip():
        candidates = [
            item
            for item in candidates
            if item[1].strip().casefold() == title.strip().casefold()
        ]
    if not candidates:
        return {"ok": False, "message": "That pending review was not found."}
    if len(candidates) != 1:
        return {
            "ok": False,
            "message": "More than one review matches. Ask which one to discard.",
        }
    selected_id = candidates[0][0]
    if category == "task":
        task_tools.take_pending(selected_id, user_id, session_id)
    elif category == "email":
        gmail_tools.take_pending(selected_id, user_id, session_id)
    else:
        task_tools.take_pending_deletion(selected_id, user_id, session_id)
    return {"ok": True, "kind": category, "id": selected_id}


async def navigate(
    target: str = "home",
    project: str = "",
    thread_id: str = "",
    app: str = "",
) -> str:
    """Open home, a project, a thread, or a connected app's Connect page on screen.

    Args:
        target: 'home', 'project', 'thread', or 'app'.
        project: For 'project': its folder ('projects/<slug>', 'code/<repo>', 'scratch/<slug>').
        thread_id: For 'thread': its ID.
        app: For 'app': its ID ('google_workspace', 'github').
    """
    kind = target.strip().lower() or "home"
    chosen = (thread_id or project).strip()
    if kind == "home":
        set_focus(view="home", notify=False)
        return "Showing home."
    if kind in ("thread", "project"):
        if chosen:
            handle = await get_thread_registry().get(chosen)
            if handle is not None:
                set_focus(
                    view="thread",
                    project=handle.project,
                    thread_id=handle.thread_id,
                    notify=False,
                )
                return (
                    f"Opened {handle.title} ({handle.thread_id}) in {handle.project} — "
                    f"status: {handle.status}."
                )
        found = await project_thread(chosen)
        if found is None:
            return f"Couldn't open thread {chosen!r}: no such project. Use list_projects or YOUR WORK for the ID."
        set_focus(view="project", project=chosen, notify=False)
        return (
            f"Opened {found['project']['title']} ({chosen}). Use the catch-up line to say "
            f"where it stands in one sentence.\n{found['voice_context']}"
        )
    if kind == "app":
        known = {a.name: a for a in configured_apps()}
        if app not in known:
            return f"Couldn't open app {app!r}: choose from {', '.join(known)}."
        return f"Opened {known[app].display_name} on screen so the user can connect it."
    return f"Unknown navigation target {target!r}: use 'home', 'thread', 'project', or 'app'."
