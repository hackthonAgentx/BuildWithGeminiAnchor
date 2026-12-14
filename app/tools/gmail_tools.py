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

"""Local Gmail tools and explicit, one-use send approval."""

from __future__ import annotations

import json
import secrets
import time
from dataclasses import dataclass, replace
from typing import Any, Literal

from google.adk.tools import ToolContext

from app.app_utils.http_client import default_http_transport
from app.auth.identity import acting_user_id
from app.auth.providers import is_remote_deployment
from app.tools.look_tools import LookError, _token
from workspace_mcp import gmail
from workspace_mcp._google import GoogleApi

_TTL_SECONDS = 300
_MAX_PENDING = 20
_pending: dict[str, PendingEmail] = {}


@dataclass(frozen=True)
class PendingEmail:
    id: str
    user_id: str
    session_id: str
    to: str
    subject: str
    body: str
    expires_at: float
    action: Literal["send", "draft"]
    revision: int = 0


def _prune() -> None:
    now = time.monotonic()
    for key in [
        key for key, email in _pending.items() if email.expires_at <= now
    ]:
        del _pending[key]


def pending_for_session(user_id: str, session_id: str) -> list[PendingEmail]:
    _prune()
    return [
        email
        for email in _pending.values()
        if email.user_id == user_id and email.session_id == session_id
    ]


def take_pending(
    email_id: str, user_id: str, session_id: str
) -> PendingEmail | None:
    _prune()
    email = _pending.get(email_id)
    if email and email.user_id == user_id and email.session_id == session_id:
        return _pending.pop(email_id)
    return None


async def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    token = await _token(gmail.server)
    async with GoogleApi(token, transport=default_http_transport()) as api:
        return await gmail.server.call_tool(name, args, api=api)


def _result(result: dict[str, Any]) -> str:
    if result.get("isError"):
        return "Gmail could not complete the request: " + "".join(
            item.get("text", "") for item in result.get("content", [])
        )
    return json.dumps(result.get("structuredContent", {}), ensure_ascii=False)


async def search_gmail(query: str) -> str:
    """Search Gmail and return matching thread IDs and summaries.

    Args:
        query: Gmail search terms, or an empty string for recent messages.
    """
    if is_remote_deployment():
        return "This Gmail trial is available only locally."
    try:
        return _result(
            await _call("search_threads", {"query": query, "max_results": 10})
        )
    except LookError as exc:
        return str(exc)


async def read_gmail_thread(thread_id: str) -> str:
    """Read an email thread after finding its ID with search_gmail.

    Args:
        thread_id: Gmail thread ID returned by a search.
    """
    if is_remote_deployment():
        return "This Gmail trial is available only locally."
    try:
        return _result(await _call("get_thread", {"thread_id": thread_id}))
    except LookError as exc:
        return str(exc)


async def create_gmail_draft(
    to: str,
    subject: str,
    body: str,
    tool_context: ToolContext,
    separate: bool = False,
) -> str:
    """Prepare a Gmail draft for on-screen approval before it is saved.

    Args:
        to: Recipient email address.
        subject: Email subject.
        body: Complete plain-text message.
        separate: True only when the user explicitly wants another draft.
    """
    if is_remote_deployment():
        return "This Gmail trial is available only locally."
    return await _request_email(
        to, subject, body, tool_context, "draft", separate=separate
    )


async def revise_gmail_draft(
    tool_context: ToolContext,
    draft_id: str = "",
    to: str = "",
    subject: str = "",
    body: str = "",
) -> str:
    """Revise an unsaved email already awaiting on-screen review.

    Only provide fields the user wants changed. This does not save or send it.

    Args:
        draft_id: Pending email ID, or empty when only one email is pending.
        to: Replacement recipient, or empty to leave it unchanged.
        subject: Replacement subject, or empty to leave it unchanged.
        body: Complete replacement message, or empty to leave it unchanged.
    """
    if is_remote_deployment():
        return "This Gmail trial is available only locally."
    drafts = pending_for_session(acting_user_id(), tool_context.session.id)
    if draft_id:
        drafts = [email for email in drafts if email.id == draft_id]
    if not drafts:
        return "The pending email was not found or has expired."
    if len(drafts) != 1:
        return "More than one email is pending. Ask which one to revise."
    changes = {
        name: value
        for name, value in (("to", to), ("subject", subject), ("body", body))
        if value.strip()
    }
    if not changes:
        return "Provide at least one changed draft field."
    if len(to) > 500 or len(subject) > 500 or len(body) > 20_000:
        return "The email is too long to prepare."
    email = drafts[0]
    _pending[email.id] = replace(
        email,
        **changes,
        revision=email.revision + 1,
        expires_at=time.monotonic() + _TTL_SECONDS,
    )
    return (
        f"Updated the existing on-screen email (pending email ID: {email.id}). "
        "It has not been saved or sent. Ask the user to review it and choose "
        "Save draft or Send email on screen."
    )


async def request_email_send(
    to: str,
    subject: str,
    body: str,
    tool_context: ToolContext,
    separate: bool = False,
) -> str:
    """Prepare an email for the user to review and approve on screen.

    Args:
        to: Recipient email address.
        subject: Email subject.
        body: Complete plain-text message.
        separate: True only when the user explicitly wants another email.
    """
    return await _request_email(
        to, subject, body, tool_context, "send", separate=separate
    )


async def _request_email(
    to: str,
    subject: str,
    body: str,
    tool_context: ToolContext,
    action: Literal["send", "draft"],
    separate: bool = False,
) -> str:
    if is_remote_deployment():
        return "This Gmail trial is available only locally."
    if not to.strip() or not subject.strip() or not body.strip():
        return "A recipient, subject, and message are required."
    if len(to) > 500 or len(subject) > 500 or len(body) > 20_000:
        return "The email is too long to prepare."
    try:
        await _token(gmail.server)
    except LookError as exc:
        return str(exc)
    _prune()
    # One review card per email: the card offers both Save draft and Send email.
    if not separate and pending_for_session(
        acting_user_id(), tool_context.session.id
    ):
        return (
            "An email is already awaiting review on screen, where the user can "
            "choose Save draft or Send email. If the user wants to change it, "
            "use revise_gmail_draft; if they explicitly want a separate email, "
            "call this tool again with separate=true. If unclear, ask the "
            "user. No new email was created."
        )
    if len(_pending) >= _MAX_PENDING:
        return "Too many emails are awaiting review. Try again later."
    email = PendingEmail(
        id=secrets.token_urlsafe(24),
        user_id=acting_user_id(),
        session_id=tool_context.session.id,
        to=to,
        subject=subject,
        body=body,
        expires_at=time.monotonic() + _TTL_SECONDS,
        action=action,
    )
    _pending[email.id] = email
    if action == "draft":
        return (
            "The Gmail draft has not been saved. Ask the user to review it "
            "and choose Save draft, Send email, or Cancel on screen. "
            f"Pending email ID: {email.id}."
        )
    return (
        "The email has not been sent. Ask the user to review it and choose "
        "Send email, Save draft, or Cancel on screen. "
        f"Pending email ID: {email.id}."
    )
