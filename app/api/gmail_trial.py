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

"""User review and one-time approval for local Gmail sends."""

from dataclasses import replace

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from app.api.documents import _check_session, _local_only
from app.auth.identity import acting_user_id
from app.tools import gmail_tools
from app.tools.look_tools import LookError

router = APIRouter()


class EmailDecision(BaseModel):
    session_id: str
    revision: int | None = Field(default=None, ge=0)
    to: str | None = Field(default=None, min_length=1, max_length=500)
    subject: str | None = Field(default=None, min_length=1, max_length=500)
    body: str | None = Field(default=None, min_length=1, max_length=20_000)

    @model_validator(mode="after")
    def validate_changes(self) -> "EmailDecision":
        values = (self.to, self.subject, self.body)
        if any(value is not None for value in values):
            if any(value is None or not value.strip() for value in values):
                raise ValueError("Provide a recipient, subject, and message.")
        return self


def _edited(
    email: gmail_tools.PendingEmail, decision: EmailDecision
) -> gmail_tools.PendingEmail:
    if decision.to is None or decision.subject is None or decision.body is None:
        return email
    return replace(
        email, to=decision.to, subject=decision.subject, body=decision.body
    )


def _reject_stale(email_id: str, user_id: str, decision: EmailDecision) -> None:
    """Refuse approval of a version older than the latest spoken revision."""
    if decision.revision is None:
        return
    current = next(
        (
            email
            for email in gmail_tools.pending_for_session(
                user_id, decision.session_id
            )
            if email.id == email_id
        ),
        None,
    )
    if current is not None and current.revision != decision.revision:
        raise HTTPException(
            status_code=409,
            detail="The email changed. Review the latest version first.",
        )


@router.get("/gmail/pending")
async def list_pending_email(session_id: str) -> list[dict[str, str | int]]:
    _local_only()
    user_id = acting_user_id()
    await _check_session(user_id, session_id)
    return [
        {
            "id": email.id,
            "to": email.to,
            "subject": email.subject,
            "body": email.body,
            "action": email.action,
            "revision": email.revision,
        }
        for email in gmail_tools.pending_for_session(user_id, session_id)
    ]


@router.post("/gmail/pending/{email_id}/send")
async def send_pending_email(
    email_id: str, decision: EmailDecision
) -> dict[str, bool]:
    _local_only()
    user_id = acting_user_id()
    await _check_session(user_id, decision.session_id)
    _reject_stale(email_id, user_id, decision)
    # Any reviewed email can be sent or saved; the user picks on screen.
    email = gmail_tools.take_pending(email_id, user_id, decision.session_id)
    if email is None:
        raise HTTPException(
            status_code=404, detail="Email not found or expired."
        )
    email = _edited(email, decision)
    try:
        result = await gmail_tools._call(
            "send_message",
            {"to": email.to, "subject": email.subject, "body": email.body},
        )
    except LookError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if result.get("isError") or not result.get("structuredContent", {}).get(
        "message_id"
    ):
        raise HTTPException(
            status_code=502,
            detail=(
                "Could not confirm sending. Check Gmail's Sent folder before retrying. "
                + gmail_tools._result(result)
            ),
        )
    return {"sent": True}


@router.post("/gmail/pending/{email_id}/draft")
async def save_pending_draft(
    email_id: str, decision: EmailDecision
) -> dict[str, bool]:
    _local_only()
    user_id = acting_user_id()
    await _check_session(user_id, decision.session_id)
    _reject_stale(email_id, user_id, decision)
    email = gmail_tools.take_pending(email_id, user_id, decision.session_id)
    if email is None:
        raise HTTPException(
            status_code=404, detail="Draft not found or expired."
        )
    email = _edited(email, decision)
    try:
        result = await gmail_tools._call(
            "create_draft",
            {"to": email.to, "subject": email.subject, "body": email.body},
        )
    except LookError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if result.get("isError") or not result.get("structuredContent", {}).get(
        "draft_id"
    ):
        raise HTTPException(
            status_code=502,
            detail=(
                "Could not confirm saving. Check Gmail's Drafts before retrying. "
                + gmail_tools._result(result)
            ),
        )
    return {"saved": True}


@router.post("/gmail/pending/{email_id}/cancel")
async def cancel_pending_email(
    email_id: str, decision: EmailDecision
) -> dict[str, bool]:
    _local_only()
    user_id = acting_user_id()
    await _check_session(user_id, decision.session_id)
    if gmail_tools.take_pending(email_id, user_id, decision.session_id) is None:
        raise HTTPException(
            status_code=404, detail="Email not found or expired."
        )
    return {"cancelled": True}
