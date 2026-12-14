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

"""Unit tests for the live agent wiring, grounding tools, Vertex AI default, and latency logging."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from google.adk.utils.env_utils import is_enterprise_mode_enabled
from google.genai import types

from app.agent import root_agent
from app.app_utils import timing
from app.app_utils.markdown import plain_text
from app.app_utils.timing import log_latency
from app.auth import env_store
from app.context_cards import active_context_cards
from app.tools import grounding_tools
from app.tools.grounding_tools import (
    GROUNDING_MODEL,
    Grounded,
    _source,
    search_maps_grounded,
    search_web_grounded,
)


def test_slow_tools_ack_silently():
    """Slow tools send a SILENT pending ack, including direct grounding."""
    tool_map = {
        getattr(t, "name", getattr(t, "__name__", "")): t
        for t in (root_agent.tools or [])
    }
    for name in (
        "start_thread",
        "message_thread",
        "approve",
        "cancel_thread",
        "publish_thread",
        "search_web_grounded",
        "search_maps_grounded",
        "research_topic",
        "plan_with_specialists",
    ):
        assert (
            getattr(tool_map[name], "response_scheduling", None)
            == types.FunctionResponseScheduling.SILENT
        )
    for delegated in (
        "calendar_events",
        "gmail_messages",
        "drive_files",
        "github_operations",
        "spotify_playback",
    ):
        assert delegated not in tool_map


def test_everyday_tasks_use_direct_gemini_tools():
    from app.voice.instruction import _routing

    tool_map = {
        getattr(tool, "name", getattr(tool, "__name__", "")): tool
        for tool in root_agent.tools
    }
    for name in (
        "search_web_grounded",
        "search_maps_grounded",
        "research_topic",
        "plan_with_specialists",
        "analyze_document",
        "create_word_document",
        "create_excel_document",
        "search_gmail",
        "read_gmail_thread",
        "list_google_tasks",
        "request_google_task",
        "request_google_task_deletion",
        "request_email_send",
    ):
        assert name in tool_map
    instruction = _routing()
    assert "Do not use `start_thread` for these tasks." in instruction
    assert "EVERYDAY TASKS WITH GEMINI" in instruction
    assert "Sources appear on screen; never invent citations" in instruction
    assert "review checks the plan" in instruction
    assert "see their descriptions in Settings under Agents" in instruction
    assert "use `plan_with_specialists`, not `research_topic`" in instruction
    assert "Only repository work that needs editing files" in instruction
    assert "everything factual goes to the computer" not in instruction


@pytest.mark.asyncio
async def test_grounding_tools(monkeypatch: pytest.MonkeyPatch):
    assert GROUNDING_MODEL == "gemini-3.5-flash-lite"

    async def _fake_specialist(_agent, prompt: str) -> Grounded:
        return Grounded(
            f"Grounded answer for: {prompt}.",
            [
                {
                    "title": "ADK docs",
                    "url": "https://a.dev/1",
                    "domain": "a.dev",
                },
                {
                    "title": "ADK guide",
                    "url": "https://a.dev/2",
                    "domain": "a.dev",
                },
                {"title": "Bookworm", "url": "https://maps.google.com/?cid=7"},
            ],
        )

    monkeypatch.setattr(
        "app.tools.grounding_tools._run_specialist", _fake_specialist
    )
    assert (
        "Grounded answer for: ADK documentation"
        in await search_web_grounded("ADK documentation")
    )
    search = _card_context()
    assert [s["url"] for s in search["items"]] == [
        "https://a.dev/1",
        "https://maps.google.com/?cid=7",
    ]
    assert search["meta"]["search_url"].endswith("q=ADK+documentation")

    assert (
        "Grounded answer for: library near Mountain View"
        in await search_maps_grounded("library", "Mountain View")
    )
    place = _card_context()["items"][-1]
    assert place == {
        "name": "Bookworm",
        "url": "https://maps.google.com/?cid=7",
        "summary": "",
    }

    async def _failing_specialist(_agent, _prompt: str) -> Grounded:
        raise RuntimeError("Upstream grounding quota exceeded")

    monkeypatch.setattr(
        "app.tools.grounding_tools._run_specialist", _failing_specialist
    )
    web_err = await search_web_grounded("latest python release")
    assert "could not complete the request" in web_err
    assert "Upstream grounding quota" not in web_err
    assert "RuntimeError" not in web_err
    maps_err = await search_maps_grounded("coffee shops", "Austin")
    assert "could not complete the request" in maps_err
    assert "Upstream grounding quota" not in maps_err
    assert "RuntimeError" not in maps_err


def _card_context() -> dict:
    (card,) = active_context_cards()
    return card["dataModel"]["context"]


@pytest.mark.asyncio
async def test_preparation_and_research_precede_planning_and_review(
    monkeypatch: pytest.MonkeyPatch,
):
    started: set[str] = set()
    both_started = asyncio.Event()
    completed: list[str] = []

    async def specialist(agent, prompt: str) -> Grounded:
        name = agent.name
        if name in {"preparation_specialist", "research_specialist"}:
            assert prompt == "Plan an accessible event"
            started.add(name)
            if len(started) == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=1)
            completed.append(name)
            if name == "preparation_specialist":
                return Grounded("Preparation steps", [])
            return Grounded(
                "Grounded finding",
                [{"title": "Source", "url": "https://example.org"}],
            )
        inputs = json.loads(prompt)
        assert inputs["user_request"] == "Plan an accessible event"
        assert inputs["preparation"] == "Preparation steps"
        assert inputs["research"].endswith("Grounded finding")
        assert "sources may not support every detail" in inputs["research"]
        if name == "planning_specialist":
            assert set(completed) == {
                "preparation_specialist",
                "research_specialist",
            }
            completed.append(name)
            return Grounded("Draft plan", [])
        assert name == "review_specialist"
        assert completed[-1] == "planning_specialist"
        assert inputs["plan"] == "Draft plan"
        completed.append(name)
        return Grounded("Check the date", [])

    monkeypatch.setattr(grounding_tools, "_run_specialist", specialist)
    result = await asyncio.wait_for(
        grounding_tools.plan_with_specialists(
            "Plan an accessible event", research=True
        ),
        timeout=2,
    )
    assert "Preparation:\nPreparation steps" in result
    assert "Research:\nSearch-grounded summary" in result
    assert "sources may not support every detail" in result
    assert "Plan:\nDraft plan" in result
    assert "Review:\nCheck the date" in result
    assert _card_context()["items"][0]["url"] == "https://example.org"


@pytest.mark.asyncio
async def test_specialist_selection_and_partial_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    called = []

    async def specialist(agent, _prompt: str) -> Grounded:
        called.append(agent.name)
        if agent is grounding_tools._research_specialist:
            raise RuntimeError("quota exceeded")
        if agent is grounding_tools._planning_specialist:
            assert json.loads(_prompt)["research"] in (
                "",
                "Research failed; do not claim it succeeded.",
            )
        return Grounded(f"{agent.name} output", [])

    monkeypatch.setattr(grounding_tools, "_run_specialist", specialist)
    result = await grounding_tools.plan_with_specialists("Plan my day", False)
    assert called == [
        "preparation_specialist",
        "planning_specialist",
        "review_specialist",
    ]
    assert "planning_specialist output" in result

    called.clear()
    result = await grounding_tools.plan_with_specialists("Plan an event", True)
    assert set(called) == {
        "preparation_specialist",
        "research_specialist",
        "planning_specialist",
        "review_specialist",
    }
    assert "planning_specialist output" in result
    assert "Research failed" in result
    assert "quota exceeded" not in result
    assert "could not be completed" in await grounding_tools.research_topic(
        "Research a topic"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", ["planning_specialist", "review_specialist"])
async def test_plan_and_review_failures_are_reported(
    monkeypatch: pytest.MonkeyPatch, failed: str
):
    called = []

    async def specialist(agent, _prompt: str) -> Grounded:
        called.append(agent.name)
        if agent.name == failed:
            raise RuntimeError("quota exceeded")
        return Grounded("Available result", [])

    monkeypatch.setattr(grounding_tools, "_run_specialist", specialist)
    result = await grounding_tools.plan_with_specialists("Plan my day", False)
    if failed == "planning_specialist":
        assert "Planning failed" in result
        assert "Review was not run" in result
        assert "review_specialist" not in called
    else:
        assert "Plan:\nAvailable result" in result
        assert "Review failed" in result
    assert "quota exceeded" not in result


@pytest.mark.asyncio
async def test_empty_preparation_is_visible_to_planning_and_user(
    monkeypatch: pytest.MonkeyPatch,
):
    async def specialist(agent, prompt: str) -> Grounded:
        if agent is grounding_tools._preparation_specialist:
            return Grounded("No results found.", [])
        inputs = json.loads(prompt)
        assert inputs["preparation"] == "Preparation returned no results."
        return Grounded("Available result", [])

    monkeypatch.setattr(grounding_tools, "_run_specialist", specialist)
    result = await grounding_tools.plan_with_specialists("Plan my day", False)
    assert "Preparation returned no results." in result
    assert "Plan:\nAvailable result" in result
    assert "Review:\nAvailable result" in result


@pytest.mark.asyncio
async def test_research_alone_and_empty_requests(
    monkeypatch: pytest.MonkeyPatch,
):
    called = []

    async def specialist(agent, _prompt: str) -> Grounded:
        called.append(agent.name)
        return Grounded("Finding", [])

    monkeypatch.setattr(grounding_tools, "_run_specialist", specialist)
    result = await grounding_tools.research_topic("Research a topic")
    assert "Finding" in result
    assert "unverified" in result
    assert called == ["research_specialist"]
    assert "empty" in await grounding_tools.research_topic(" ")
    assert "empty" in await grounding_tools.plan_with_specialists("", True)
    assert called == ["research_specialist"]


def test_grounding_sources_come_from_web_and_maps_chunks():
    web = types.GroundingChunk(
        web=types.GroundingChunkWeb(uri="https://x.dev/a", title="x.dev")
    )
    place = types.GroundingChunk(
        maps=types.GroundingChunkMaps(
            uri="https://maps/1", title="Cafe", text="Cozy"
        )
    )
    assert _source(web) == {
        "title": "x.dev",
        "url": "https://x.dev/a",
        "domain": "x.dev",
    }
    assert _source(place) == {
        "title": "Cafe",
        "url": "https://maps/1",
        "summary": "Cozy",
    }
    assert _source(types.GroundingChunk()) is None


MARKDOWN_ANSWER = (
    "Here are a few ramen spots:\n"
    "* **Ramen DANBO** at [1222 E Pine St](https://maps.google.com/?cid=1) "
    "is open until 11 PM [1, 2].\n"
    "2. *Menya Muso* (https://menya.example) has a 4.3-star rating [1.33]."
)
PLAIN_ANSWER = (
    "Here are a few ramen spots: Ramen DANBO at 1222 E Pine St is open until "
    "11 PM. Menya Muso has a 4.3-star rating."
)


def test_plain_text_strips_bullets_emphasis_and_links_but_keeps_identifiers():
    assert plain_text(MARKDOWN_ANSWER) == PLAIN_ANSWER
    assert plain_text("Set _DATABASE_URL_ in `test_retry.py`.") == (
        "Set DATABASE_URL in test_retry.py."
    )


@pytest.mark.asyncio
async def test_specialist_answers_reach_voice_and_card_without_markdown(
    monkeypatch: pytest.MonkeyPatch,
):
    class _Runner:
        async def run_async(self, **_):
            yield SimpleNamespace(
                content=types.Content(
                    role="model", parts=[types.Part(text=MARKDOWN_ANSWER)]
                ),
                grounding_metadata=None,
            )

    agent = grounding_tools._maps_specialist
    monkeypatch.setitem(grounding_tools._runners, agent.name, _Runner())
    answer, _ = await grounding_tools._run_specialist(agent, "ramen")
    assert answer == PLAIN_ANSWER


@pytest.mark.asyncio
async def test_research_preserves_card_structure_but_voice_gets_plain_text(
    monkeypatch: pytest.MonkeyPatch,
):
    class _Runner:
        async def run_async(self, **_):
            yield SimpleNamespace(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            text="## Findings\n- **Access:** Step-free.\n"
                            "## Unverified\n- Check current opening hours."
                        )
                    ],
                ),
                grounding_metadata=None,
            )

    agent = grounding_tools._research_specialist
    monkeypatch.setitem(grounding_tools._runners, agent.name, _Runner())
    answer = await grounding_tools.research_topic("Research the venue")
    assert "Findings Access: Step-free." in answer
    assert "##" not in answer and "**" not in answer
    card = _card_context()
    assert card["meta"]["research"] is True
    assert card["bullets"][0].startswith("## Findings\n- **Access:**")
    assert "\n## Unverified\n" in card["bullets"][0]


# ---- Vertex AI (Enterprise) default -----------------------------------------


@pytest.fixture
def default_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    """`load_dotenv_defaults()` reading `tmp_path/.env` as the default `.env`.

    The whole process environment is restored afterwards, since `.env.example`
    fills every key it has a default for.
    """
    path = tmp_path / ".env"
    monkeypatch.setattr(env_store, "DEFAULT_DOTENV_PATH", path)
    with mock.patch.dict(os.environ):
        for key in (
            "GOOGLE_GENAI_USE_ENTERPRISE",
            "GOOGLE_GENAI_USE_VERTEXAI",
            "VOICE_AGENT_DOTENV_PATH",
            "GOOGLE_CLOUD_PROJECT",
            "APP_URL",
            "LIVE_VOICE_NAME",
        ):
            os.environ.pop(key, None)
        os.environ["VOICE_AGENT_LOAD_DOTENV"] = "1"
        yield path


def test_vertex_ai_is_the_default_when_dotenv_omits_it(
    default_dotenv: Path,
) -> None:
    default_dotenv.write_text("LIVE_VOICE_NAME=Puck\n")

    env_store.load_dotenv_defaults()

    assert os.environ["GOOGLE_GENAI_USE_ENTERPRISE"] == "true"
    assert is_enterprise_mode_enabled()
    assert os.environ["LIVE_VOICE_NAME"] == "Puck"


def test_an_explicit_value_is_kept(default_dotenv: Path) -> None:
    default_dotenv.write_text("GOOGLE_GENAI_USE_ENTERPRISE=false\n")

    env_store.load_dotenv_defaults()

    assert os.environ["GOOGLE_GENAI_USE_ENTERPRISE"] == "false"
    assert not is_enterprise_mode_enabled()


def test_blank_and_placeholder_defaults_stay_unset(
    default_dotenv: Path,
) -> None:
    default_dotenv.write_text("")

    env_store.load_dotenv_defaults()

    assert "GOOGLE_CLOUD_PROJECT" not in os.environ
    assert "APP_URL" not in os.environ


# ---- latency logging --------------------------------------------------------


def test_log_latency_logs_the_phase_fields_and_elapsed_seconds(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    clock = iter([10.0, 13.8125])
    monkeypatch.setattr(timing.time, "perf_counter", lambda: next(clock))

    with caplog.at_level("INFO", logger="app.latency"):
        with log_latency("specialist", model="m") as fields:
            fields["sources"] = 3

    (record,) = caplog.records
    assert record.levelname == "INFO"
    assert (
        record.getMessage()
        == "latency phase=specialist model=m sources=3 elapsed_s=3.812"
    )
    assert record.latency == {  # type: ignore[attr-defined]
        "phase": "specialist",
        "model": "m",
        "sources": 3,
        "elapsed_s": 3.812,
    }


def test_log_latency_still_logs_when_the_block_fails(
    caplog: pytest.LogCaptureFixture,
):
    with caplog.at_level("INFO", logger="app.latency"):
        with pytest.raises(RuntimeError), log_latency("tool", tool="lookup"):
            raise RuntimeError("boom")

    (record,) = caplog.records
    assert record.latency["ok"] is False  # type: ignore[attr-defined]
    assert "phase=tool tool=lookup elapsed_s=" in record.getMessage()
