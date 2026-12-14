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

"""Bound spoken text before it reaches the speech synthesizer."""

import asyncio
import re
from collections.abc import AsyncGenerator, AsyncIterator

from google.adk.live import LiveEgress

_SENTENCE_END = re.compile(r"[.!?\u3002\uff01\uff1f]+")
_WORD = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*", re.UNICODE)


def limit_spoken_text(text: str) -> str:
    """Keep at most two sentence endings and 35 word-like tokens."""
    text = text.strip()
    ends = list(_SENTENCE_END.finditer(text))
    if len(ends) >= 2:
        text = text[: ends[1].end()]
    words = list(_WORD.finditer(text))
    if len(words) > 35:
        text = text[: words[34].end()].rstrip() + "."
    return text


class PatientSpeech(LiveEgress):
    """Wait for a complete turn before limiting and synthesizing it."""

    def __init__(self, delegate: LiveEgress) -> None:
        self._delegate = delegate

    async def __call__(
        self, text: AsyncIterator[str], *, cancel: asyncio.Event
    ) -> AsyncGenerator:
        parts = []
        async for part in text:
            if cancel.is_set():
                return
            parts.append(part)
        limited = limit_spoken_text("".join(parts))
        if not limited or cancel.is_set():
            return

        async def bounded() -> AsyncIterator[str]:
            yield limited

        async for event in self._delegate(bounded(), cancel=cancel):
            yield event
