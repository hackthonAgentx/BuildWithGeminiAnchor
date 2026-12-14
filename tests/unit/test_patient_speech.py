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

import pytest

from app.voice.patient_speech import PatientSpeech, limit_spoken_text
from app.voice.voice_mode import cascade_model


def test_limit_preserves_short_text_and_bounds_long_responses():
    assert limit_spoken_text("Hello. Welcome.") == "Hello. Welcome."
    assert limit_spoken_text("First. Second! Third?") == "First. Second!"
    assert len(limit_spoken_text(" ".join(["word"] * 50)).split()) == 35


@pytest.mark.asyncio
async def test_synthesizer_receives_only_limited_text():
    seen = []

    async def source():
        yield "First. Second."
        yield " Third must not be spoken."

    class FakeSynth:
        async def __call__(self, text, *, cancel):
            async for chunk in text:
                seen.append(chunk)
            yield "audio"

    output = [
        event
        async for event in PatientSpeech(FakeSynth())(
            source(), cancel=asyncio.Event()
        )
    ]
    assert output == ["audio"]
    assert seen == ["First. Second."]


def test_patient_cascade_sets_grace_and_bounded_synthesizer():
    model = cascade_model("Aoede", 3000)
    assert model.stt._silence_duration_ms == 3000
    assert isinstance(model.tts, PatientSpeech)
