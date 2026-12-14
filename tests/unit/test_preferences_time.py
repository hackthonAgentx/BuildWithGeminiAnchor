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

from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from app.voice import preferences


@pytest.mark.parametrize(
    ("hour", "expected"),
    [(0, "12:05 AM UTC"), (12, "12:05 PM UTC"), (13, "1:05 PM UTC")],
)
def test_runtime_preferences_format_time_portably(
    monkeypatch: pytest.MonkeyPatch, hour: int, expected: str
) -> None:
    now = datetime(2026, 1, 2, hour, 5, tzinfo=UTC)
    monkeypatch.setattr(
        preferences, "datetime", Mock(now=Mock(return_value=now))
    )
    monkeypatch.setattr(preferences, "user_timezone", lambda: ("UTC", UTC))
    monkeypatch.setattr(preferences, "user_settings", lambda: {})

    result = preferences.get_runtime_preferences()

    assert result["local_clock_short"] == expected
    assert (
        result["local_time_formatted"]
        == f"Friday, January 2, 2026 at {expected}"
    )
