"""A malformed ``<tool_call>`` from the model must be reported back to it.

The harness retries up to three times on a tool-call error. For the
retry to be useful the next prompt has to tell the model what was wrong
with its last reply, and the user turn that produced the bad reply must
not be sent (and stored) a second time.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from magentic_ui.agents.web_surfer.fara._fara_qwen3 import (
    FaraQwen3Agent,
    FaraQwen3AgentState,
    ToolCallParseError,
)
from magentic_ui.agents.web_surfer.fara._fara_web_surfer import FaraWebSurfer
from magentic_ui.agents.web_surfer.fara._types import (
    BrowserEnvironment,
    LLMMessage,
)


def _minimal_png() -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (100, 100), "white").save(buf, format="PNG")
    return buf.getvalue()


def _build(responses: list[str]) -> tuple[FaraWebSurfer, list[list[LLMMessage]]]:
    surfer = FaraWebSurfer(
        model_client_config={"api_key": "test", "base_url": "http://x"},
        max_rounds=5,
    )
    agent = FaraQwen3Agent(
        client_config={"api_key": "test", "base_url": "http://x"},
        max_rounds=5,
    )
    agent._state = FaraQwen3AgentState(
        chat_history=[LLMMessage(role="user", content="initial task")]
    )
    sent: list[list[LLMMessage]] = []
    replies = iter(responses)

    async def fake_call(
        history: list[LLMMessage], extra_create_args: Any = None
    ) -> str:
        sent.append(list(history))
        return next(replies)

    agent._make_model_call = fake_call  # type: ignore[method-assign]
    env = AsyncMock(spec=BrowserEnvironment)
    env.get_screenshot.return_value = _minimal_png()
    env.get_url.return_value = "https://example.com"
    surfer._agent = agent
    surfer._env = env
    surfer._lazy_init = AsyncMock(return_value=None)  # type: ignore[method-assign]
    return surfer, sent


def _last_user_text(history: list[LLMMessage]) -> str:
    last = [m for m in history if m.role == "user"][-1]
    if isinstance(last.content, str):
        return last.content
    return "".join(p for p in last.content if isinstance(p, str))


# Unbalanced braces: invalid JSON *and* a str.format() trap.
_BROKEN = (
    "I will click the button.\n<tool_call>\n"
    '{"name": "computer_use", "arguments": {"action": "left_click", '
    '"coordinate": [10, 20]}\n</tool_call>'
)
_TERMINATE = (
    "Done.\n<tool_call>\n"
    '{"name": "computer_use", "arguments": {"action": "terminate", '
    '"status": "success"}}\n</tool_call>'
)


@pytest.mark.asyncio
async def test_parse_error_is_fed_back_and_user_turn_not_repeated() -> None:
    surfer, sent = _build([_BROKEN, _TERMINATE])
    events = [e async for e in surfer.run_stream("open the settings page")]

    assert len(sent) == 2
    # First call carries the user's message.
    assert "open the settings page" in _last_user_text(sent[0])
    # Second call explains the parse failure instead of replaying the
    # same user message.
    retry_prompt = _last_user_text(sent[1])
    assert "ERROR:" in retry_prompt
    assert "not valid JSON" in retry_prompt
    assert "open the settings page" not in retry_prompt

    history = surfer._agent._state.chat_history  # type: ignore[union-attr]
    user_turns = [
        m
        for m in history
        if m.role == "user" and "open the settings page" in _last_user_text([m])
    ]
    assert len(user_turns) == 1

    # The surfaced error is the real reason, not a logging artefact.
    texts = [getattr(e, "text", "") or "" for e in events]
    assert any("not valid JSON" in t for t in texts)
    assert not any("format spec" in t for t in texts)


class TestParseThoughtsAndAction:
    @pytest.fixture
    def agent(self) -> FaraQwen3Agent:
        return FaraQwen3Agent(client_config={"api_key": "test", "base_url": "http://x"})

    def test_broken_json_raises_readable_parse_error(self, agent: FaraQwen3Agent):
        with pytest.raises(ToolCallParseError) as exc:
            agent._parse_thoughts_and_action(_BROKEN)
        assert "not valid JSON" in str(exc.value)
        assert exc.value.raw_response == _BROKEN

    def test_tags_without_newlines(self, agent: FaraQwen3Agent):
        msg = (
            'Go.<tool_call>{"name": "computer_use", "arguments": '
            '{"action": "history_back"}}</tool_call>'
        )
        thoughts, action = agent._parse_thoughts_and_action(msg)
        assert thoughts == "Go."
        assert action["arguments"]["action"] == "history_back"

    def test_missing_arguments_is_parse_error(self, agent: FaraQwen3Agent):
        msg = '<tool_call>\n{"name": "computer_use"}\n</tool_call>'
        with pytest.raises(ToolCallParseError, match="arguments"):
            agent._parse_thoughts_and_action(msg)

    def test_no_tool_call_is_parse_error(self, agent: FaraQwen3Agent):
        with pytest.raises(ToolCallParseError):
            agent._parse_thoughts_and_action("No tool call here")
