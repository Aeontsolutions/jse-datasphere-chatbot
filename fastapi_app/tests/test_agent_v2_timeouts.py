"""Time limits on AgentV2's Gemini calls.

On 2026-12-03 two generation calls took 338s and 238s and a one-word routing
call took 70s. Nothing bounded them, so CloudFront and the load balancer gave
up long before the app did. These tests make a call hang and assert that
run() comes back anyway, with limits shrunk to keep the suite fast.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app import agent_v2
from app.agent_v2 import GENERATION_FAILED_MESSAGE, AgentV2

HANG_S = 5.0
LIMIT_S = 0.05


@pytest.fixture
def mock_genai_client():
    with (
        patch("app.agent_v2.get_genai_client") as mock_get_client,
        # The prompt cache has its own client and would call the real API.
        patch.object(agent_v2._SYSTEM_PROMPT_CACHE, "get_cache_name", return_value=None),
    ):
        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock()
        mock_get_client.return_value = mock_client
        yield mock_client


@pytest.fixture(autouse=True)
def short_limits(monkeypatch):
    monkeypatch.setattr(agent_v2, "ROUTER_TIMEOUT_S", LIMIT_S)
    monkeypatch.setattr(agent_v2, "GENERATION_TIMEOUT_S", LIMIT_S)
    monkeypatch.setattr(agent_v2, "SYMBOL_EXTRACTION_TIMEOUT_S", LIMIT_S)


def _response(text):
    resp = MagicMock()
    resp.text = text
    resp.candidates = []
    resp.usage_metadata = None
    return resp


HANG = object()


def _script(client, *steps):
    """Successive generate_content calls: HANG, an exception, or reply text."""
    remaining = iter(steps)

    async def next_call(*args, **kwargs):
        step = next(remaining)
        if step is HANG:
            await asyncio.sleep(HANG_S)
            return _response("too late")
        if isinstance(step, Exception):
            raise step
        return _response(step)

    client.aio.models.generate_content.side_effect = next_call


def _run(**kwargs):
    async def timed():
        agent = AgentV2()
        return await asyncio.wait_for(agent.run(query="Any delistings?", **kwargs), HANG_S / 2)

    return asyncio.run(timed())


def test_hung_generation_is_retried_once(mock_genai_client):
    _script(mock_genai_client, "ALLOW", HANG, "second attempt answer")

    result = _run()

    assert result["response"] == "second attempt answer"
    assert result.get("error") is None
    assert mock_genai_client.aio.models.generate_content.call_count == 3


def test_generation_hung_twice_returns_plain_failure(mock_genai_client):
    _script(mock_genai_client, "ALLOW", HANG, HANG)

    result = _run()

    assert result["response"] == GENERATION_FAILED_MESSAGE
    assert "timed out" in result["error"]
    assert result["conversation_history"][-1]["content"] == GENERATION_FAILED_MESSAGE
    assert mock_genai_client.aio.models.generate_content.call_count == 3


def test_generation_error_text_is_not_shown_and_not_retried(mock_genai_client):
    _script(mock_genai_client, "ALLOW", ValueError("internal-detail-503"))

    result = _run()

    assert result["response"] == GENERATION_FAILED_MESSAGE
    assert "internal-detail-503" in result["error"]
    user_visible = {k: v for k, v in result.items() if k not in ("error", "cost_summary")}
    assert "internal-detail-503" not in str(user_visible)
    assert mock_genai_client.aio.models.generate_content.call_count == 2


def test_hung_router_falls_through_to_answer(mock_genai_client):
    _script(mock_genai_client, HANG, "answer despite router")

    result = _run()

    assert result["response"] == "answer despite router"


def test_hung_refusal_still_refuses(mock_genai_client):
    """Falling through here would answer a request the router already declined."""
    _script(mock_genai_client, "REFUSE", HANG, "must never be generated")

    result = _run()

    assert "I can only assist" in result["response"]
    assert mock_genai_client.aio.models.generate_content.call_count == 2


def test_hung_symbol_extraction_does_not_block_the_answer(mock_genai_client):
    _script(mock_genai_client, "ALLOW", "answer without grounding")
    financial_manager = MagicMock(
        metadata={"companies": ["Seprod Limited"], "symbols": ["SEP"], "associations": {}}
    )

    async def hung_extraction(*args, **kwargs):
        await asyncio.sleep(HANG_S)

    with patch("app.agent_v2.extract_companies_from_query_async", side_effect=hung_extraction):
        result = _run(financial_manager=financial_manager)

    assert result["response"] == "answer without grounding"
    assert result.get("error") is None
