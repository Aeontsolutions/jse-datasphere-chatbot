"""/chat/stream must not record a failed or undelivered answer as a success.

On 2026-12-03 two answers finished after the load balancer had hung up, and
both were logged success=true. Error replies were logged as successes too,
and could be cached.
"""

import asyncio
import socket
import threading
import time
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import uvicorn
from fastapi.testclient import TestClient

from app.interaction_log import InteractionLogger
from app.main import app, get_interaction_logger_dep, get_response_cache_dep


def _result(**overrides):
    result = {
        "response": "Here is some recent JSE news.",
        "data_found": True,
        "record_count": 0,
        "needs_clarification": False,
        "clarification_question": None,
        "tools_executed": ["google_search"],
        "sources": None,
        "filters_used": None,
        "data_preview": None,
        "chart": None,
        "web_search_results": None,
        "suggestions": None,
        "conversation_history": None,
        "warnings": None,
        "cost_summary": None,
    }
    result.update(overrides)
    return result


@contextmanager
def _spies(agent_run):
    """Stub the agent; yield (build_row spy, cache stub)."""
    interaction_logger = MagicMock()
    interaction_logger.log = AsyncMock()
    cache = MagicMock()
    cache.get = AsyncMock(return_value=None)
    cache.set = AsyncMock()
    app.dependency_overrides[get_interaction_logger_dep] = lambda: interaction_logger
    app.dependency_overrides[get_response_cache_dep] = lambda: cache
    try:
        with (
            patch("app.main.AgentV2") as MockAgent,
            patch.object(InteractionLogger, "build_row", wraps=InteractionLogger.build_row) as spy,
        ):
            MockAgent.return_value.run = agent_run
            yield spy, cache
    finally:
        app.dependency_overrides.clear()


def _post(agent_result):
    with _spies(AsyncMock(return_value=agent_result)) as (spy, cache):
        resp = TestClient(app).post("/chat/stream", json={"query": "Any delistings?"})
    return resp, spy.call_args.kwargs, cache


def test_failed_answer_is_logged_as_failure_and_not_cached():
    resp, logged, cache = _post(
        _result(response="Sorry, please try again.", error="TimeoutError: generation timed out")
    )

    assert resp.status_code == 200
    # The datasphere reads only `response`, so the message has to be there.
    assert resp.json()["response"] == "Sorry, please try again."
    assert "error" not in resp.json()
    assert logged["success"] is False
    assert logged["error_message"] == "TimeoutError: generation timed out"
    cache.set.assert_not_awaited()


def test_good_answer_is_logged_as_success_and_cached():
    resp, logged, cache = _post(_result())

    assert resp.status_code == 200
    assert logged["success"] is True
    assert logged.get("error_message") is None
    cache.set.assert_awaited_once()


# ---------------------------------------------------------------------------
# Caller disconnects, over a real socket
# ---------------------------------------------------------------------------

ANSWER_DELAY_S = 0.8


async def _slow_run(*args, **kwargs):
    await asyncio.sleep(ANSWER_DELAY_S)
    return _result()


@contextmanager
def _server():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    # lifespan="off": startup would connect to S3 and BigQuery.
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, lifespan="off", log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 10
        while not server.started:
            assert time.time() < deadline, "server did not start"
            time.sleep(0.02)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def _wait_for_log(spy):
    deadline = time.time() + 10
    while not spy.called:
        assert time.time() < deadline, "interaction was never logged"
        time.sleep(0.02)
    return spy.call_args.kwargs


def test_answer_finished_after_caller_hung_up_is_logged_as_failure():
    with _spies(_slow_run) as (spy, cache), _server() as url:
        try:
            httpx.post(f"{url}/chat/stream", json={"query": "Any delistings?"}, timeout=0.2)
        except httpx.ReadTimeout:
            pass
        else:
            raise AssertionError("expected the client to give up first")
        logged = _wait_for_log(spy)

    assert logged["success"] is False
    assert logged["error_message"].startswith("caller_disconnected")
    # The answer itself is good: keep it, so asking again is instant.
    assert logged["response"] == "Here is some recent JSE news."
    cache.set.assert_awaited_once()


def test_answer_delivered_to_waiting_caller_is_logged_as_success():
    with _spies(_slow_run) as (spy, _cache), _server() as url:
        resp = httpx.post(f"{url}/chat/stream", json={"query": "Any delistings?"}, timeout=10)
        logged = _wait_for_log(spy)

    assert resp.status_code == 200
    assert logged["success"] is True
