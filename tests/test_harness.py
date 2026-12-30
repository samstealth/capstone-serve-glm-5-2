"""The load client and the mock engine.

The load client must tell the two kinds of 429 apart (a per-key rate limit is not a
capacity limit), spread a level's requests across keys, and never cap concurrency
below what the level asked for. The mock engine must actually have a capacity: a
fixed number of decode slots, a FIFO queue past them, and a slower step as the batch
fills. These tests drive both without a network, through httpx's in-process
transports.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from harness.load_client import (
    RequestSpec, classify_429, one_request, parse_api_keys, run_level, run_phases,
)
from harness.mock_engine import EngineSim, create_app


def _spec(**overrides) -> RequestSpec:
    base = dict(
        base_url="http://gateway/v1",
        model="m",
        prompt_tokens=8,
        output_tokens=4,
    )
    base.update(overrides)
    return RequestSpec(**base)


def _error(kind: str) -> bytes:
    return json.dumps({"error": {"type": kind, "message": "x"}}).encode()


# --- keys ---------------------------------------------------------------------
def test_parse_api_keys_accepts_both_forms():
    assert parse_api_keys("") == ()
    assert parse_api_keys("sk-a, sk-b") == ("sk-a", "sk-b")
    # The gateway's key:identity form, so TARGET_API_KEYS=$GATEWAY_API_KEYS works.
    assert parse_api_keys("sk-a:team-a,sk-b:team-b,") == ("sk-a", "sk-b")


async def test_run_level_rotates_keys_round_robin():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization"))
        return httpx.Response(429, content=_error("service_overloaded"))

    spec = _spec(api_keys=("k1", "k2", "k3"))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        records, _ = await run_level(spec, concurrency=1, num_requests=6, client=client)
    assert len(records) == 6
    assert seen == ["Bearer k1", "Bearer k2", "Bearer k3"] * 2


# --- 429 classification -------------------------------------------------------
def test_classify_429_names_the_control():
    assert classify_429(_error("rate_limit_exceeded")) == "rate_limited"
    assert classify_429(_error("service_overloaded")) == "overloaded"
    assert classify_429(_error("something_else")) == "unknown"
    assert classify_429(b"Too Many Requests") == "unknown"


@pytest.mark.parametrize(
    "kind, reason",
    [("rate_limit_exceeded", "rate_limited"), ("service_overloaded", "overloaded")],
)
async def test_one_request_records_shed_reason(kind, reason):
    transport = httpx.MockTransport(lambda r: httpx.Response(429, content=_error(kind)))
    async with httpx.AsyncClient(transport=transport) as client:
        rec = await one_request(client, _spec(api_keys=("k",)))
    assert rec.shed is True
    assert rec.success is False
    assert rec.shed_reason == reason
    assert rec.to_json()["shed_reason"] == reason


# --- the mock engine's capacity -----------------------------------------------
async def test_engine_sim_queues_past_its_slots():
    sim = EngineSim(max_num_seqs=2, prefill_s=0, itl_s=0)
    release = asyncio.Event()
    order = []

    async def request(name: str) -> None:
        async with sim.sequence():
            order.append(name)
            await release.wait()

    tasks = [asyncio.create_task(request(n)) for n in ("a", "b", "c")]
    await asyncio.sleep(0.01)
    assert (sim.running, sim.waiting) == (2, 1)   # two decoding, one queued
    assert order == ["a", "b"]
    release.set()
    await asyncio.gather(*tasks)
    assert order == ["a", "b", "c"]                # the queued one ran, in order
    assert (sim.running, sim.waiting) == (0, 0)


async def test_engine_sim_cancelled_waiter_gives_its_place_back():
    sim = EngineSim(max_num_seqs=1, prefill_s=0, itl_s=0)
    hold = asyncio.Event()

    async def holder() -> None:
        async with sim.sequence():
            await hold.wait()

    async def waiter() -> None:
        async with sim.sequence():
            pass

    h = asyncio.create_task(holder())
    await asyncio.sleep(0.01)
    w = asyncio.create_task(waiter())
    await asyncio.sleep(0.01)
    assert sim.waiting == 1
    w.cancel()                                     # a client gives up while queued
    with pytest.raises(asyncio.CancelledError):
        await w
    assert sim.waiting == 0
    hold.set()
    await h
    assert sim.running == 0


def test_engine_sim_step_slows_as_the_batch_fills():
    sim = EngineSim(max_num_seqs=4, itl_s=0.01, batch_slowdown=1.0)
    assert sim.step_delay() == pytest.approx(0.01)       # empty batch
    sim.running = 4
    assert sim.step_delay() == pytest.approx(0.02)       # full batch: 1 + slowdown
    sim.running = 2
    assert sim.step_delay() == pytest.approx(0.015)


async def test_mock_engine_streams_through_its_queue():
    app = create_app(EngineSim(max_num_seqs=1, prefill_s=0, itl_s=0))
    transport = httpx.ASGITransport(app=app)
    spec = _spec(base_url="http://mock/v1", output_tokens=5)
    async with httpx.AsyncClient(transport=transport) as client:
        # Three concurrent streams through one slot: all complete, one at a time.
        records, _ = await run_level(spec, concurrency=3, num_requests=3, client=client)
    assert [r.success for r in records] == [True, True, True]
    assert [r.output_tokens for r in records] == [5, 5, 5]


async def test_reasoning_tokens_count_toward_ttft_and_output():
    # A model served with --reasoning-parser streams thinking in reasoning_content.
    def frame(delta: dict) -> str:
        return "data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}) + "\n\n"

    body = (
        frame({"role": "assistant"})
        + frame({"reasoning_content": "think "})
        + frame({"reasoning": "more "})
        + frame({"content": "answer"})
        + "data: [DONE]\n\n"
    )
    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})
    )
    async with httpx.AsyncClient(transport=transport) as client:
        rec = await one_request(client, _spec())
    assert rec.success is True
    assert rec.output_tokens == 3


# --- the open-loop spike ------------------------------------------------------
async def test_run_phases_keeps_the_schedule_and_tags_each_request():
    transport = httpx.MockTransport(lambda r: httpx.Response(429, content=_error("service_overloaded")))
    phases = [("baseline", 40.0, 0.25), ("spike", 120.0, 0.25), ("recovery", 40.0, 0.25)]
    async with httpx.AsyncClient(transport=transport) as client:
        records, duration = await run_phases(_spec(api_keys=("k",)), phases, client=client)
    by_phase = {name: [r for r in records if r.phase == name] for name, _, _ in phases}
    assert {k: len(v) for k, v in by_phase.items()} == {"baseline": 10, "spike": 30, "recovery": 10}
    # Sends follow the clock, not the responses: each phase starts where the last ended.
    assert max(r.sent_s for r in by_phase["baseline"]) < 0.26
    assert min(r.sent_s for r in by_phase["spike"]) >= 0.24
    assert min(r.sent_s for r in by_phase["recovery"]) >= 0.49
    assert 0.7 <= duration < 1.5


async def test_mock_engine_exports_vllm_named_metrics():
    app = create_app(EngineSim(max_num_seqs=2, prefill_s=0, itl_s=0))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport) as client:
        await run_level(_spec(base_url="http://mock/v1", output_tokens=3),
                        concurrency=1, num_requests=2, client=client)
        text = (await client.get("http://mock/metrics")).text
    assert "vllm:num_requests_running 0.0" in text
    assert "vllm:num_requests_waiting 0.0" in text
    assert "vllm:generation_tokens_total 6.0" in text   # 2 requests x 3 tokens
