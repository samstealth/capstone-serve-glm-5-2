#!/usr/bin/env python3
"""A tiny OpenAI-compatible streaming stub with a fixed capacity, for wiring only.

This exists so a student can run the gateway and the harness end to end on a laptop
without a GPU: it speaks the same ``/v1/chat/completions`` streaming shape vLLM does,
so the gateway forwards to it and the harness measures it. It is emphatically **not**
GLM-5.2 and its latency is **not** a serving benchmark. Any number the harness reports
against this stub describes the stub, and the harness output labels the target URL so
that is never confused with a model measurement.

What it does model is the *shape* of a continuous-batching engine under load, so the
load test has a real ceiling to find and the goodput curve has a gap to show:

- **A fixed number of decode slots** (``--max-num-seqs``, vLLM's flag of the same
  name). Up to that many requests decode at once.
- **Decode slows as the batch fills.** Each decode step takes
  ``itl * (1 + batch_slowdown * running / max_num_seqs)``, so a full batch streams
  tokens ``1 + batch_slowdown`` times slower than a lone request, the way a real
  engine's step time grows with batch size.
- **An unbounded wait queue past the slots.** A request that arrives when every slot
  is busy waits, first in first out, the way vLLM's scheduler holds work in
  ``num_requests_waiting``. Nothing here refuses work. That is deliberate: an engine
  that queues without bound is exactly what a gateway without admission control
  cascades into, and the gateway's ``GATEWAY_MAX_INFLIGHT`` is what should stop it.

It also serves ``/metrics`` in Prometheus format under the vLLM names the engine
dashboard reads: ``vllm:num_requests_running``, ``vllm:num_requests_waiting`` and
``vllm:generation_tokens_total``. It exports nothing for KV-cache usage or
speculative decoding, because the stub has neither; those panels stay empty until a
real engine is scraped.

Every knob is a flag with an environment default, so ``make mock-engine`` and
``docker compose`` can both tune it::

    python -m harness.mock_engine --port 8000 --max-num-seqs 16 --itl-ms 10
    MOCK_MAX_NUM_SEQS=32 make mock-engine
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, generate_latest


class EngineSim:
    """The stub's capacity model: fixed decode slots, a FIFO queue, batch slowdown.

    The numbers are knobs that give the load test something to measure. They say
    nothing about GLM-5.2 or any real GPU.
    """

    def __init__(
        self,
        max_num_seqs: int = 16,
        prefill_s: float = 0.05,
        itl_s: float = 0.01,
        batch_slowdown: float = 1.0,
    ) -> None:
        if max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be positive")
        if prefill_s < 0 or itl_s < 0 or batch_slowdown < 0:
            raise ValueError("delays and batch_slowdown must be non-negative")
        self.max_num_seqs = int(max_num_seqs)
        self.prefill_s = float(prefill_s)
        self.itl_s = float(itl_s)
        self.batch_slowdown = float(batch_slowdown)
        # asyncio.Semaphore hands freed slots to waiters in arrival order, which is
        # the FIFO behaviour of an engine's waiting queue.
        self._slots = asyncio.Semaphore(self.max_num_seqs)
        self.running = 0
        self.waiting = 0

    @classmethod
    def from_env(cls) -> "EngineSim":
        return cls(
            max_num_seqs=int(os.environ.get("MOCK_MAX_NUM_SEQS", "16")),
            prefill_s=float(os.environ.get("MOCK_PREFILL_MS", "50")) / 1000.0,
            itl_s=float(os.environ.get("MOCK_ITL_MS", "10")) / 1000.0,
            batch_slowdown=float(os.environ.get("MOCK_BATCH_SLOWDOWN", "1.0")),
        )

    def step_delay(self) -> float:
        """Seconds for one decode step at the current batch size."""
        fill = self.running / self.max_num_seqs
        return self.itl_s * (1.0 + self.batch_slowdown * fill)

    @asynccontextmanager
    async def sequence(self) -> AsyncIterator[None]:
        """Hold one decode slot for the life of a request, waiting if none is free.

        A client that disconnects while queued or mid-stream cancels this context,
        and the slot (or its place in the queue) is given back either way.
        """
        self.waiting += 1
        try:
            await self._slots.acquire()
        finally:
            self.waiting -= 1
        self.running += 1
        try:
            yield
        finally:
            self.running -= 1
            self._slots.release()


def _chunk(completion_id: str, model: str, content: Optional[str], finish: Optional[str]) -> str:
    delta = {}
    if content is not None:
        delta["content"] = content
    payload = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(payload)}\n\n"


def create_app(engine: Optional[EngineSim] = None) -> FastAPI:
    sim = engine or EngineSim.from_env()
    app = FastAPI(title="mock-engine (wiring stub, not GLM-5.2)")
    app.state.engine = sim

    # A registry per app, so each instance (and each test) has its own counters.
    registry = CollectorRegistry()
    Gauge("vllm:num_requests_running", "Requests holding a decode slot (stub).",
          registry=registry).set_function(lambda: sim.running)
    Gauge("vllm:num_requests_waiting", "Requests queued for a decode slot (stub).",
          registry=registry).set_function(lambda: sim.waiting)
    generated = Counter("vllm:generation_tokens", "Tokens the stub has streamed.", registry=registry)

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models() -> dict:
        return {"object": "list", "data": [{"id": "mock-engine", "object": "model"}]}

    @app.get("/stats")
    async def stats() -> dict:
        """The stub's live queue state, named after the vLLM gauges it stands in for."""
        return {
            "num_requests_running": sim.running,
            "num_requests_waiting": sim.waiting,
            "max_num_seqs": sim.max_num_seqs,
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        model = str(body.get("model") or "mock-engine")
        max_tokens = int(body.get("max_tokens") or 64)
        stream = bool(body.get("stream", False))
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"

        if not stream:
            async with sim.sequence():
                await asyncio.sleep(sim.prefill_s)
                for _ in range(max_tokens):
                    await asyncio.sleep(sim.step_delay())
                    generated.inc()
            text = " ".join(f"tok{i}" for i in range(max_tokens))
            return JSONResponse(
                {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"prompt_tokens": 0, "completion_tokens": max_tokens, "total_tokens": max_tokens},
                }
            )

        async def gen():
            # Queue for a slot and prefill before the first frame, so a client sees
            # queueing as time to first token, the way it would against vLLM.
            async with sim.sequence():
                await asyncio.sleep(sim.prefill_s)
                yield _chunk(completion_id, model, "", None)  # role/open frame
                for i in range(max_tokens):
                    await asyncio.sleep(sim.step_delay())
                    generated.inc()
                    yield _chunk(completion_id, model, f"tok{i} ", None)
                yield _chunk(completion_id, model, None, "length")
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


app = create_app()


def main() -> int:
    defaults = EngineSim.from_env()
    parser = argparse.ArgumentParser(description="Streaming OpenAI-compatible stub with a fixed capacity. Not GLM-5.2.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-num-seqs", type=int, default=defaults.max_num_seqs,
                        help="decode slots; requests past this wait in a FIFO queue (env MOCK_MAX_NUM_SEQS)")
    parser.add_argument("--prefill-ms", type=float, default=defaults.prefill_s * 1000,
                        help="time from admission to the first frame (env MOCK_PREFILL_MS)")
    parser.add_argument("--itl-ms", type=float, default=defaults.itl_s * 1000,
                        help="decode step time for a lone request (env MOCK_ITL_MS)")
    parser.add_argument("--batch-slowdown", type=float, default=defaults.batch_slowdown,
                        help="a full batch decodes (1 + this) times slower than one request (env MOCK_BATCH_SLOWDOWN)")
    args = parser.parse_args()

    engine = EngineSim(
        max_num_seqs=args.max_num_seqs,
        prefill_s=args.prefill_ms / 1000.0,
        itl_s=args.itl_ms / 1000.0,
        batch_slowdown=args.batch_slowdown,
    )
    print(
        f"mock-engine (not GLM-5.2): max_num_seqs={engine.max_num_seqs} "
        f"prefill={engine.prefill_s * 1000:.0f}ms itl={engine.itl_s * 1000:.0f}ms "
        f"batch_slowdown={engine.batch_slowdown}",
        flush=True,
    )
    import uvicorn

    uvicorn.run(create_app(engine), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
