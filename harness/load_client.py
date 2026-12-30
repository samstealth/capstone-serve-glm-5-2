"""An async, OpenAI-compatible streaming load client.

It sends chat requests at a chosen concurrency, streams each response over SSE, and
records the numbers the SLO is scored on: time to first token, inter-token latency,
end-to-end latency, output token count, and the outcome (completed, shed with a 429,
or failed). It is a smaller, dependency-light alternative to GuideLLM for driving the
same endpoint; GuideLLM stays the reference for a full production sweep, and
``loadtest/scenarios.md`` explains where each is the better tool.

Two honesty notes:

- The prompt is padded to roughly the requested token count with filler text. It is
  an approximation of a 512-token prompt, not a tokenizer-exact one; GuideLLM uses a
  real tokenized dataset when that precision matters. The latency it measures is
  real regardless.
- Output tokens are counted as streamed content deltas. vLLM streams one token per
  delta, so this is close, but it is a measured proxy, not the engine's own count.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import httpx

from .metrics import RequestRecord

_FILLER = (
    "Summarise the trade-offs a serving team weighs when it chooses a concurrency "
    "ceiling for a large language model under a latency service level objective. "
)


def make_prompt(prompt_tokens: int) -> str:
    """Approximate a prompt of ``prompt_tokens`` tokens with repeated filler.

    Roughly 0.75 words per token is a common English rule of thumb, so we repeat the
    filler until the word count lands near the target. This is deliberately
    approximate; see the module docstring.
    """
    target_words = max(4, int(prompt_tokens * 0.75))
    words: List[str] = []
    while len(words) < target_words:
        words.extend(_FILLER.split())
    return " ".join(words[:target_words])


@dataclass
class RequestSpec:
    base_url: str
    model: str
    prompt_tokens: int
    output_tokens: int
    # The keys requests are spread across, round-robin. Each key is its own
    # identity at the gateway, so its own rate-limit bucket: a capacity sweep that
    # sends everything with one key measures that key's rate limit, not the
    # service. Empty means no Authorization header.
    api_keys: Tuple[str, ...] = ()
    timeout_s: float = 120.0

    def key_for(self, index: int) -> Optional[str]:
        """The key the ``index``-th request of a level is sent with."""
        if not self.api_keys:
            return None
        return self.api_keys[index % len(self.api_keys)]


def parse_api_keys(raw: str) -> Tuple[str, ...]:
    """Parse a comma-separated key list, accepting the gateway's ``key:identity`` form.

    ``sk-a,sk-b`` and ``sk-a:team-a,sk-b:team-b`` both yield ``("sk-a", "sk-b")``, so
    one value can configure the gateway (GATEWAY_API_KEYS) and drive it
    (TARGET_API_KEYS).
    """
    keys = []
    for item in raw.split(","):
        key = item.split(":", 1)[0].strip()
        if key:
            keys.append(key)
    return tuple(keys)


# The gateway's 429 bodies carry an OpenAI-shaped error type that says which
# control refused the request (gateway/app.py). Anything else, such as a 429 from a
# raw engine or a hosted API, is recorded as "unknown".
_SHED_REASONS = {
    "rate_limit_exceeded": "rate_limited",   # per-key token bucket: tenant fairness
    "service_overloaded": "overloaded",      # admission control: whole-service capacity
}


def classify_429(body: bytes) -> str:
    """Name the control that sent a 429, from its response body."""
    try:
        kind = json.loads(body)["error"]["type"]
    except (ValueError, KeyError, TypeError):
        return "unknown"
    return _SHED_REASONS.get(kind, "unknown")


async def one_request(
    client: httpx.AsyncClient, spec: RequestSpec, api_key: Optional[str] = None
) -> RequestRecord:
    """Send one streaming request and measure it."""
    payload = {
        "model": spec.model,
        "messages": [{"role": "user", "content": make_prompt(spec.prompt_tokens)}],
        "max_tokens": spec.output_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    headers = {"Accept": "text/event-stream"}
    key = api_key if api_key is not None else spec.key_for(0)
    if key:
        headers["Authorization"] = f"Bearer {key}"

    url = spec.base_url.rstrip("/") + "/chat/completions"
    start = time.perf_counter()
    first_at: Optional[float] = None
    last_at: Optional[float] = None
    itl: List[float] = []
    output_tokens = 0

    try:
        async with client.stream("POST", url, json=payload, headers=headers, timeout=spec.timeout_s) as resp:
            if resp.status_code == 429:
                body = await resp.aread()
                return RequestRecord(
                    ttft_s=None, e2e_s=None, output_tokens=0,
                    status=429, success=False, shed=True,
                    shed_reason=classify_429(body),
                )
            if resp.status_code >= 400:
                await resp.aread()
                return RequestRecord(
                    ttft_s=None, e2e_s=None, output_tokens=0,
                    status=resp.status_code, success=False,
                )
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                now = time.perf_counter()
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                delta = _content_delta(event)
                if not delta:
                    continue
                if first_at is None:
                    first_at = now
                else:
                    itl.append(now - (last_at if last_at is not None else now))
                last_at = now
                output_tokens += 1
    except (httpx.HTTPError, asyncio.TimeoutError):
        return RequestRecord(
            ttft_s=None, e2e_s=None, output_tokens=output_tokens,
            status=0, success=False,
        )

    end = time.perf_counter()
    if first_at is None:
        # Connected, returned 200, but streamed no content. Treat as a failure.
        return RequestRecord(
            ttft_s=None, e2e_s=None, output_tokens=0, status=200, success=False,
        )
    return RequestRecord(
        ttft_s=first_at - start,
        e2e_s=end - start,
        output_tokens=output_tokens,
        status=200,
        success=True,
        itl_samples=itl,
    )


def _content_delta(event: dict) -> str:
    """Pull the streamed text out of one OpenAI chunk, if any.

    A reasoning model served with vLLM's ``--reasoning-parser`` streams its thinking
    in ``reasoning_content`` (``reasoning`` in newer versions) and only the answer in
    ``content``. Both are generated tokens the user waits for, so both count: reading
    ``content`` alone would push TTFT out to the end of the thinking and undercount
    output tokens.
    """
    try:
        choice = event["choices"][0]
    except (KeyError, IndexError, TypeError):
        return ""
    delta = choice.get("delta") or {}
    return delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""


async def run_phases(
    spec: RequestSpec,
    phases: Sequence[Tuple[str, float, float]],
    *,
    client: Optional[httpx.AsyncClient] = None,
) -> Tuple[List[RequestRecord], float]:
    """Send requests on a fixed schedule, phase after phase, whatever the responses.

    ``phases`` is a list of ``(name, rate_per_s, seconds)``. This is an open-loop
    load: arrivals keep coming at the phase's rate even when the service slows down
    or refuses work, which is what real traffic does in a spike. A closed loop (a
    fixed number of clients that each wait for an answer) cannot overload a service
    this way, because its clients slow down with it.

    Phases run back to back without a pause, so a backlog built in one phase carries
    into the next; that carry-over is what the recovery phase is there to see. Every
    record is tagged with its phase and its send time. The pool has no connection cap,
    so requests never wait inside the client and every delay measured is the
    service's. Returns the records and the wall time until the last one finished.
    """
    records: List[RequestRecord] = []

    async def drive(c: httpx.AsyncClient) -> float:
        loop = asyncio.get_running_loop()
        start = loop.time()
        tasks = []

        async def fire(index: int, phase: str, sent_s: float) -> None:
            rec = await one_request(c, spec, api_key=spec.key_for(index))
            rec.phase = phase
            rec.sent_s = round(sent_s, 4)
            records.append(rec)

        phase_start = 0.0
        index = 0
        for name, rate, seconds in phases:
            if rate <= 0 or seconds <= 0:
                raise ValueError(f"phase {name!r} needs a positive rate and duration")
            for k in range(int(round(rate * seconds))):
                delay = start + phase_start + k / rate - loop.time()
                if delay > 0:
                    await asyncio.sleep(delay)
                tasks.append(asyncio.create_task(fire(index, name, loop.time() - start)))
                index += 1
            phase_start += seconds
        await asyncio.gather(*tasks)
        return loop.time() - start

    if client is not None:
        duration = await drive(client)
    else:
        limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
        async with httpx.AsyncClient(limits=limits) as own:
            duration = await drive(own)
    return records, duration


async def run_level(
    spec: RequestSpec,
    *,
    concurrency: int,
    num_requests: int,
    client: Optional[httpx.AsyncClient] = None,
) -> Tuple[List[RequestRecord], float]:
    """Fire ``num_requests`` at a fixed ``concurrency`` and return records + wall time.

    A semaphore holds the number of in-flight requests at ``concurrency``. Requests
    rotate through ``spec.api_keys``. The wall time spans from the first request
    dispatched to the last one finished, which is what the throughput rates in
    ``summarize`` divide by. Pass ``client`` to reuse one (tests inject a mock
    transport this way); otherwise a client is opened for the level.
    """
    sem = asyncio.Semaphore(concurrency)
    records: List[RequestRecord] = []

    async def drive(c: httpx.AsyncClient) -> float:
        async def worker(index: int) -> None:
            async with sem:
                rec = await one_request(c, spec, api_key=spec.key_for(index))
                records.append(rec)

        start = time.perf_counter()
        await asyncio.gather(*(worker(i) for i in range(num_requests)))
        return time.perf_counter() - start

    if client is not None:
        duration = await drive(client)
    else:
        # The default pool caps at 100 connections, which would silently hold a
        # 128-concurrent level at 100. Size the pool to the level.
        limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
        async with httpx.AsyncClient(limits=limits) as own:
            duration = await drive(own)

    return records, duration
