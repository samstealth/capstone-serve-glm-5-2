#!/usr/bin/env python3
"""Run the load test and write the honest metric.

This is the harness entrypoint. It sweeps a set of concurrency levels against an
OpenAI-compatible endpoint, summarises each level against the SLO, finds the
concurrency ceiling where goodput crosses the target, and writes the result to a
report directory. It prints nothing about GLM-5.2 that it did not measure; every
number in the output came from requests it just sent.

Point ``--base-url`` at the gateway, not the raw engine, so the run exercises auth,
rate limits, and shedding the way real traffic would.

It also runs the 3x spike (``--profile spike``): an open-loop schedule that sends at
the sweep's measured sustainable rate, then three times that, then the base rate
again, and reports whether the service queued and shed through it or cascaded.

Usage::

    python -m harness.run_harness \\
        --base-url http://localhost:8080/v1 \\
        --api-keys "$TARGET_API_KEYS" \\
        --profile sweep \\
        --levels 1,2,4,8,16,32,64,128 \\
        --requests-per-level 200 \\
        --slo loadtest/slo.yaml \\
        --out loadtest/report

The secrets are read from ``--api-keys`` / ``TARGET_API_KEYS`` (several keys,
round-robin) or ``--api-key`` / ``TARGET_API_KEY`` (one key); nothing is hardcoded and
no key is written to the report. Use several keys for a capacity sweep: the gateway
rate-limits per key, so one key at high concurrency hits its own rate limit long
before the service hits its capacity, and the "ceiling" you find is the rate limit.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

# Allow running as a plain script (python harness/run_harness.py) as well as a
# module (python -m harness.run_harness) by putting the repo root on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.load_client import RequestSpec, parse_api_keys, run_level, run_phases  # noqa: E402
from harness.metrics import find_ceiling, spike_verdict, summarize, sustainable_rate  # noqa: E402
from harness.slo import Slo, load_slo                           # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Load-test a GLM-5.2 endpoint and report goodput vs load.")
    p.add_argument("--base-url", default=os.environ.get("TARGET_BASE_URL", "http://localhost:8080/v1"))
    p.add_argument("--api-key", default=os.environ.get("TARGET_API_KEY", ""),
                   help="one key for every request (ignored when --api-keys is set)")
    p.add_argument("--api-keys", default=os.environ.get("TARGET_API_KEYS", ""),
                   help="comma-separated keys to spread requests across, round-robin; "
                        "accepts the gateway's key:identity form")
    p.add_argument("--model", default=os.environ.get("MODEL_ID", "zai-org/GLM-5.2"))
    p.add_argument("--profile", choices=["sweep", "spike"], default="sweep")
    p.add_argument("--levels", default="1,2,4,8,16,32,64,128",
                   help="comma-separated concurrency levels for the sweep")
    p.add_argument("--base-rate", default="auto",
                   help="spike: baseline requests/s, or 'auto' for the rate the sweep sustained "
                        "at its ceiling (read from --sweep-summary)")
    p.add_argument("--sweep-summary", default=None,
                   help="spike: the sweep's summary.json for --base-rate auto (default: <out>/summary.json)")
    p.add_argument("--spike-multiplier", type=float, default=3.0,
                   help="spike: the spike phase sends at this multiple of the base rate")
    p.add_argument("--phase-seconds", type=float, default=30.0,
                   help="spike: length of each phase (baseline, spike, recovery)")
    p.add_argument("--requests-per-level", type=int, default=200)
    p.add_argument("--slo", default="loadtest/slo.yaml")
    p.add_argument("--out", default="loadtest/report")
    p.add_argument("--prompt-tokens", type=int, default=None,
                   help="override the SLO's prompt token count")
    p.add_argument("--output-tokens", type=int, default=None,
                   help="override the SLO's output token count")
    return p.parse_args(argv)


def _keys(args) -> tuple:
    keys = parse_api_keys(args.api_keys)
    if not keys and args.api_key:
        keys = (args.api_key,)
    return keys


def _spec(args, slo: Slo) -> RequestSpec:
    return RequestSpec(
        base_url=args.base_url,
        api_keys=_keys(args),
        model=args.model,
        prompt_tokens=args.prompt_tokens or slo.prompt_tokens,
        output_tokens=args.output_tokens or slo.output_tokens,
    )


async def _run_sweep(args, slo: Slo, out_dir: Path) -> dict:
    spec = _spec(args, slo)
    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    results = []
    for concurrency in levels:
        print(f"level: {concurrency:>4} concurrent x {args.requests_per_level} requests ...", flush=True)
        records, duration = await run_level(
            spec, concurrency=concurrency, num_requests=args.requests_per_level
        )
        summary = summarize(records, slo, duration)
        summary["offered_concurrency"] = concurrency
        results.append(summary)
        _write_records(out_dir, concurrency, records)
        _print_level(summary)
    ceiling = find_ceiling(results, slo)
    return {"profile": "sweep", "levels": results, "ceiling": ceiling}


def _base_rate(args, out_dir: Path) -> tuple:
    """The spike's baseline rate and where it came from."""
    if args.base_rate != "auto":
        rate = float(args.base_rate)
        if rate <= 0:
            raise SystemExit("--base-rate must be positive")
        return rate, "--base-rate"
    path = Path(args.sweep_summary) if args.sweep_summary else out_dir / "summary.json"
    if not path.exists():
        raise SystemExit(
            f"no sweep at {path} to read the sustainable rate from; run `make loadtest` "
            "first, or pass --base-rate"
        )
    found = sustainable_rate(json.loads(path.read_text()))
    if found is None:
        raise SystemExit(f"the sweep in {path} has no ceiling level to take a rate from; pass --base-rate")
    return found["rate"], f"sustainable rate at the sweep's ceiling ({found['concurrency']} concurrent), {path}"


async def _run_spike(args, slo: Slo, out_dir: Path) -> dict:
    """Baseline, 3x spike, recovery, back to back and open loop.

    The service must queue and shed, not cascade (loadtest/slo.yaml). Each phase is
    summarised over the requests *sent* in it, with rates over the phase's length.
    """
    spec = _spec(args, slo)
    base, source = _base_rate(args, out_dir)
    peak = base * args.spike_multiplier
    secs = args.phase_seconds
    schedule = [("baseline", base, secs), ("spike", peak, secs), ("recovery", base, secs)]
    print(f"base rate {base:.2f} req/s ({source})", flush=True)
    for name, rate, _ in schedule:
        print(f"phase: {name:>9}  {rate:6.2f} req/s for {secs:g}s", flush=True)

    records, duration = await run_phases(spec, schedule)

    phases = {}
    for name, rate, _ in schedule:
        mine = [r for r in records if r.phase == name]
        summary = summarize(mine, slo, secs)
        summary["phase"] = name
        summary["offered_rate"] = round(rate, 3)
        phases[name] = summary
        print(f"{name}:", flush=True)
        _print_level(summary, spike=True)

    records.sort(key=lambda r: r.sent_s or 0.0)
    _write_records(out_dir, "spike", records)
    return {
        "profile": "spike",
        "base_rate": round(base, 3),
        "base_rate_source": source,
        "spike_multiplier": args.spike_multiplier,
        "phase_seconds": secs,
        "duration_s": round(duration, 3),
        "phases": [phases[name] for name, _, _ in schedule],
        "verdict": spike_verdict(phases, slo),
    }


def _write_records(out_dir: Path, tag, records) -> None:
    name = f"records-c{tag}.jsonl" if isinstance(tag, int) else f"records-{tag}.jsonl"
    path = out_dir / name
    with path.open("w") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_json()) + "\n")


def _warnings(result: dict, args) -> list:
    """Things about this run that would make its ceiling mean something else."""
    out = []
    spike = result["profile"] == "spike"
    levels = result["phases"] if spike else result["levels"]
    label = (lambda lv: lv["phase"]) if spike else (lambda lv: f"concurrency {lv['offered_concurrency']}")
    limited = sum(lv.get("shed_rate_limited", 0) for lv in levels)
    if limited:
        hit = [label(lv) for lv in levels if lv.get("shed_rate_limited")]
        out.append(
            f"{limited} requests were refused by the per-key rate limit (in {', '.join(hit)}), "
            f"not by capacity. With {len(_keys(args)) or 'no'} key(s) the result may describe "
            "the rate limit; spread load over more keys (TARGET_API_KEYS) or raise "
            "GATEWAY_RATE_PER_SEC / GATEWAY_RATE_BURST."
        )
    if spike:
        return out
    short = [str(lv["offered_concurrency"]) for lv in levels
             if lv["offered_concurrency"] > args.requests_per_level]
    if short:
        out.append(
            f"--requests-per-level {args.requests_per_level} is below the offered concurrency "
            f"at {', '.join(short)}, so those levels never reached their stated concurrency."
        )
    return out


def _print_level(s: dict, spike: bool = False) -> None:
    """One line per level. For a spike phase, admitted goodput replaces tokens/s,
    because a phase's tokens include requests sent in it that finished later."""
    shed = (
        f"shed={s['shed']} (overloaded={s.get('shed_overloaded', 0)} "
        f"rate_limited={s.get('shed_rate_limited', 0)})"
        if s["shed"] else "shed=0"
    )
    success = "n/a" if s["success_rate"] is None else f"{s['success_rate']:.1%}"
    print(
        "  "
        f"good={s['goodput_fraction']:.1%}  "
        f"success={success}  "
        f"{shed}  "
        f"ttft_p95={_fmt(s['ttft_p95_ms'])}ms  "
        f"e2e_p99={_fmt(s['e2e_p99_s'])}s  "
        + (f"admitted_good={_pct(s['admitted_goodput_fraction'])}  " if spike
           else f"tok/s={s['output_tokens_per_s']}  ")
        + f"{'MET' if s['slo_met'] else 'MISS'}",
        flush=True,
    )


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v}"


def _pct(v) -> str:
    return "n/a" if v is None else f"{v:.1%}"


def main(argv=None) -> int:
    args = parse_args(argv)
    slo = load_slo(args.slo)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    runner = _run_spike if args.profile == "spike" else _run_sweep
    started = time.time()
    result = asyncio.run(runner(args, slo, out_dir))
    result["meta"] = {
        "base_url": args.base_url,
        "model": args.model,
        "requests_per_level": args.requests_per_level,
        "api_keys_used": len(_keys(args)),
        "started_epoch": started,
        "slo": {
            "ttft_p95_ms": slo.ttft_p95_ms,
            "e2e_p99_s": slo.e2e_p99_s,
            "success_rate": slo.success_rate,
            "goodput_fraction": slo.goodput_fraction,
        },
    }

    result["warnings"] = _warnings(result, args)

    # The spike writes its own file, so it never overwrites the sweep the curve and
    # the ceiling are drawn from.
    summary_path = out_dir / ("spike.json" if args.profile == "spike" else "summary.json")
    summary_path.write_text(json.dumps(result, indent=2))
    print()
    if args.profile == "spike":
        verdict = result["verdict"]
        print(f"spike: {'PASS' if verdict['passed'] else 'FAIL'}  ({verdict['note']})")
    else:
        ceiling = result["ceiling"]
        print(f"ceiling: {ceiling.get('ceiling_concurrency')}  ({ceiling.get('note')})")
    for w in result["warnings"]:
        print(f"warning: {w}")
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
