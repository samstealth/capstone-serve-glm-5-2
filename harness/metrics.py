"""The metric math: percentiles, goodput, and the concurrency ceiling.

This module is pure arithmetic over measured records, with no I/O and no network, so
the same functions produce the numbers in a run and are checked against a fixed
fixture in the tests. Nothing here invents a value; it summarises records the load
client actually collected.

The goodput rule, stated once:

    A request is *good* when it succeeded (a valid response, not a 5xx or a timeout)
    and its TTFT stayed under the SLO's TTFT bound and its end-to-end latency stayed
    under the SLO's latency bound. Goodput is the count of good requests over the
    count offered. A request the service cleanly shed with a 429 is *not* good, but
    it is also not a failure of the service: success rate is computed over the
    requests the service *admitted* (offered minus shed), so a clean 429 lowers
    goodput without lowering success rate. Shedding shows up as shedding, not as a
    crash.

Each shed request also records which control refused it (``shed_reason``):

    ``rate_limited``  the per-key token bucket (tenant fairness)
    ``overloaded``    admission control (whole-service capacity)
    ``unknown``       a 429 whose body does not say, e.g. from a raw engine

The two mean different things for the concurrency ceiling. Overload is the service
reaching its limit; a per-key rate limit is the load generator's own key running out
of budget, which says nothing about capacity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

from .slo import Slo


@dataclass
class RequestRecord:
    """One request's measured outcome."""

    ttft_s: Optional[float]          # None if no token ever arrived
    e2e_s: Optional[float]           # None if the request failed before completing
    output_tokens: int
    status: int                      # HTTP status, or 0 for a transport failure
    success: bool                    # a valid completion returned
    shed: bool = False               # refused with a clean 429 (rate limit / admission)
    itl_samples: List[float] = field(default_factory=list)
    shed_reason: Optional[str] = None  # rate_limited / overloaded / unknown, when shed
    # Set by the open-loop spike: seconds from the start of the run to the send, and
    # the phase (baseline / spike / recovery) the request was sent in.
    sent_s: Optional[float] = None
    phase: Optional[str] = None

    def to_json(self) -> dict:
        d = asdict(self)
        # Keep the JSONL small: drop the per-token samples and fields left unset.
        if not self.itl_samples:
            d.pop("itl_samples", None)
        for key in ("shed_reason", "sent_s", "phase"):
            if d.get(key) is None:
                d.pop(key, None)
        return d


def percentile(values: Sequence[float], p: float) -> Optional[float]:
    """Linear-interpolated percentile of ``values`` (``p`` in [0, 100]).

    Returns ``None`` for an empty input. Implemented without numpy so the metric
    math has no heavy dependency and runs anywhere the tests run.
    """
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    rank = (p / 100.0) * (len(xs) - 1)
    low = int(rank)
    high = min(low + 1, len(xs) - 1)
    frac = rank - low
    return xs[low] + (xs[high] - xs[low]) * frac


def is_good(record: RequestRecord, slo: Slo) -> bool:
    """Whether a record counts toward goodput under the SLO bounds."""
    if not record.success or record.ttft_s is None or record.e2e_s is None:
        return False
    return record.ttft_s <= slo.ttft_bound_s and record.e2e_s <= slo.e2e_bound_s


def summarize(records: Sequence[RequestRecord], slo: Slo, duration_s: float) -> Dict:
    """Aggregate a level's records into the numbers a surface reports.

    ``duration_s`` is the wall-clock length of the level, used for the throughput
    rates. All latency figures are in seconds unless the key says ``_ms``.
    """
    offered = len(records)
    completed = [r for r in records if r.success]
    good = [r for r in records if is_good(r, slo)]
    shed = [r for r in records if r.shed]
    admitted = offered - len(shed)
    rate_limited = sum(1 for r in shed if r.shed_reason == "rate_limited")
    overloaded = sum(1 for r in shed if r.shed_reason == "overloaded")

    ttfts = [r.ttft_s for r in completed if r.ttft_s is not None]
    e2es = [r.e2e_s for r in completed if r.e2e_s is not None]
    itls: List[float] = []
    for r in completed:
        itls.extend(r.itl_samples)

    total_output = sum(r.output_tokens for r in completed)
    good_output = sum(r.output_tokens for r in good)

    def rate(n: float) -> float:
        return n / duration_s if duration_s > 0 else 0.0

    summary = {
        "offered": offered,
        "completed": len(completed),
        "good": len(good),
        "shed": len(shed),
        "shed_rate_limited": rate_limited,
        "shed_overloaded": overloaded,
        "shed_unknown": len(shed) - rate_limited - overloaded,
        "admitted": admitted,
        "duration_s": round(duration_s, 4),
        # Over admitted requests: a clean 429 is not a failure (loadtest/slo.yaml).
        # None when the service admitted nothing, so there was nothing to succeed at.
        "success_rate": round(len(completed) / admitted, 4) if admitted else None,
        "goodput_fraction": round(len(good) / offered, 4) if offered else 0.0,
        # Goodput among the requests the service took on. Shedding lowers goodput
        # but should leave this high; a cascade drags it down.
        "admitted_goodput_fraction": round(len(good) / admitted, 4) if admitted else None,
        "requests_per_s": round(rate(len(completed)), 3),
        "output_tokens_per_s": round(rate(total_output), 2),
        "good_output_tokens_per_s": round(rate(good_output), 2),
        "ttft_p50_ms": _ms(percentile(ttfts, 50)),
        "ttft_p95_ms": _ms(percentile(ttfts, 95)),
        "ttft_p99_ms": _ms(percentile(ttfts, 99)),
        "e2e_p50_s": _round(percentile(e2es, 50)),
        "e2e_p95_s": _round(percentile(e2es, 95)),
        "e2e_p99_s": _round(percentile(e2es, 99)),
        "itl_p50_ms": _ms(percentile(itls, 50)),
        "itl_p95_ms": _ms(percentile(itls, 95)),
    }
    summary["slo_met"] = _slo_met(summary, slo)
    return summary


def _slo_met(summary: Dict, slo: Slo) -> bool:
    """Whether this level met every SLO target at once."""
    checks = [
        (summary["ttft_p95_ms"] is not None and summary["ttft_p95_ms"] <= slo.ttft_p95_ms),
        (summary["e2e_p99_s"] is not None and summary["e2e_p99_s"] <= slo.e2e_p99_s),
        (summary["success_rate"] is not None and summary["success_rate"] >= slo.success_rate),
        (summary["goodput_fraction"] >= slo.goodput_fraction),
    ]
    return all(checks)


def spike_verdict(phases: Dict[str, Dict], slo: Slo) -> Dict:
    """Did the service queue and shed through the spike, or cascade?

    ``phases`` maps ``baseline`` / ``spike`` / ``recovery`` to their summaries. The
    required behaviour (``loadtest/slo.yaml``) is: during the spike, requests the
    service admits keep the goodput target and do not fail, the excess is refused
    with clean 429s, and once the spike ends the service is back to meeting its SLO
    rather than still working off a backlog. Each check is reported on its own so a
    failure says which part broke.
    """
    target = slo.goodput_fraction
    spike = phases["spike"]
    recovery = phases.get("recovery")

    def kept(summary: Optional[Dict]) -> bool:
        value = summary.get("admitted_goodput_fraction") if summary else None
        return value is not None and value >= target

    checks = {
        "admitted_kept_goodput": kept(spike),
        "no_hard_failures": spike["success_rate"] is not None and spike["success_rate"] >= slo.success_rate,
    }
    if recovery is not None:
        checks["recovered_after_spike"] = kept(recovery)
    passed = all(checks.values())
    shed = spike.get("shed_overloaded", 0)
    adm = spike.get("admitted_goodput_fraction")
    adm_txt = "n/a" if adm is None else f"{adm:.0%}"

    if passed and shed:
        note = (f"queued and shed: {shed} clean 429s during the spike, and admitted requests "
                f"kept {adm_txt} goodput (target {target:.0%})")
    elif passed:
        note = ("absorbed the spike without shedding, so the spike stayed within capacity; "
                "check the base rate or raise --spike-multiplier")
    else:
        broken = []
        if not checks["admitted_kept_goodput"]:
            broken.append(f"admitted goodput fell to {adm_txt} during the spike")
        if not checks["no_hard_failures"]:
            sr = spike["success_rate"]
            broken.append(f"success rate {'n/a' if sr is None else f'{sr:.1%}'} (errors, not clean 429s)")
        if not checks.get("recovered_after_spike", True):
            rec = recovery.get("admitted_goodput_fraction")
            broken.append(f"recovery goodput {'n/a' if rec is None else f'{rec:.0%}'}, still working off the backlog")
        note = "cascade: " + "; ".join(broken)
    return {"passed": passed, "checks": checks, "note": note}


def sustainable_rate(sweep: Dict) -> Optional[Dict]:
    """The request rate a sweep sustained at its concurrency ceiling, if it found one.

    This is the "measured sustainable rate" the 3x spike multiplies. Returns
    ``{"rate": requests_per_s, "concurrency": ceiling}``, or ``None`` when the sweep
    has no ceiling level to read it from.
    """
    ceiling = (sweep.get("ceiling") or {}).get("ceiling_concurrency")
    if ceiling is None:
        return None
    for level in sweep.get("levels", []):
        if level.get("offered_concurrency") == ceiling and level.get("requests_per_s"):
            return {"rate": level["requests_per_s"], "concurrency": ceiling}
    return None


def find_ceiling(levels: List[Dict], slo: Slo) -> Dict:
    """The concurrency ceiling: the highest offered load that still met goodput.

    ``levels`` is the per-level summary list, each item carrying its
    ``offered_concurrency`` and ``goodput_fraction``. The ceiling is the largest
    concurrency whose goodput stayed at or above the target before the first level
    that fell below it. If every level met the target, the ceiling is at or beyond
    the top level tested (say so, do not extrapolate). If none did, the ceiling is
    below the smallest level tested.
    """
    ordered = sorted(levels, key=lambda x: x["offered_concurrency"])
    target = slo.goodput_fraction

    last_good: Optional[int] = None
    first_bad: Optional[int] = None
    for level in ordered:
        if level["goodput_fraction"] >= target:
            last_good = level["offered_concurrency"]
        else:
            first_bad = level["offered_concurrency"]
            break

    if last_good is None:
        return {
            "ceiling_concurrency": None,
            "note": "goodput target not met even at the smallest load tested; the ceiling is below it",
            "first_failing_concurrency": first_bad,
            "target_goodput": target,
        }
    if first_bad is None:
        return {
            "ceiling_concurrency": last_good,
            "note": "goodput target held at every load tested; the ceiling is at or above the top level",
            "first_failing_concurrency": None,
            "target_goodput": target,
        }
    return {
        "ceiling_concurrency": last_good,
        "note": f"goodput crossed below {target:.0%} between {last_good} and {first_bad} concurrent",
        "first_failing_concurrency": first_bad,
        "target_goodput": target,
    }


def _ms(value: Optional[float]) -> Optional[float]:
    return round(value * 1000.0, 1) if value is not None else None


def _round(value: Optional[float]) -> Optional[float]:
    return round(value, 3) if value is not None else None
