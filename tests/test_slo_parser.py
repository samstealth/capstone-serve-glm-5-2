"""The SLO file parses, and the goodput/ceiling math matches a fixed fixture.

The fixture numbers below are synthetic inputs invented to exercise the arithmetic.
They are not a measurement of any model; they are a unit test of the functions that
summarise a real run. Keeping the math under test means a surface can trust the
goodput and ceiling numbers the harness prints.
"""

from __future__ import annotations

from pathlib import Path

from harness.metrics import (
    RequestRecord, find_ceiling, is_good, percentile, spike_verdict, summarize, sustainable_rate,
)
from harness.slo import Slo, load_slo

REPO = Path(__file__).resolve().parents[1]


def _slo() -> Slo:
    return Slo(
        prompt_tokens=512,
        output_tokens=256,
        ttft_p95_ms=2000,
        e2e_p99_s=20,
        success_rate=0.99,
        goodput_fraction=0.95,
    )


def test_slo_yaml_parses_to_pinned_targets():
    slo = load_slo(REPO / "loadtest" / "slo.yaml")
    assert slo.prompt_tokens == 512
    assert slo.output_tokens == 256
    assert slo.ttft_p95_ms == 2000
    assert slo.e2e_p99_s == 20
    assert slo.success_rate == 0.99
    assert slo.goodput_fraction == 0.95
    # The per-request bounds derive from the distributional targets.
    assert slo.ttft_bound_s == 2.0
    assert slo.e2e_bound_s == 20.0


def test_percentile_linear_interpolation():
    assert percentile([], 50) is None
    assert percentile([5.0], 99) == 5.0
    # For [1,2,3,4], p50 sits halfway between the 2nd and 3rd values.
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([1, 2, 3, 4], 0) == 1
    assert percentile([1, 2, 3, 4], 100) == 4


def test_is_good_requires_success_and_both_bounds():
    slo = _slo()
    good = RequestRecord(ttft_s=0.5, e2e_s=5.0, output_tokens=256, status=200, success=True)
    slow_ttft = RequestRecord(ttft_s=3.0, e2e_s=5.0, output_tokens=256, status=200, success=True)
    slow_e2e = RequestRecord(ttft_s=0.5, e2e_s=25.0, output_tokens=256, status=200, success=True)
    failed = RequestRecord(ttft_s=None, e2e_s=None, output_tokens=0, status=500, success=False)
    assert is_good(good, slo) is True
    assert is_good(slow_ttft, slo) is False   # first token too late
    assert is_good(slow_e2e, slo) is False    # finished too late
    assert is_good(failed, slo) is False


def test_summarize_goodput_and_success_on_fixture():
    slo = _slo()
    # 8 good, 1 slow (success but misses the latency bound), 1 hard failure.
    records = []
    for _ in range(8):
        records.append(RequestRecord(ttft_s=0.4, e2e_s=4.0, output_tokens=256, status=200, success=True))
    records.append(RequestRecord(ttft_s=0.4, e2e_s=25.0, output_tokens=256, status=200, success=True))
    records.append(RequestRecord(ttft_s=None, e2e_s=None, output_tokens=0, status=0, success=False))

    s = summarize(records, slo, duration_s=10.0)
    assert s["offered"] == 10
    assert s["completed"] == 9          # nine returned a valid response
    assert s["good"] == 8               # eight met both bounds
    assert s["success_rate"] == 0.9     # 9 / 10
    assert s["goodput_fraction"] == 0.8  # 8 / 10
    # Throughput divides completed output tokens by the wall time.
    assert s["output_tokens_per_s"] == round(9 * 256 / 10.0, 2)
    assert s["good_output_tokens_per_s"] == round(8 * 256 / 10.0, 2)
    # This level misses the 95% goodput target, so slo_met is False.
    assert s["slo_met"] is False


def test_clean_429_lowers_goodput_but_not_success_rate():
    slo = _slo()
    # 6 good, 1 hard failure, 2 shed by admission control, 1 by a per-key rate limit.
    records = [RequestRecord(ttft_s=0.4, e2e_s=4.0, output_tokens=256, status=200, success=True)
               for _ in range(6)]
    records.append(RequestRecord(ttft_s=None, e2e_s=None, output_tokens=0, status=0, success=False))
    for reason in ("overloaded", "overloaded", "rate_limited"):
        records.append(RequestRecord(ttft_s=None, e2e_s=None, output_tokens=0, status=429,
                                     success=False, shed=True, shed_reason=reason))

    s = summarize(records, slo, duration_s=10.0)
    assert s["offered"] == 10
    assert s["shed"] == 3
    assert s["shed_overloaded"] == 2
    assert s["shed_rate_limited"] == 1
    assert s["shed_unknown"] == 0
    assert s["admitted"] == 7
    # A clean 429 is not a failure (loadtest/slo.yaml): success is over admitted.
    assert s["success_rate"] == round(6 / 7, 4)
    # Goodput still counts against everything offered.
    assert s["goodput_fraction"] == 0.6


def test_success_rate_is_undefined_when_everything_was_shed():
    slo = _slo()
    records = [RequestRecord(ttft_s=None, e2e_s=None, output_tokens=0, status=429,
                             success=False, shed=True, shed_reason="overloaded")
               for _ in range(4)]
    s = summarize(records, slo, duration_s=1.0)
    assert s["admitted"] == 0
    assert s["success_rate"] is None
    assert s["goodput_fraction"] == 0.0
    assert s["slo_met"] is False


def test_find_ceiling_crosses_between_two_levels():
    slo = _slo()  # goodput target 0.95
    levels = [
        {"offered_concurrency": 1, "goodput_fraction": 0.99},
        {"offered_concurrency": 2, "goodput_fraction": 0.97},
        {"offered_concurrency": 4, "goodput_fraction": 0.90},
        {"offered_concurrency": 8, "goodput_fraction": 0.60},
    ]
    ceiling = find_ceiling(levels, slo)
    assert ceiling["ceiling_concurrency"] == 2
    assert ceiling["first_failing_concurrency"] == 4


def test_find_ceiling_all_levels_pass():
    slo = _slo()
    levels = [
        {"offered_concurrency": 1, "goodput_fraction": 0.99},
        {"offered_concurrency": 2, "goodput_fraction": 0.98},
    ]
    ceiling = find_ceiling(levels, slo)
    assert ceiling["ceiling_concurrency"] == 2
    assert ceiling["first_failing_concurrency"] is None


def test_find_ceiling_none_pass():
    slo = _slo()
    levels = [{"offered_concurrency": 1, "goodput_fraction": 0.5}]
    ceiling = find_ceiling(levels, slo)
    assert ceiling["ceiling_concurrency"] is None
    assert ceiling["first_failing_concurrency"] == 1


def _phase(good=0, missed=0, shed=0, failed=0):
    """A phase summary built from counts of each outcome."""
    slo = _slo()
    recs = [RequestRecord(ttft_s=0.4, e2e_s=4.0, output_tokens=256, status=200, success=True)
            for _ in range(good)]
    recs += [RequestRecord(ttft_s=6.0, e2e_s=12.0, output_tokens=256, status=200, success=True)
             for _ in range(missed)]
    recs += [RequestRecord(ttft_s=None, e2e_s=None, output_tokens=0, status=429, success=False,
                           shed=True, shed_reason="overloaded") for _ in range(shed)]
    recs += [RequestRecord(ttft_s=None, e2e_s=None, output_tokens=0, status=502, success=False)
             for _ in range(failed)]
    return summarize(recs, slo, duration_s=30.0)


def test_spike_verdict_passes_when_it_sheds_and_keeps_admitted_goodput():
    v = spike_verdict({"baseline": _phase(good=90), "spike": _phase(good=90, shed=180),
                       "recovery": _phase(good=90)}, _slo())
    assert v["passed"] is True
    assert v["note"].startswith("queued and shed: 180 clean 429s")


def test_spike_verdict_names_a_cascade():
    v = spike_verdict({"baseline": _phase(good=90), "spike": _phase(good=40, missed=230),
                       "recovery": _phase(good=10, missed=80)}, _slo())
    assert v["passed"] is False
    assert v["checks"]["admitted_kept_goodput"] is False
    assert v["checks"]["recovered_after_spike"] is False
    assert v["note"].startswith("cascade:")


def test_spike_verdict_flags_errors_even_with_shedding():
    v = spike_verdict({"spike": _phase(good=90, shed=100, failed=10)}, _slo())
    assert v["checks"]["no_hard_failures"] is False
    assert v["passed"] is False


def test_spike_verdict_says_when_the_spike_stayed_within_capacity():
    v = spike_verdict({"spike": _phase(good=270), "recovery": _phase(good=90)}, _slo())
    assert v["passed"] is True
    assert "without shedding" in v["note"]


def test_sustainable_rate_reads_the_ceiling_level():
    sweep = {"ceiling": {"ceiling_concurrency": 16},
             "levels": [{"offered_concurrency": 8, "requests_per_s": 1.9},
                        {"offered_concurrency": 16, "requests_per_s": 2.95}]}
    assert sustainable_rate(sweep) == {"rate": 2.95, "concurrency": 16}
    assert sustainable_rate({"ceiling": {"ceiling_concurrency": None}, "levels": []}) is None
