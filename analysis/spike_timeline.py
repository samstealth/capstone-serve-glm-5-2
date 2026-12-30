#!/usr/bin/env python3
"""Render the 3x spike as a timeline: what happened to each request, by send time.

The top panel plots every admitted request's time to first token against when it was
sent, on a log scale, with the SLO's TTFT bound drawn across. The bottom panel counts
what happened to the requests sent in each window: good, admitted but missed the SLO,
refused with a clean 429, or failed. The spike phase is shaded in both.

The two outcomes the project is about look different here. When the service queues
and sheds, TTFT stays under the line through the spike and the extra requests show up
as 429s. When it cascades, TTFT climbs for as long as the spike lasts and keeps
climbing into the recovery phase while the backlog drains.

It reads ``loadtest/report/spike.json`` and ``records-spike.jsonl`` next to it, and
plots only what the run measured.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib                                               # noqa: E402

matplotlib.use("Agg")  # headless: render to a file, never open a window
import matplotlib.pyplot as plt                                # noqa: E402

from harness.metrics import RequestRecord, is_good             # noqa: E402
from harness.slo import Slo                                    # noqa: E402

GOOD, MISSED, SHED, FAILED = "#0f8f68", "#d94b4b", "#8a8a8a", "#222222"


def _slo(meta: dict) -> Slo:
    s = meta["slo"]
    return Slo(prompt_tokens=0, output_tokens=0, ttft_p95_ms=s["ttft_p95_ms"],
               e2e_p99_s=s["e2e_p99_s"], success_rate=s["success_rate"],
               goodput_fraction=s["goodput_fraction"])


def _outcome(rec: RequestRecord, slo: Slo) -> str:
    if rec.shed:
        return "shed"
    if not rec.success:
        return "failed"
    return "good" if is_good(rec, slo) else "missed"


def render(spike_path: Path, out_path: Path, bin_s: float = 2.0) -> Path:
    data = json.loads(spike_path.read_text())
    if data.get("profile") != "spike":
        raise SystemExit(f"{spike_path} is not a spike report; run the harness with --profile spike")
    records_path = spike_path.parent / "records-spike.jsonl"
    fields = RequestRecord.__dataclass_fields__
    records = [RequestRecord(**{k: v for k, v in json.loads(line).items() if k in fields})
               for line in records_path.read_text().splitlines() if line.strip()]
    if not records:
        raise SystemExit(f"no records in {records_path}")

    slo = _slo(data["meta"])
    secs = data["phase_seconds"]
    spike_window = (secs, 2 * secs)
    end = 3 * secs

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(9, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]}
    )
    for ax in (top, bottom):
        ax.axvspan(*spike_window, color="#d98a00", alpha=0.10, lw=0)
        ax.grid(True, linestyle=":", alpha=0.4)

    # Top: TTFT of every admitted request that produced a token.
    colours = {"good": GOOD, "missed": MISSED}
    for outcome in ("good", "missed"):
        pts = [(r.sent_s, r.ttft_s) for r in records
               if r.ttft_s is not None and _outcome(r, slo) == outcome]
        if pts:
            xs, ys = zip(*pts)
            top.scatter(xs, ys, s=9, color=colours[outcome], alpha=0.75, lw=0,
                        label="met the SLO" if outcome == "good" else "admitted, missed the SLO")
    top.axhline(slo.ttft_bound_s, color=MISSED, linestyle="--", linewidth=1)
    top.set_yscale("log")
    # Keep the bound line off the top edge, and label it at the right, away from the
    # legend, so it reads the same whether TTFT stays low or climbs past it.
    top.set_ylim(top=max(top.get_ylim()[1], slo.ttft_bound_s * 3))
    top.text(end * 0.995, slo.ttft_bound_s * 1.08, f"TTFT bound {slo.ttft_bound_s:g}s",
             color=MISSED, fontsize=8, va="bottom", ha="right")
    top.set_ylabel("time to first token (s)")
    top.legend(loc="upper left", fontsize=8)
    for name, x in (("baseline", secs / 2), ("3x spike", secs * 1.5), ("recovery", secs * 2.5)):
        top.text(x, 1.02, name, transform=top.get_xaxis_transform(), ha="center",
                 fontsize=9, color="#555555")

    # Bottom: outcome counts per send-time window.
    nbins = max(1, int(round(end / bin_s)))
    counts = {k: [0] * nbins for k in ("good", "missed", "shed", "failed")}
    for r in records:
        i = min(nbins - 1, int((r.sent_s or 0.0) / bin_s))
        counts[_outcome(r, slo)][i] += 1
    lefts = [i * bin_s for i in range(nbins)]
    base = [0] * nbins
    for key, colour, label in (("good", GOOD, "good"), ("missed", MISSED, "missed SLO"),
                               ("shed", SHED, "429 (shed)"), ("failed", FAILED, "failed")):
        if any(counts[key]):
            bottom.bar(lefts, counts[key], width=bin_s, bottom=base, align="edge",
                       color=colour, label=label, lw=0)
            base = [b + c for b, c in zip(base, counts[key])]
    bottom.set_ylabel(f"requests / {bin_s:g}s")
    bottom.set_xlabel("send time (s)")
    bottom.set_xlim(0, end)
    bottom.legend(loc="upper left", fontsize=8, ncol=4)

    verdict = data["verdict"]
    fig.suptitle(f"3x spike: {'PASS' if verdict['passed'] else 'FAIL'}", fontsize=12)
    caption = (
        f"Measured on {data['meta'].get('base_url', 'the target endpoint')}. "
        f"Base {data['base_rate']:g} req/s, spike {data['base_rate'] * data['spike_multiplier']:.2f} req/s, "
        f"{secs:g}s per phase.\n{verdict['note']}"
    )
    for warning in data.get("warnings", []):
        caption += f"\nWarning: {warning}"
    fig.text(0.5, -0.01, caption, ha="center", va="top", fontsize=8, color="#555555", wrap=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", default="loadtest/report/spike.json")
    p.add_argument("--out", default="loadtest/report/spike_timeline.png")
    args = p.parse_args(argv)
    report = Path(args.report)
    if not report.exists():
        raise SystemExit(f"no spike report at {report}; run `make spike-harness` first")
    print(f"wrote {render(report, Path(args.out))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
