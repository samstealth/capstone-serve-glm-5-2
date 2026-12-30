# Serve GLM-5.2 like a company would

## What you'll build

You stand up the full inference service around GLM-5.2, a 753B-parameter open-weight
model: a multi-GPU vLLM engine (tensor-parallel, PagedAttention, continuous batching,
MTP speculative decoding), a gateway that authenticates, rate-limits, streams over SSE,
retries, fails over, and sheds cleanly, Kubernetes autoscaling on queue depth and
KV-cache pressure, and a load-test harness that drives the whole thing past its limit.
The one graded artifact is `loadtest/report/goodput_curve.png`: raw throughput and
goodput against offered load, with the concurrency ceiling marked where goodput crosses
the SLO.

## How to finish this capstone

You are done when:

- The vLLM engine serves your chosen precision and the gateway sits in front on `:8080`
  with auth, rate limits, retries, fallback, and shedding all live.
- A sweep has run against the gateway and written a per-level summary plus the
  concurrency ceiling to `loadtest/report/`.
- The graded artifact `loadtest/report/goodput_curve.png` is rendered and you can point
  to the load where goodput crosses the SLO (p95 TTFT ≤ 2,000 ms, p99 latency ≤ 20 s,
  success rate ≥ 99%, goodput ≥ 95% of offered). That load is your named concurrency
  ceiling.
- The 3× spike (`make spike-harness`) shows the service queue and shed with clean 429s, not
  cascade.
- Every serving number you report was measured with the harness on your own hardware,
  and every cited fact carries its source URL.

A capstone for the Vizuara inference track. You take a 753B-parameter open-weight
model, GLM-5.2, and stand up the service a company would run around it: a multi-GPU
vLLM engine, a gateway that authenticates and rate-limits and streams and fails over,
Kubernetes autoscaling on the right signal, and a load test that drives the whole
thing past its limit. The graded outcome is not a throughput number. It is a
goodput-versus-throughput curve and the named concurrency ceiling where the service
stops meeting its SLO.

The one idea, up front: **raw throughput is the wrong headline.** A server can push
more tokens per second while serving fewer users well, because the extra requests
miss their deadline. The number that matters is goodput, the share of requests that
finish inside the SLO, and the load at which goodput falls apart.

## A note on numbers

This repo runs on a laptop with no GPU cluster attached, so it never prints a serving
number as if it measured one. Every figure here is one of two kinds:

- **Cited (REF).** Model quality and hardware datasheet numbers, each carried with its
  source. We did not produce these; we quote them.
- **Measured by you (MEASURE).** TTFT, latency, success rate, goodput, the concurrency
  ceiling. These depend on your hardware, quantization, and traffic. We do not print a
  value for them. We ship the exact command that produces the value on your cluster.

A third kind is arithmetic (CALC): weight-memory sizing follows from the parameter
count by multiplication, and is shown as arithmetic. The full set of pinned facts and
sources is in [`FACTS.md`](FACTS.md); the blueprint for every part is in
[`SPEC.md`](SPEC.md).

## What you build

- **A vLLM engine tier** serving GLM-5.2 with tensor parallelism across a GPU node,
  PagedAttention for the KV cache, continuous batching, and speculative decoding
  through GLM-5.2's own Multi-Token Prediction layer. See [`engine/`](engine/).
- **A gateway** in front of it: OpenAI-compatible `/v1/chat/completions` with SSE
  streaming, API-key auth, per-identity rate limiting, bounded retries, cross-engine
  fallback, and admission control that sheds cleanly instead of queueing without
  bound. See [`gateway/`](gateway/).
- **Kubernetes deployment** with KServe (or a raw vLLM Deployment), autoscaled by KEDA
  on queue depth and KV-cache pressure rather than CPU, with a Ray Serve alternative.
  See [`deploy/`](deploy/).
- **A load-test harness** that sweeps offered load, measures TTFT / ITL / latency per
  request, finds the concurrency ceiling, and drives a 3× spike to show the service
  queue and shed instead of cascading. See [`harness/`](harness/) and
  [`loadtest/`](loadtest/).
- **Observability**: Prometheus metrics from both tiers, Grafana dashboards for
  goodput and engine internals, and alerts that fire on SLO attainment slipping. See
  [`observability/`](observability/).

## Architecture

```
client
  │  POST /v1/chat/completions   (OpenAI-compatible, stream=true)
  ▼
gateway  (gateway/app.py)
  │  1. authenticate             reject an unknown key with 401
  │  2. rate-limit per identity  refuse a greedy tenant with 429
  │  3. admit or shed            over capacity → clean 429, never an unbounded queue
  │  4. forward with retries     bounded retries, then fail over
  │     and fallback             primary → secondary → hosted
  │  5. stream SSE back          measure TTFT, ITL, end-to-end
  ▼
vLLM engine pool  (engine/serve_vllm.sh)
     tensor-parallel across a node · PagedAttention · continuous batching ·
     speculative decoding via GLM-5.2's MTP layer
  ▲
  │  scrape /metrics: num_requests_waiting, KV-cache usage
autoscaler loop  (deploy/keda-scaledobject.yaml → HPA)
     KEDA scales on queue depth and KV pressure; 0→1 by KEDA, 1→N by the HPA
```

The gateway, not the engine, owns shedding, because the edge is where a refusal is
cheap and the whole picture is visible. The engine is left to do nothing but decode.
The longer walk-through is in [`docs/architecture.md`](docs/architecture.md).

## The memory wall, in one table (CALC)

GLM-5.2 is a Mixture-of-Experts model. It activates about 40B parameters per token,
but all 753B parameters stay resident in GPU memory, because any expert may be needed
on the next token. So GPU count follows the total, not the active count. Bytes per
parameter are 2 for BF16, 1 for FP8, about 0.5 for 4-bit.

| Precision | Weight memory | 8×H100 (640 GB) | 8×H200 (1,128 GB) | 8×B200 (1,440 GB) |
|---|---|---|---|---|
| BF16 (×2) | ~1,506 GB | no | no | no (weights alone near cap) |
| FP8 (×1) | ~753 GB | no | yes, ~375 GB free for KV | yes, comfortable |
| 4-bit (×0.5) | ~376 GB | yes, with KV room | yes | yes |

So FP8 GLM-5.2 does not fit a single 8×H100 node, but it fits an 8×H200 node with
tensor-parallel size 8. On H100 the routes are 4-bit on one node, or 16×H100 across
two nodes with pipeline parallelism. The reasoning is worked out in
[`engine/quantization_notes.md`](engine/quantization_notes.md).

## Step by step

1. **Pick the precision that fits your node** using the table above and
   `engine/quantization_notes.md`. Set `MODEL_ID`, `DTYPE`, and
   `TENSOR_PARALLEL_SIZE` in your `.env` (copy `.env.example`). The default is the
   official FP8 checkpoint (`zai-org/GLM-5.2-FP8`) on one 8×H200 node. 8×H100 with
   4-bit costs less per hour, but it relies on an untested community checkpoint and
   needs a quality re-check; the notes work through why FP8 on H200 is usually
   cheaper per finished run.
2. **Serve the engine.** `make serve` launches vLLM with tensor parallelism. On a
   laptop with no GPU, `make mock-engine` runs a small streaming stub so the rest of
   the pipeline works end to end. The stub has a fixed capacity (16 decode slots by
   default, slower steps as they fill, an unbounded queue past them), so a laptop
   sweep has a real ceiling to find. It is a wiring aid, not a benchmark.
3. **Run the gateway.** `make gateway` starts the FastAPI gateway on `:8080`, pointing
   at the engine pools named in your `.env`.
4. **Point traffic at the gateway, not the engine.** The load test drives `:8080` so
   it exercises auth, rate limits, and shedding the way real traffic does. Spread the
   load over several keys (`TARGET_API_KEYS`): the gateway rate-limits per key, and a
   sweep that sends everything with one key finds that key's rate limit, not the
   service's ceiling. The harness reports each 429 as `overloaded` (admission
   control) or `rate_limited` (per-key) and warns when the second kind shows up.
5. **Sweep offered load.** `make loadtest` ramps concurrency, measures every request,
   and writes a per-level summary plus the concurrency ceiling to `loadtest/report/`.
6. **Render the curve.** `make curve` draws goodput versus throughput with the ceiling
   marked, from the run you just did.
7. **Run the spike.** `make spike-harness` sends at the sweep's measured sustainable
   rate, then 3× that, then the base rate again, on a fixed schedule whatever the
   responses (open loop, as real traffic arrives). It passes if the service queues
   and sheds with clean 429s while admitted requests keep their goodput, and is back
   within SLO in the recovery phase. It writes `loadtest/report/spike.json` and a
   timeline, `spike_timeline.png`. `make spike` is the GuideLLM variant.
8. **Read it in Grafana.** `make up` brings up the gateway, the mock engine,
   Prometheus, and Grafana together. Grafana (http://localhost:3000) opens with the
   Prometheus datasource and both dashboards already loaded, in a "GLM-5.2 serving"
   folder; Prometheus (http://localhost:9090) loads the SLO alerts from
   `observability/alerts.yaml`. Drive it with `make spike-harness` or `make loadtest`
   (both default to the stack's gateway on :8080) and watch the goodput dashboard.
   The mock exports running, waiting, and generated-token metrics under vLLM's names,
   so the engine dashboard's KV-cache and speculative-decoding panels stay empty
   until a real engine is scraped. `make down` stops it.
9. **Deploy to Kubernetes** with the manifests in `deploy/` when you have a real
   cluster: KServe or the raw vLLM Deployment, plus the KEDA ScaledObject and the HPA.

## Reproduce

Everything reads secrets from the environment. Copy `.env.example` to `.env`, fill it
in, and load it: `set -a; . ./.env; set +a`. Nothing below hardcodes a key.

```bash
# 0. Install the gateway + harness (laptop). The engine deps are GPU-only.
make install

# --- On a laptop, with no GPU: wire the whole pipeline against a stub ---------
# Four load keys, so four rate-limit buckets. One value configures the gateway and
# drives it. Export these in every shell you use below.
export GATEWAY_API_KEYS=sk-load-1:load-1,sk-load-2:load-2,sk-load-3:load-3,sk-load-4:load-4
export TARGET_API_KEYS=$GATEWAY_API_KEYS
make mock-engine          # a stub on :8000 with 16 decode slots (not GLM-5.2)
make gateway              # the gateway on :8080, in another shell
make loadtest LEVELS=1,2,4,8,16,32,64 REQUESTS=64   # a shorter sweep → loadtest/report/
make curve                # render loadtest/report/goodput_curve.png
make ceiling              # per-level table, 429s split into overloaded vs rate-limited
make spike-harness        # 3x spike → loadtest/report/spike_timeline.png (~2.5 min)
# The default gateway admits 256 at once, far past the stub's 16 slots, so past 16
# concurrent the queue builds inside the engine: the cascade, and the spike fails.
# Restart the gateway with admission control sized to the engine and run both again
# to watch it shed instead:
GATEWAY_MAX_INFLIGHT=16 GATEWAY_MAX_QUEUE=16 make gateway
make test                 # unit tests: auth, 429, SSE, fallback, shedding, SLO math, harness

# --- On a GPU cluster: serve GLM-5.2 for real --------------------------------
make serve                # vLLM, tensor-parallel, from MODEL_ID / DTYPE / TP size
make gateway              # gateway in front of the engine pool(s)
make sweep                # GuideLLM sweep: goodput vs offered load (FACTS §4)
make spike-harness        # the 3× spike: queue and shed, not cascade (or `make spike`, GuideLLM)
make curve                # the goodput-vs-throughput figure with the ceiling marked
make ceiling              # print the concurrency ceiling from the run
NODE_USD_PER_HOUR=... make cost   # self-hosted cost per 1M good tokens vs hosted price
```

## Results

The rule the results obey: cited numbers carry a source; measured numbers carry a
command and no value. You fill the measured rows by running the harness on your
hardware.

### What you are serving (REF, cited)

These describe the model's quality and its hardware, not your serving performance.

| Item | Value | Source |
|---|---|---|
| Total parameters | 753B | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| Active parameters / token | ~40B (MoE) | [artificialanalysis.ai](https://artificialanalysis.ai/models/glm-5-2) |
| Context window | 1,000,000 tokens | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| License | MIT, no regional limits | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| HLE (quality, not serving) | 40.5 | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| AIME 2026 (quality) | 99.2 | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| GPQA-Diamond (quality) | 91.2 | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| SWE-bench Pro (quality) | 62.1 | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| H100 SXM5 | 80 GB, 3.35 TB/s, ~990 dense BF16 TFLOPS | [nvidia.com/…/h100](https://www.nvidia.com/en-us/data-center/h100/) |
| H200 SXM | 141 GB, 4.8 TB/s | [nvidia.com/…/h200](https://www.nvidia.com/en-us/data-center/h200/) |
| B200 (DGX B200) | 180 GB, 8 TB/s | [nvidia.com/…/dgx-b200](https://www.nvidia.com/en-us/data-center/dgx-b200/) |

The dense TFLOPS figure is used deliberately: NVIDIA's headline Tensor Core number
includes 2:4 sparsity, and dense LLM inference gets half of it.

### The SLO you commit to (a target, not a result)

Stated up front for a 512-in / 256-out chat request. The harness reports attainment
against these; they are never phrased as achieved performance. Full file:
[`loadtest/slo.yaml`](loadtest/slo.yaml).

| SLO term | Target |
|---|---|
| p95 TTFT | ≤ 2,000 ms |
| p99 end-to-end latency | ≤ 20 s |
| Success rate under load | ≥ 99% |
| Goodput at the operating point | ≥ 95% of offered |

### What you measure (MEASURE, blank until you run it)

| Metric | How you produce it | Value |
|---|---|---|
| p95 TTFT | `make loadtest` → `loadtest/report/summary.json` | you measure |
| p99 end-to-end latency | `make loadtest` | you measure |
| Success rate under load | `make loadtest` | you measure |
| Goodput vs offered load | `make loadtest` then `make curve` | you measure |
| Concurrency ceiling | `make ceiling` | you measure |
| Behaviour under 3× spike | `make spike-harness` → `loadtest/report/spike.json` verdict + timeline | you measure |
| Self-hosted cost / 1M good tokens | `NODE_USD_PER_HOUR=… make cost` | you measure |

The graded artifact is `loadtest/report/goodput_curve.png`: two curves against offered
load, raw throughput and goodput, and the vertical line where goodput crosses the SLO.
The picture the project is about is the gap that opens between those two curves.

## What this does not do

- It does not print a serving number measured on a laptop. Every serving metric is a
  command you run on your own hardware.
- The KV-cache budget and the concurrency ceiling are hardware-specific. The table
  above sizes weights only; KV, activations, and framework overhead are measured off
  vLLM's startup log and `/metrics`, not estimated here.
- The mock engine (`make mock-engine`) is a wiring stub. Its capacity model (decode
  slots, batch slowdown, an unbounded queue) gives the sweep the right *shape*, but
  its numbers are knobs (`MOCK_*` in `.env.example`), not a model of any GPU. Any
  latency measured against it describes the stub, and the harness labels the target
  so it is never confused with a GLM-5.2 measurement.
- Quantizing to 4-bit changes the model numerically. Re-measure a slice of the quality
  benchmarks before serving a quantized checkpoint.

## Requirements and versions

The gateway and harness install on a laptop (`make install`). The engine needs CUDA
GPUs and vLLM, installed only on the serving node. Versions follow the mid-2026 line
in `FACTS.md` §4; verify each against its release page before a run, because these
libraries move quickly. Python 3.10 or newer.

## Repository layout

| Path | What it is |
|---|---|
| `engine/` | vLLM launch, engine flags, quantization fit, health probes |
| `gateway/` | the FastAPI gateway: auth, rate limit, retries, fallback, shedding, metrics |
| `envoy/` | an Envoy front-proxy variant of the gateway, and when to choose it |
| `deploy/` | Kubernetes: KServe, raw vLLM, gateway, HPA, KEDA, ServiceMonitor, Ray Serve |
| `harness/` | the pure-Python load client, the metric math, the run entrypoint, a mock engine |
| `loadtest/` | the SLO, GuideLLM sweep and spike scripts, traffic scenarios |
| `analysis/` | goodput curve, concurrency ceiling, cost-per-goodput |
| `observability/` | Grafana dashboards, Prometheus config, alert rules |
| `docs/` | architecture and the on-call runbook |
| `tests/` | gateway auth/429/SSE/fallback, admission control, SLO and goodput math |

## Citations

- Hugging Face model card, zai-org/GLM-5.2 — https://huggingface.co/zai-org/GLM-5.2
- Artificial Analysis, GLM-5.2 — https://artificialanalysis.ai/models/glm-5-2
- morphllm, GLM-5.2 overview — https://www.morphllm.com/glm-5-2
- OpenRouter, GLM-5.2 pricing — https://openrouter.ai/z-ai/glm-5.2
- NVIDIA H100 — https://www.nvidia.com/en-us/data-center/h100/
- NVIDIA H200 — https://www.nvidia.com/en-us/data-center/h200/
- NVIDIA DGX B200 — https://www.nvidia.com/en-us/data-center/dgx-b200/
- vLLM parallelism docs — https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html
- vLLM on PyPI — https://pypi.org/project/vllm/
- GuideLLM — https://github.com/vllm-project/guidellm
- KServe releases — https://github.com/kserve/kserve/releases
- KEDA scaling concepts — https://keda.sh/docs/latest/concepts/scaling-deployments/
- llm-d + KServe + vLLM — https://llm-d.ai/blog/production-grade-llm-inference-at-scale-kserve-llm-d-vllm
- 2026 Kubernetes AI stack guide — https://kubernetesguru.com/ai-ml-on-kubernetes-2026-stack-guide/

## License

MIT, matching the GLM-5.2 open weights. See [`LICENSE`](LICENSE).
