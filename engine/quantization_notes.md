# Which precision fits which node

GLM-5.2 is a Mixture-of-Experts model. It activates about 40B parameters per token,
but all 753B parameters live in GPU memory at once, because any expert may be needed
on the next token. So memory sizing uses the total count, 753B, not the active 40B.
This is the single fact that decides your GPU count.

## Weight memory by precision (CALC from `FACTS.md` §3)

Bytes per parameter: BF16 = 2, FP8 = 1, 4-bit ~= 0.5. Multiplying by 753B:

| Precision | Weight memory | Arithmetic |
|---|---|---|
| BF16 | ~1,506 GB (~1.5 TB) | 753e9 x 2 bytes |
| FP8 | ~753 GB | 753e9 x 1 byte |
| 4-bit (w4) | ~376 GB | 753e9 x 0.5 byte |

These are weights only. The KV cache, activations, and framework overhead are
additional, and the KV budget in particular depends on `--gpu-memory-utilization`,
`--max-model-len`, and the tensor-parallel layout. That budget is a MEASURE: read it
off vLLM's startup log on the target cluster rather than estimating it here.

## Node fit (weights only; leave room for KV)

Aggregate VRAM per 8-GPU node, from `FACTS.md` §2:

| Node | Aggregate VRAM | FP8 weights (~753 GB) | Route |
|---|---|---|---|
| 8 x H100 (80 GB) | 640 GB | does not fit | 4-bit on one node (~376 GB ideal; the real community checkpoint is 474 GB), or 16 x H100 across two nodes (TP 8, PP 2) |
| 8 x H200 (141 GB) | 1,128 GB | fits, ~375 GB free | tensor-parallel 8; the rest serves KV + activations |
| 8 x B200 (180 GB) | 1,440 GB | fits comfortably | larger KV budget, so a higher sustainable concurrency |

## Which route is cheaper (snapshot of 2026-12-30)

The two single-node routes are FP8 on 8 x H200 and 4-bit on 8 x H100. Prices and
checkpoint sizes are REF from `FACTS.md` §3.1; the rest is arithmetic (CALC).

| | 8 x H200, FP8 | 8 x H100, 4-bit |
|---|---|---|
| Node price | $30.32/hr | $21.82/hr (28% less) |
| Checkpoint | official `zai-org/GLM-5.2-FP8` | community `cyankiwi/GLM-5.2-AWQ-INT4`, 474 GB |
| Room for KV at `--gpu-memory-utilization 0.90` | ~1,015 GB claimable − ~753 GB weights ≈ 260 GB | 576 GB claimable − 474 GB ≈ 100 GB |
| vLLM support | documented recipe, MTP included | no tested vLLM version, GPU or MTP support stated |
| Quality | the model as released | unmeasured; must be re-checked before serving (step 4 below) |

**Per hour, 8 x H100 is cheaper. Per finished capstone, 8 x H200 FP8 is the
recommended route,** for three reasons:

1. **The saving is small and scales with hours.** It is $8.50 per node-hour. Over a
   session of T hours the H100 route saves 8.50 x T dollars, and it pays for itself
   only if it adds fewer than 8.50 x T / 21.82 ≈ 0.39 x T extra hours. For a
   4-hour session that is about 1.6 hours.
2. **The 4-bit route adds hours.** Re-checking quality on a slice of the §1.1
   benchmarks is required before a quantized model serves traffic, and the
   community checkpoint has no tested vLLM version or MTP support. One problem to
   debug uses up the margin.
3. **It changes what you measure.** About 100 GB of KV room against about 260 GB means
   fewer requests fit in flight, so the ceiling you report would come from 4-bit
   memory limits rather than from the model you set out to serve.

The cheapest lever is the same on either route: do everything that runs on a laptop
first (`make mock-engine`, the sweep, the spike, the dashboards), then rent the node
only for the GPU steps and shut it down as soon as the report is written. The
download is billed time too: the official FP8 checkpoint is smaller than the BF16
repo the old default pulled (`DTYPE=fp8` on `zai-org/GLM-5.2` downloads ~1.5 TB).

## How to choose

1. **Start from the node you have.** The table tells you whether FP8 fits. On H200
   or B200 it does; on H100 it does not.
2. **On 8 x H100, pick a route deliberately.** 4-bit on a single node is the simpler
   option. It halves the weight memory to about 376 GB, which fits with a healthy KV
   pool, at some quality cost you should measure against the `FACTS.md` §1.1
   benchmarks before shipping. Two-node 16 x H100 keeps FP8 quality but adds
   cross-node pipeline-parallel communication and a second node's cost.
3. **Prefer the fewest GPUs that hold FP8 weights plus a KV budget big enough for
   your target concurrency.** More KV room is what raises the concurrency ceiling,
   and the ceiling is what the load test measures.
4. **Re-measure quality after quantizing.** A 4-bit checkpoint is a different model
   numerically. Run a small slice of the `FACTS.md` §1.1 benchmarks and confirm the
   drop is acceptable for your use before it serves traffic.

## The sparsity caveat, so a compute estimate is not off by 2x

NVIDIA's headline Tensor Core TFLOPS include 2:4 structured sparsity. Dense LLM
inference uses the dense figure, which is half the headline (`FACTS.md` §2). If you
estimate prefill compute time from a datasheet TFLOPS number, use the dense column,
or the estimate is optimistic by a factor of two. Decode is memory-bandwidth bound,
not compute bound, so for decode the number that matters is HBM bandwidth (3.35 TB/s
on H100, 4.8 TB/s on H200), not TFLOPS at all.
