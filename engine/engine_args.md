# vLLM engine arguments, and why we set each one

Every flag `serve_vllm.sh` passes, what it does, and how to reason about its value on
your hardware. The numbers that matter for sizing come from `FACTS.md` §2 and §3.
Verify the flag names against the vLLM version you install, because the engine's CLI
moves between releases. GLM-5.2 needs vLLM 0.24.0 or newer, and vLLM's recipe pins
0.28.0 (`FACTS.md` §4).

## `--tensor-parallel-size N`

Splits each layer's weight matrices across `N` GPUs inside one node, using the
Megatron-LM algorithm. This is how a model whose weights do not fit on one GPU is
served at all. GLM-5.2 in FP8 is about 753 GB of weights (`FACTS.md` §3), so it
cannot sit on a single 80 GB H100. With `--tensor-parallel-size 8` the weights are
divided across the eight GPUs of a node, and each decode step runs across all eight
with an all-reduce between them.

Pick `N` from the node-fit table in `quantization_notes.md`. A larger `N` buys VRAM
headroom for weights and KV cache, at the cost of more per-step communication.

## `--pipeline-parallel-size M`

Splits the layers across `M` nodes. Use it when even a full node of tensor
parallelism does not hold the weights plus a usable KV budget. FP8 GLM-5.2 fits on a
single 8×H200 node, so `M=1` there. On 8×H100 it does not fit in FP8, so the two
routes are 4-bit on one node, or 16×H100 with `--tensor-parallel-size 8
--pipeline-parallel-size 2` across two nodes.

## `--dtype` and `--quantization`

The weight precision. `bfloat16` is 2 bytes per parameter (about 1.5 TB for GLM-5.2,
does not fit a single node), `fp8` is 1 byte (about 753 GB), a 4-bit method is about
0.5 byte (about 376 GB ideal; real checkpoints are larger, `FACTS.md` §3.1).
`serve_vllm.sh` maps `DTYPE` to flags:

- `auto` (the default) for a checkpoint that is already quantized, such as
  `zai-org/GLM-5.2-FP8` or a compressed-tensors 4-bit repo. vLLM reads the scheme
  from the checkpoint's config, so no `--quantization` flag is passed.
- `fp8` quantizes a BF16 checkpoint to FP8 while loading. It works, but it downloads
  the ~1.5 TB BF16 weights first.
- `awq` / `gptq` for a 4-bit checkpoint in those classic formats.
- `bfloat16` loads unquantized.

Which precision you need is a node-fit and cost question, worked in
`quantization_notes.md`.

## `--gpu-memory-utilization 0.90`

The fraction of each GPU's memory vLLM claims. Whatever is left after the weights
becomes the KV-cache pool, which sets how many tokens can be in flight at once. A
higher value gives more KV room and higher sustainable concurrency, but leaves less
slack for activation spikes and fragmentation. Read the KV budget vLLM actually
allocates off its own startup log rather than estimating it; the bytes-per-token
figure for GLM-5.2 is a MEASURE, not a pinned number (`FACTS.md` §3).

## `--max-model-len 131072`

The longest sequence the engine will admit. GLM-5.2 supports up to 1,000,000 tokens,
but the KV cache for a request grows with its length, so admitting a million-token
request reserves a large slice of the pool. Most deployments cap this well below the
model maximum to keep the KV budget spread across many concurrent requests. Raise it
only for a workload that needs long context, and re-measure the concurrency ceiling
when you do.

## `--enable-chunked-prefill`

Breaks a long prompt's prefill into chunks that interleave with decode steps for
other requests. Without it, one long prefill blocks the batch and spikes TTFT for
everyone waiting. With it, prefill and decode share the GPU, which flattens TTFT
under mixed traffic. This directly serves the p95 TTFT target in the SLO.

## `--speculative-config '{"method": "mtp", "num_speculative_tokens": 5}'`

Turns on speculative decoding using GLM-5.2's own Multi-Token Prediction layer
(`FACTS.md` §1). The MTP layer proposes several tokens per step and the main model
verifies them in one pass, so accepted tokens come nearly for free. GLM-5.2's card
reports acceptance length improved by up to 20%. The number of speculative tokens is
a tuning knob, set by `MTP_NUM_SPECULATIVE_TOKENS`: start at 5 (the value in vLLM's
8×H200 recipe), then measure accepted-tokens-per-step and end-to-end ITL, and raise
or lower it. Set it to 0 to run without speculative decoding, which is the baseline
the speedup is measured against. The speedup is a MEASURE on your traffic, not a
number this repo prints.

## `--kv-cache-dtype fp8`

Stores the KV cache in FP8 instead of the model dtype, which roughly halves the bytes
per cached token and so fits about twice as many tokens in flight in the same pool.
vLLM's GLM-5.2 recipe uses it. Set by `KV_CACHE_DTYPE` (`auto` keeps the model
dtype). It can cost some accuracy, so check a quality slice with it on.

## `--served-model-name zai-org/GLM-5.2 <MODEL_ID>`

The model names the API answers to. `SERVED_MODEL_NAME` (default `zai-org/GLM-5.2`)
comes first, and the checkpoint id is accepted too, so clients keep sending the same
name whichever checkpoint variant is loaded.

## Flags to consider adding

- `--enable-prefix-caching` when many requests share a long system prompt; it reuses
  the shared prefix's KV instead of recomputing it.
- `--max-num-seqs` to cap the engine-side batch. The gateway's admission control is
  the primary defence, but this bounds the batch the engine itself will assemble.
