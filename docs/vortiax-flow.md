# Vortiax Flow: MoE expert streaming

How the streaming is configured. Every setting below keeps the output exact unless it says otherwise: it changes what is read
and when, never what is computed.

## Command-line options

Shared by the llama.cpp tools (`common/arg.cpp`) and `llama-bench`:

| Option | |
|---|---|
| `--moe-stream` | read the routed experts from disk on demand; needs a reordered GGUF (resident tensors first, experts last) |
| `--moe-stream-cache <NG\|Ns>` | expert cache: memory budget in GiB (`4`) or exact slots per layer (`64s`); implies `--moe-stream` |
| `--moe-stream-io-threads <n>` | read threads (default: auto) |
| `--moe-stream-direct` | `O_DIRECT` reads, bypassing the page cache |

## Defaults applied by the tools

With `--moe-stream`, `common_moe_stream_defaults` sets these variables when they are not already set
(`LLAMA_MOE_STREAM_DEFAULTS=0` skips all of them; the list is printed at load):

| Variable | Value | |
|---|---|---|
| `GGML_METAL_HOST_OPS_POLL` | `1` | the CPU waits for the expert stops by polling, so the GPU resumes sooner (costs one spinning thread while a token runs) |
| `LLAMA_MOE_PRED_ROUTER` | `q8_0` | the learned n-1 predictor in q8_0 |
| `LLAMA_MOE_STREAM_AUTO` | `1` | standard per-layer cache split and a prefetch threshold that follows the disk |
| `LLAMA_MOE_STREAM_AUTO_STATE` | `<model>.auto` | the threshold reached is kept next to the model for the next load |
| `LLAMA_MOE_PRED_ROUTER_FILE` | `model` or `<model>.n1.vpr` | n-1 predictor from the GGUF (`vx.pred.n1`) or from a file next to it |
| `LLAMA_MOE_PRED_REUSE_FILE`, `LLAMA_MOE_STREAM_EVICT_W` | `model` or `<model>.reuse.vpr` | future-use predictor for the eviction, with the weights it was trained for |

Layers whose cache holds all their experts are loaded whole and lose their stop (`LLAMA_MOE_STREAM_FULL_STATIC=0` keeps them
streamed).

The Vortiax Flow GGUFs carry a pruned LM head (`output.kept`). With it the context reserves at most 32 outputs per batch
(enough for generation, several sequences and speculative drafts) instead of one per token: with a 4096-token batch the
compute buffer goes from 9.5 GB to 1.3 GB (MedGemma). A batch that asks for more outputs fails with a message;
`LLAMA_N_OUTPUTS_MAX=N` sets another limit and `LLAMA_N_OUTPUTS_MAX=0` restores one output per token.

## Main variables

| Variable | |
|---|---|
| `LLAMA_MOE_STREAM_LAYER_WEIGHTS=w0,w1,…` | per-layer weights for the cache split (replaces the standard curve) |
| `LLAMA_MOE_STREAM_PROB_TAU=τ` | probability above which a predicted expert is prefetched (default 0.20; the iPhone profiles use 0.05-0.15) |
| `LLAMA_MOE_STREAM_EVICT_REUSE=0\|1` | eviction by predicted future use |
| `LLAMA_MOE_STREAM_OVERLAP=0` | do not compute the shared expert during the expert stop |
| `LLAMA_MOE_STREAM_PRINT_STATS=1` | per-layer misses, late prefetches and waits at the end |
| `LLAMA_MOE_STREAM_EMULATE_MBPS=N` | throttle the reads to N MB/s (to study a slower disk, e.g. a phone's, on a Mac) |
| `GGML_METAL_IQ2XXS_CONST_TABLES=1`, `GGML_METAL_IQ2XS_CONST_TABLES=1` | IQ2 kernels with their tables in constant memory (faster on the A20, same values) |
| `GGML_METAL_TENSOR_ENABLE=1` | Metal 4 tensor API for the prefill (faster on the A20; **changes some tokens**) |

### Fast prefill

| Variable | |
|---|---|
| `VX_PF_FULL=1` | whole-layer prefill: batches of 1,024 tokens or more (`VX_PF_FULL_MIN`) read every expert of a layer once, with large reads; use `n_ubatch` 4096 (2048 for Inkling and Qwen3.8, whose compute buffers are larger) |
| `VX_PF_KEEP=n` | looped models: keep up to `n` layers that run more than once in memory for the whole batch, if the borrowed cache has room |
| `VX_PF_BORROW=0` | own staging buffers instead of borrowing the decode cache of the last layers |
| `VX_REL_BLOCK=n` | Inkling: attention in blocks of `n` queries (512; `0` = in one go) |
| `GGML_METAL_FUSED_*`, `GGML_METAL_MM_*`, `GGML_METAL_GDN_CHUNK*`, `GGML_METAL_DEQUANT_F16`, `VX_HC_NORM_F16` | fused and half-precision prefill kernels (**change the rounding**; measured for Qwen4 only) |

The full set is in [iphone-18-qwen4.env](iphone-18-qwen4.env). Experimental and off by default:
`LLAMA_HEAD_SHORTLIST=q1_0:1024` (two-stage output head; it changes some tokens and its quality has not been measured).

## Predictors

The predictors are small linear models trained on traces of the model. In the published GGUFs they are raw byte tensors
`vx.pred.<kind>`, outside the weights (the loader skips them), and each one is used by setting its variable to `model` (or to
a file path):

| Kind | Variable | Predicts |
|---|---|---|
| `n1` | `LLAMA_MOE_PRED_ROUTER_FILE` | the experts of the next layer |
| `n2`, `n3` | `LLAMA_MOE_PRED_ROUTER2_FILE`, `LLAMA_MOE_PRED_ROUTER3_FILE` | two and three layers ahead (staircase) |
| `l0` | `LLAMA_MOE_PRED_ROUTER0_FILE` | the first layers of the next token, from a layer near the end |
| `token` | `LLAMA_MOE_PRED_TOKEN_FILE` | the same, with the sampled token as a hint |
| `reuse` | `LLAMA_MOE_PRED_REUSE_FILE` | the future use of each cached expert, for the eviction |

The staircase predictors (`n2`, `n3`, `l0`, `token`) also need the layers they act on (`LLAMA_MOE_STREAM_AHEAD2_LAYERS`,
`LLAMA_MOE_STREAM_AHEAD3_LAYERS`, `LLAMA_MOE_STREAM_L0_FROM`, …). The settings used on the iPhone for each model are in its
model card.

## Measuring

- Compare the text as well as the speed: a change to the engine must give the same greedy text.
- `llama-bench --real <file>` takes the prompt and the generation from a real text; random tokens (`tg128`) do not reuse
  experts and understate streaming.
- On a phone, measure cold, with long rests between runs: heat lowers the GPU clock and favours whatever runs first.
