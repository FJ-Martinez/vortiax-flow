# Vortiax Flow

**A llama.cpp fork that runs Mixture-of-Experts models larger than the memory of the device, by streaming the experts from
the SSD.** It was built for the iPhone, where iOS gives an app about 6 GB, and it also works on the Mac with the usual llama.cpp
tools (`llama-cli`, `llama-server`, `llama-bench`).

Qwen4 35B-A3B (23.7 GB of files) reads the prompt at **~860 tokens per second** and generates **~45 tokens per second in a
chat, up to 59 writing code,** on an iPhone 18 Pro Max with its multi-token prediction layer (MTP), ~31 without it, fully offline.
NemoChonk Nano 95B-A7B, a 28.3 GB file, runs at **~26 tokens per second in prose and up to 31 writing code** on the same phone
with 12 GB of RAM.

[Website](https://vortiax.es) · [Models on Hugging Face](https://huggingface.co/FJ-Martinez) · [LinkedIn](https://www.linkedin.com/in/fj-martinez) · [X](https://x.com/vortiax)

## Speed on the iPhone 18 Pro Max

iPhone 18 Pro Max (A20 Pro, 12 GB of RAM, 6.1 GB per app with the increased memory limit entitlement). Greedy decoding with
the engine's default settings for each model. Every file is larger than what iOS lets the app keep in memory.

| Model | Files | Generation | Prefill | Prefill v0.1 |
|---|---|---|---|---|
| LFM2.5 24B-A2B | 7.5 GB | 58 tok/s | **1,120 tok/s** | 623 tok/s |
| Qwen3.6 35B-A3B (UD-IQ2_XXS) | 10.8 GB | 42 tok/s | **943 tok/s** | 340 tok/s |
| Gemma 4 26B-A4B | 9.9 GB | 35 tok/s | **747 tok/s** | 303 tok/s |
| Nemotron 3.5 Lightning 30B-A3B (ternary) | 9.8 GB | 37 tok/s | **502 tok/s** | – |
| MedGemma 2 26B-A4B | 10.2 GB | 32 tok/s | **745 tok/s** | – |
| Kolibri 1.1 (75B) | 18.9 GB | 32 tok/s | **573 tok/s** | 251 tok/s |
| MiniCPM5 15B-A2.5B (Q4_K_M) | 9.2 GB | 39.5 tok/s | **861 tok/s** | – |
| Qwen4 35B-A3B (UD-IQ2_XXS) | 12.2 + 11.5 GB | 31 tok/s (**~45 with MTP in chat, up to 59 in code**) | **864 tok/s** | ~860 tok/s |
| Flint 40B-A2.5B | 11.9 GB | 31 tok/s | **825 tok/s** | 292 tok/s |
| Inkling 2 Mini | 9.1 GB | 19 tok/s | **291 tok/s** | 124 tok/s |
| NemoChonk Nano 95B-A7B Preview (UD-IQ2_XXS) — *MTP new in v0.6* | 28.3 GB | 22.7 tok/s (**~26 with MTP in prose, up to 31 in code**) | **249 tok/s** | – |
| Qwen3.8 Flash Next (~125B) | 66 GB | 14.6 tok/s | **137 tok/s** | 69 tok/s |

Generation: tokens 10-149 of the answer with the phone cold (Qwen4 and Qwen3.8 on 2026-12-13, MedGemma and Nemotron on
2026-12-15, MiniCPM5 on 2026-12-22, the others on 2026-12-10; NemoChonk: mean of 3 chat answers on 2026-12-25).
Prefill: a prompt of 2,400-3,200 tokens, best of two runs on 2026-12-15 (one run for MiniCPM5, on
2026-12-22, and for NemoChonk, on 2026-12-28), with whole-layer prefill (batches of 4,096 tokens; 2,048 for Inkling and Qwen3.8, and Inkling with
`VX_PF_KEEP`). Prefill v0.1: 2,000-2,400 tokens in batches of 512.

With MTP (Qwen4, NemoChonk and Qwen3.6, whose files carry an MTP layer):

- Qwen4, draft of up to 4 tokens: 45.2 tok/s in chat (chat sampling, mean of 3 long answers) and 46.1 tok/s with thinking on
  (2026-12-21). Writing an HTML+CSS page, 59.3 tok/s with v0.6 (greedy, 1,387 tokens, best result, 2026-12-28); v0.5 gave
  53.6 on longer pages of 3,000-4,000 tokens.
- NemoChonk, draft of up to 3 tokens: 26.0 tok/s in Spanish prose (greedy, mean of 3 chat answers) and up to 31 writing an
  HTML+CSS page of 441 tokens (greedy, best result).
- Qwen3.6: ~44 tok/s in chat.

A phone that has been generating for several minutes heats up and slows down: long conversations drop to 20-30 tok/s.
The iPhone figures use the draft loop of our iOS app (a confidence threshold per draft position, a cut on the cumulative
probability of the chain, catch-up of the MTP layer merged with the draft), which is not part of this repository yet; the
per-step thresholds are, as `--spec-draft-p-min auto`. `llama-server --spec-type draft-mtp` runs the same MTP layer with
llama.cpp's own loop. Its best draft length depends on the text: long drafts pay off in code, not in prose. Qwen4 on a
MacBook Pro M1 Pro (16 GB), `--moe-stream-cache 8`, greedy, 400 tokens, second run:

| `--spec-draft-n-max` | Code (Tetris in HTML) | Prose |
|---|---|---|
| no MTP | 29.5 tok/s | 29.5 tok/s |
| 2 | 37.7 tok/s | 29.1 tok/s |
| 3 | 43.8 tok/s | 27.8 tok/s |
| 5 | **46.2 tok/s** | 22.7 tok/s |

With Qwen3.6 on the same Mac, drafts of 1 and 2 tokens were slower than no MTP (28 against 37 tok/s over four short texts).

## How it works

A MoE layer has many experts (256 in Qwen4) but each token uses a few of them (8 plus a shared one). Vortiax Flow keeps
everything that every token needs in memory and reads the routed experts from the SSD just before they are used:

1. **Reordered GGUF.** Same bytes, another order: the resident tensors (attention, shared experts, router, embeddings,
   output head) come first and are memory-mapped; the routed experts (`*_exps`) go at the end and are never mapped.
2. **Expert cache per layer.** Experts are read with `pread` into a cache that lives in a shared Metal buffer. Its size is
   set from the memory left (on iOS, the jetsam limit, the GPU working set and the physical RAM) and split among the layers.
3. **Learned prefetch.** Small trained predictors guess which experts the next layers (and the first layers of the next token)
   will use, so the reads start while the GPU is still computing. The eviction uses the predicted future use of each expert.
4. **The GPU does not wait.** While the experts of a layer arrive, the GPU computes the shared expert; the stop for missing
   experts is a host op inside the graph, waited by polling. Metal kernels tuned for the A20 (IQ2 tables in constant memory,
   fused MoE routing) and the Metal 4 tensor API for the prefill.
5. **MTP.** For models with a multi-token prediction layer, the draft is verified in one batch; the expert reads of the
   verification are merged.

**Exactness.** Streaming, caching and prefetching never change the output: they decide what is read and when, not what is
computed, and this is checked with a fingerprint of the greedy text. Some optional GPU kernels do round differently, so the text
can differ from the plain path; they are off by default:

- the Metal 4 tensor API (faster prefill on the A20) and batched MTP verification;
- the half-precision A20 kernels that NemoChonk uses for batches of 2-5 tokens (`GGML_METAL_IQ2_FAST`, `GGML_METAL_KQ_R1`);
- the Qwen4 prefill kernels that take it from ~345 to ~865 tok/s. Their KL divergence against the Q8_0 model is the same as
  without them. One of them (`GGML_METAL_FUSED_MMID_REDUCE`) adds in a non-fixed order, so prompts of 64 tokens or more may
  not give bit-identical text from run to run; leave it at `0` for reproducible output.

The exact settings behind the figures are in [docs/iphone-18-qwen4.env](docs/iphone-18-qwen4.env) and
[docs/iphone-18-nemochonk.env](docs/iphone-18-nemochonk.env).

## What is new in v0.6

**NemoChonk Nano 95B-A7B with MTP: from 17 to ~26 tok/s in prose and up to 31 writing code** on the iPhone 18 Pro Max. Based on
llama.cpp v1.2.0, as v0.5.

- **MTP layer fine-tuned on the 2-bit model.** The dense part of the layer (77M parameters) was trained on the hidden states of
  the UD-IQ2_XXS model, with 10,226 conversations answered by the model itself. The
  [new GGUF](https://huggingface.co/FJ-Martinez/NemoChonk-Nano-95B-A7B-Preview-VortiaxFlow-GGUF) (28.3 GB) carries the layer, a
  pruned copy of the output head and 4 learned predictors; the 40 blocks of the model are untouched.
- **Cheaper verification of drafts (batches of 2-5 tokens).** Half-precision IQ1/IQ2 expert kernels, Q4_K/Q5_K/Q6_K kernels for
  several columns and fused small operations. The ones that round differently are off by default.
- **Exact demand reads.** The exact list of experts of each NemoChonk block goes to the urgent read queue
  (`VX_EXACT_DEMAND`), and a draft can wait only for its best experts (`VX_MTP_DRAFT_READ_K`). Both off by default.
- **Qwen4: prefetches chosen by evidence** in batches of 2-5 tokens (`VX_QWEN_PREFETCH=1`): a small learned model decides which
  absent experts are worth a read. Writing an HTML+CSS page, 58.4 → 59.3 tok/s on the same day, same length; prose ties. It costs
  about twice the CPU time.
- **Fixes.** A Q4_K dequantization in Metal lost accuracy by dividing in half precision, so greedy texts of models with Q4_K
  tensors can change. Fused reductions no longer depend on where the tensors are in memory. The Metal graph optimizer no longer moves
  operations ahead of an expert stop. Readers are woken up when a prefetch list fills the cache.
- The macOS tools of the release run on macOS 14 or later (v0.5 needed macOS 27).
- Not in this release: Unsloth's new Dynamic v3.5 quant of Qwen4 (2026-12-28). The MTP layer has to be fine-tuned again for it.

## What was new in v0.5

**Two new models and a new MTP layer for Qwen4.** Based on llama.cpp v1.2.0, as v0.4.

| Model | iPhone 18 Pro Max | License |
|---|---|---|
| [MiniCPM5 15B-A2.5B](https://huggingface.co/FJ-Martinez/MiniCPM5-15B-A2.5B-VortiaxFlow-GGUF) (OpenBMB), Q4_K_M, 9.2 GB | 39.5 tok/s, prefill 861 tok/s | Apache 2.0 |
| [NemoChonk Nano 95B-A7B Preview](https://huggingface.co/FJ-Martinez/NemoChonk-Nano-95B-A7B-Preview-VortiaxFlow-GGUF) (Mistral AI, NVIDIA), UD-IQ2_XXS, 26.8 GB | 17.3 tok/s, prefill 223 tok/s | Mistral 5 Ecosystem Open-Weight License |

- **Qwen4 35B-A3B:** part of its MTP layer was retrained again on this quantization, with the 4 draft steps chained as in
  inference, and drafts and verification read the Q5_K output head through a 1-bit shortlist of 1,024 tokens
  (`LLAMA_HEAD_SHORTLIST=q1_0:1024`). 45.2 tok/s in chat, 53.6 writing code, 46.1 with thinking on.
- Expert streaming for `minicpm5_moe`, with the shared expert overlapped with the reads and fused gate/up expert tensors.
- NemoChonk (`nemochonk`), ported from [ggml-org/llama.cpp#35028](https://github.com/ggml-org/llama.cpp/pull/35028), with
  expert streaming. Its router runs on the pre-attention shortcut, so the experts of each MoE block are read while attention
  runs (`VX_NEMOCHONK_EARLY_PF`), and a learned n-1 predictor inside the GGUF issues the reads of the next MoE block one
  block earlier (`VX_NEMOCHONK_PRED=0` turns it off). Both give the same output.
- `LLAMA_UBATCH_INIT=n` reserves the first compute buffers for ubatches of `n` tokens; they still grow up to `n_ubatch`
  for long prompts.
- `--spec-draft-p-min` takes `auto` (per-step curve 0.40, 0.20, 0.75, 0.80) or a list of per-step thresholds.

## What was new in v0.4

**Based on llama.cpp v1.2.0** (16 December 2026, ggml 1.3.0). This version is an update of the llama.cpp base: no model or
speed changes. All 10 streamed models give the same greedy text as v0.3 on the Mac, and the ones on the iPhone 18 Pro Max
the same text and speed there too (Qwen4 with and without its MTP draft).

- Upstream renamed Kolibri to Bienenelfe; GGUFs with the old architecture name still load.
- Upstream's draft models can share the compute buffers of the main model. With expert streaming that is off by default
  (the expert cache lives in those buffers); `LLAMA_SHARE_COMPUTE_BUFFERS=1` turns it on.
- Prebuilt binaries for v0.4 in the release, as in v0.3.

## What was new in v0.3

**Two new models**, both with expert streaming, learned predictors inside the GGUF and whole-layer prefill:

| Model | iPhone 18 Pro Max | License |
|---|---|---|
| [MedGemma 2 26B-A4B](https://huggingface.co/FJ-Martinez/medgemma-2-26B-A4B-it-VortiaxFlow-GGUF) (Google) | 32.3 tok/s, prefill 745 tok/s | Health AI Developer Foundations terms (see the notice below) |
| [Nemotron 3.5 Lightning 30B-A3B, ternary](https://huggingface.co/FJ-Martinez/Nemotron-3.5-Lightning-30B-A3B-Ternary-VortiaxFlow-GGUF) (NVIDIA, Nota AI) | 37.4 tok/s, prefill 502 tok/s | OpenMDW-1.1; commercial use permitted |

> **MedGemma 2 is not for diagnosis or treatment.** Its output is general medical information, not medical advice, and must
> not be used for clinical decisions. It is a research and development model from Google, subject to the
> [Health AI Developer Foundations Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms) and
> [Prohibited Use Policy](https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy). Google's
> [MedGemma page](https://developers.google.com/health-ai-developer-foundations/medgemma) describes its intended use and
> limitations; the original model is [google/medgemma-2-26B-A4B-it](https://huggingface.co/google/medgemma-2-26B-A4B-it).

- **nemotron-h:** every MoE layer follows a Mamba or attention layer without experts. That layer is now a prefetch stop: it
  predicts the experts of the next MoE layer (90.5 % of the top 6, against 77.4 % for that layer's router) and of the one after
  it, 3 to 5 layers ahead (83.5 %), and reads them while the GPU runs. On the iPhone, 37.4 tok/s with both predictions and
  34.5 with the next-layer one alone, same text; on the Mac, 17 → 25 tok/s with the predictor.
- **Smaller compute buffer with a pruned output head:** a batch reserves at most 32 outputs by default instead of one per
  token. MedGemma with batches of 4,096 needed 9.5 GB of compute buffer and now 1.3 GB, with the same text. A batch that asks
  for more outputs fails with a message that gives the fix (`LLAMA_N_OUTPUTS_MAX=0`) instead of aborting.
- **Prebuilt binaries** in the release: `llama.xcframework` (iOS, simulator and macOS; the same build measured on the iPhone)
  and `llama-server`, `llama-cli` and `llama-bench` for macOS arm64.

## What was new in v0.2

**Whole-layer prefill for every streamed model.** In v0.1 only Qwen4 had it. With batches of 1,024 tokens or more, each layer
reads all of its experts once per batch with large sequential reads, instead of the experts each group of 512 tokens asks
for; the staging memory is borrowed from the decode cache of the last layers, so it costs no extra memory. The prefill is
2-3 times faster on the iPhone and the generation does not change. The output is the same as the usual prefill with the same
batch size (a larger batch rounds some sums differently, as in llama.cpp).

- Inkling 2 Mini: fixed garbled output with whole-layer prefill (its NVFP4 expert scales were missing), the relative position
  bias is no longer computed twice (2.3 GB less compute memory), and the attention runs in blocks of queries
  (`VX_REL_BLOCK`, 512 by default).
- Looped models (Inkling applies 12 of its layers three times): the prefill follows the execution order, and `VX_PF_KEEP=n`
  keeps up to `n` repeated layers in memory for the whole batch, so they are read once instead of three times
  (8-9 of 12 fit on the iPhone: +10 % prefill, same text).
- A layer that holds all its experts is never lent as staging memory.

**Known issue.** On the iPhone, Kolibri 1.1 gives a different greedy text than the one recorded in early December. The cause is
not known yet; it gives the same text from run to run.

## Models

Prepared GGUF files (reordered, with the predictors inside as `vx.pred.*` tensors) are on Hugging Face:
[huggingface.co/FJ-Martinez](https://huggingface.co/FJ-Martinez). Each model card gives its sizes, quality (KLD against the
reference), speeds and license. The weights belong to their authors and keep their licenses.

A GGUF that is not reordered still loads, but `--moe-stream` needs the reordered layout.

MedGemma 2 is distributed under Google's Health AI Developer Foundations terms and is not for diagnosis or treatment (see
[What was new in v0.3](#what-was-new-in-v03)); Nemotron 3.5 Lightning under the OpenMDW License 1.1; NemoChonk Nano under
the Mistral 5 Ecosystem Open-Weight License, which needs a commercial license from Mistral AI to offer the model as a
service or above USD 1B of yearly revenue. Their cards carry the full
terms and notices.

## Use on the Mac

Build as llama.cpp (see [docs/build.md](docs/build.md)). `llama-server` downloads its web UI by version number; use the
closest llama.cpp version to the one this fork is based on:

```bash
HF_UI_VERSION=b13368 cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_USE_PREBUILT_UI=ON -DLLAMA_BUILD_UI=OFF
cmake --build build -j --target llama-cli llama-server llama-bench
```

Then add `--moe-stream` (or `--moe-stream-cache`) to any llama.cpp tool:

```bash
build/bin/llama-server -m Qwen4-35B-A3B-UD-IQ2_XXS-VortiaxFlow-00001-of-00002.gguf -c 8192 --moe-stream-cache 4
```

Set the context size with `-c`: by default llama.cpp takes the model's full context (262,144 tokens for Qwen4), and its KV
cache leaves no memory for the expert cache on a 16 GB Mac.

| Option | |
|---|---|
| `--moe-stream` | read the routed experts from disk on demand (reordered GGUF) |
| `--moe-stream-cache <NG\|Ns>` | expert cache: GiB (`4`) or slots per layer (`64s`); implies `--moe-stream` |
| `--moe-stream-io-threads <n>` | read threads |
| `--moe-stream-direct` | `O_DIRECT` reads (bypass the page cache) |

Qwen4 35B-A3B on a MacBook Pro M1 Pro (16 GB), 2,048-token prompt, without MTP:

| `--moe-stream-cache` | Prefill | Generation |
|---|---|---|
| 6 | 320 tok/s | 27 tok/s |
| 8 | 354 tok/s | 29 tok/s |
| 10 | 340 tok/s | 33 tok/s |

Measured with `-b 512 -ub 512`. A large cache together with a large batch can exceed the GPU memory limit (12.7 GB on this Mac)
and fail: lower one of the two.

Whole-layer prefill is enabled with `VX_PF_FULL=1` and a batch of 2,048 or 4,096 tokens (`-b 4096 -ub 4096`). Same Mac,
`--moe-stream-cache 4`, a prompt of 3,500-4,100 tokens:

| Model | `-ub 512` | Whole-layer prefill |
|---|---|---|
| LFM2.5 24B-A2B | 355 tok/s | 627 tok/s |
| Flint 40B-A2.5B | 173 tok/s | ~500 tok/s |
| Qwen3.6 35B-A3B | 221 tok/s | 398 tok/s |
| Gemma 4 26B-A4B | 190 tok/s | 351 tok/s |
| Kolibri 1.1 | 132 tok/s | 350 tok/s |
| Qwen3.8 Flash Next | 57 tok/s | 159 tok/s (`-ub 2048`) |
| Inkling 2 Mini | 79 tok/s | 154 tok/s (`-ub 2048`) |

With `--moe-stream` the tools apply the recommended settings that keep the output exact (polling for the stops, the n-1
predictor and the reuse predictor from the GGUF or from files next to it, the standard per-layer cache split, and a prefetch
threshold that follows the disk). `LLAMA_MOE_STREAM_DEFAULTS=0` turns them off. More in
[docs/vortiax-flow.md](docs/vortiax-flow.md).

`llama-bench` with random tokens (`tg128`) understates streaming, because random tokens do not reuse experts; use
`--real <file>` to take the prompt and the generation from a real text.

## Use on iOS

Each release has a prebuilt `llama.xcframework`; `build-xcframework.sh` builds it as in llama.cpp. On iOS the app sets the streaming options before loading the
model (the same `LLAMA_MOE_*` variables) and needs the `com.apple.developer.kernel.increased-memory-limit` entitlement. The
engine was developed and measured on the iPhone 18 Pro Max (12 GB); models above ~10 GB need a 12 GB iPhone.

## Status

Research code. Tested on the iPhone 18 Pro Max (A20 Pro) and on a MacBook Pro M1 Pro. The MoE streaming is Metal-only.
Architectures with expert streaming: qwen35moe (Qwen3.6, Qwen3.8), qwen4exp, gemma4, lfm2 (MoE), flint, kolibri1, inkling2,
nemotron-h, minicpm5_moe and nemochonk. Other MoE architectures load as in llama.cpp, without streaming.

## Credits and license

Vortiax Flow is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) by Georgi Gerganov and the ggml authors, and keeps
its MIT license ([LICENSE](LICENSE)). The original README is in [docs/README-llama.cpp.md](docs/README-llama.cpp.md).
The expert streaming started from the work of Junchao Lyu in
[llama.cpp PR #25294](https://github.com/ggml-org/llama.cpp/pull/25294). Kolibri 1.1 support is by Steffen Hirschmann (Aleph Alpha).
NemoChonk support comes from Xuan-Son Nguyen's [llama.cpp PR #35028](https://github.com/ggml-org/llama.cpp/pull/35028).
Vortiax Flow changes: FJ Martínez ([@vortiax](https://x.com/vortiax)).
