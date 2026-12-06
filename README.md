# Qwen4-35B-A3B on a single RX 7900 XT (gfx1100) — fork notes

This branch (`gfx1100-qwen4`) is mainline llama.cpp (`c59af87cb`, with Qwen4 support from #33626) plus a set of
RDNA3/HIP changes for running **Qwen4-35B-A3B** with **262k context** on a 20 GB card in a 32 GB RAM desktop.
Everything here was measured on one machine only; the opt-in switches default to off and to mainline behaviour.

> The analysis, kernel work, measurements and this write-up were done by **Claude Opus 5.5 (xhigh effort)** in Claude Code,
> directed and reviewed by the repo owner.

## Machine

| | |
|---|---|
| GPU | Radeon RX 7900 XT, 20 GB, gfx1100, ROCm 7.2.4, **PCIe 3.0 x16** (B450 board) |
| CPU / RAM | Ryzen 5 3600 (6 cores), 32 GB DDR4-3200 |
| Model | `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ4_XS (20.5 GB) + engram table Q5_1 (15.4 GB, `--ple`), mmproj on the CPU |
| Workload | coding agents (Pi via Paseo), one slot, contexts mostly 100k–200k |

The model does not fit: ~6 GB of weights stay on the GPU, the routed experts of 32 of 40 layers live in host RAM, and
the mainline MoE cache keeps the hot experts of those layers in a 7.35 GB VRAM cache (91 % hit rate in decode).

## Changes on this branch

Kernels (always on):
- `baa236f96`, `aa4b9ec2b`: sparse tile flash attention for top-k masks on RDNA (mainline only enabled it for GCN);
  the WMMA kernel otherwise attends over the whole context.
- `b85fff8c7`: sparse FA converts only the selected K/V rows to f16 instead of the whole quantized cache per call
  (new `dequantize_rows_f16`). This was the biggest single decode win at depth.
- `0546b56c6`, `9ec786bb9`: fusions for the qwen4exp graph — hyper-connection scale/sigmoid chains,
  SCALE→SILU, SIGMOID→MUL→ADD (shared expert gate), ADD→SOFTPLUS→MUL (Gated DeltaNet gate).
- `cacd6171d`, `991145468`: top-k for few rows in one launch (radix passes, warp-scan bin pick, private histograms);
  the indexer top-k (k=512 of n_kv/4 pools) went from 55–77 µs to 12–51 µs.
- `41f4406ac`, `f017d5d1e`: mmvq tuning for RDNA3 (four rows per block at ncols > 1, small-K path at one column).
- `9f874bebf`: the server prompt cache keeps the entry the next request will load when it saves a slot.
- Picked from later mainline: #33702 (MTP eh_proj as one matmul) and #33778 (MTP hidden norm over the full
  hc*n_embd width); here +1 point draft acceptance and ~+2 % decode.

Opt-in switches (environment):
| Variable | Effect | Result here |
|---|---|---|
| `GGML_CUDA_SPARSE_COMPACT=multi` | multi-block mask→index compaction for sparse FA | neutral, on |
| `GGML_HIP_SCHEDULE=spin\|yield\|blocking` | host wait mode for stream/event sync | neutral, `spin` on |
| `LLAMA_MOE_CACHE_PINNED=1` | MoE cache slot maps and id readback in pinned memory | neutral, on |
| `LLAMA_MOE_CACHE_DEFER=1` | queue the split after a MoE cache lookup behind a host flag (`hipStreamWaitValue32`) and plan it after it is queued | ≤ 1–2 %, off |
| `LLAMA_MOE_CACHE_PROF=N` | host time per MoE cache lookup (wait / plan / upload), needs `-lv 4` | diagnostics |
| `GGML_CUDA_OP_PROF=N`, `GGML_SCHED_PROF=N` | per-op kernel time and per-split host time (`-lv 4`, graphs off for the op profile) | diagnostics |

## Build

Tested with ROCm 7.2.4 (AMD clang 22), CMake 3.31, Debian 13, gfx1100. The FA quant list must contain `q8_0-q4_0`
for `-ctk q8_0 -ctv q4_0`; without it that K/V pair has no GPU flash-attention kernel.

```bash
git clone -b gfx1100-qwen4 https://github.com/stbraune/llama.cpp-qwen4-gfx1100.git
cd llama.cpp-qwen4-gfx1100
cmake -S . -B build-rocm \
  -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DGPU_TARGETS=gfx1100 \
  -DCMAKE_BUILD_TYPE=Release -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON -DLLAMA_CURL=OFF \
  "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;q8_0-q4_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3"
cmake --build build-rocm --target llama-server -j "$(nproc)"
```

Model files (only the first file of the quant is needed, the engram table comes separately):

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*00001-of-00002.gguf" \
  "engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file" "mmproj-BF16.gguf" --local-dir Qwen4-35B-A3B-GGUF
```

The server runs with these HIP settings in the environment (the same as for the measurements):
`ROCR_VISIBLE_DEVICES=0 GPU_MAX_HW_QUEUES=2 DEBUG_HIP_FORCE_ASYNC_QUEUE=1 DEBUG_HIP_FORCE_GRAPH_QUEUES=1`.

## Command line (production)

```bash
GGML_CUDA_SPARSE_COMPACT=multi GGML_HIP_SCHEDULE=spin LLAMA_MOE_CACHE_PINNED=1 \
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple Qwen4-35B-A3B-engram-Q5_1.gguf_file \
  -c 262144 -np 1 -fa on -fit off -ngl 99 -ctk q8_0 -ctv q4_0 -ctkd q8_0 -ctvd q8_0 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --n-cpu-moe 32 --moe-cache-mib 7350 --moe-cache-cpu-share 0.98 -b 2048 -ub 1024 \
  --mmproj mmproj-BF16.gguf --no-mmproj-offload \
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-n-ubatch 64 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --jinja
```

`--moe-cache-cpu-share 0.98` uploads 2 % of the misses into the cache. With `1` the cache content freezes once it
is full (all later misses go to the CPU), so it keeps the experts of the first minutes after a restart. The benchmarks
below used `1`; in a single growing conversation `0.95` measured the same. The server logs the hit rate of every task
(`moe cache hit rate = ...`) at the default log level.

Leave ~1 GB of VRAM free if the card also drives the desktop: with the VRAM full, unlocking the session made amdgpu
evict buffers ("Not enough memory for command submission") and prefill fell to ~110 t/s until a restart.

## Results

### Same command line, mainline vs this fork

Both built with the flags above, same command line, environment and 7.35 GB expert cache (same VRAM use), runs
interleaved mainline / fork / mainline. Mainline is `ggml-org/master` `7258196bf` (2026-12-06), the fork is `e125d2b09`.

| | Decode 100k / 150k / 200k | Prefill 100k cold / +50k / +55k | Follow-up turn (median TTFT) |
|---|---|---|---|
| mainline (2 runs) | 48.6–49.3 / 42.1–43.9 / 35.7–38.5 tok/s | 643 / 555 / 456 tok/s | 1.36–1.45 s |
| **this fork** | **67.8 / 64.3 / 62.8 tok/s** | **807 / 978 / 926 tok/s** | **1.00 s** |
| fork vs mainline | +38 % / +49 % / +70 % | +25 % / +76 % / +103 % | −30 % |

Draft acceptance is the same (~60–63 %); the difference comes from the kernels (sparse FA on RDNA, row-wise K/V
conversion, fusions, top-k).

### History

Agent-style benchmark: one conversation grows 100k → 150k → 200k tokens of code; at each depth a code-generation,
an edit, a tool-call and an English turn (400 tokens each). Decode is the mean of those turns (MTP + n-gram drafts,
temperature 1.0), prefill is the cold 100k prompt and the +50k steps. Run-to-run spread is about ±5 %.

| | Decode 100k / 150k / 200k | Decode ~260k | Prefill 100k cold / +50k step | Follow-up turn |
|---|---|---|---|---|
| Qwen3.8-27B dense (previous setup, KV streaming fork) | 63–70 at 152k | 11.5–12.4 t/s | ~510–890 t/s | 2.3–4.5 s |
| Qwen4, mainline as is (13 MoE layers on the CPU) | 31–33 at 152k | 23–25 | ~450–800 | — |
| Qwen4, this branch, first day (sparse FA on RDNA, MoE cache) | 44–50 at 152k | 35–39 | ~470–790 | 0.8–1.1 s |
| **Qwen4, this branch now** | **66–68 / 61–66 / 57–64** | **56–60** | **~810 / ~950–990** | **0.7–1.0 s** |

`-ub 2048` gives ~1,120–1,170 t/s prefill but costs 10–15 % decode (smaller expert cache); for an agent workload with
twice as much decode time as prefill time, `-ub 1024` came out ahead.

A better quant is not worth it on this box: UD-Q4_K_XL (24.7 GB first file, same Q5_1 engram) measured 54–56 tok/s
decode and ~710–780 tok/s prefill in the same benchmark, about 12 % / 11–19 % slower than UD-IQ4_XS, because more expert
bytes cross PCIe 3.0 and fewer experts fit the cache. Unsloth reports 30 % lower KLD for it but no difference in task
benchmarks. UD-Q5_K_XL would push the host experts to ~18 GB, too much for 32 GB RAM next to the rest.

What did not help: a smaller draft vocabulary for the MTP head, a bigger expert cache beyond ~7 GB at the cost of
`-ub`, and hiding the per-layer MoE sync (26 splits per token, ~27 µs host time per lookup) — the hybrid design needs
the router ids on the host for the CPU experts, and the remaining gap is ~1–2 %.

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
