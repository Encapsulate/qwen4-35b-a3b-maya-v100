# Qwen4-35B-A3B on one V100 (Project Maya, qwen4exp variant)

Running Qwen4-35B-A3B (35B total / 3B active, 1M native context, qwen4exp) on a single **Tesla V100-SXM2
32 GB (sm_70)** with Project Maya's `maya` engine, from a **Q8_0 GGUF**, with the routed experts tiered
between VRAM and the CPU lane.

Status: **works for text generation.** MTP drafting works in the CLI path and crashes in the serve path
(see Known issues). Numbers below are measured on the hardware listed, not estimated.

| | |
|---|---|
| Model | `synthetic0x/Qwen4-35B-A3B-Heretic-GGUF`, `Qwen4-35B-A3B-Heretic-Q8_0.gguf` (59.4 GB) |
| Base | Qwen4-35B-A3B — 40 layers, hidden 2048, 256 experts / 8 active, hc 4, PLE head dim 128 |
| Engine | Project Maya, PR [#1539](https://github.com/mw00/project-maya/pull/1539) (`-DMAYA_QWEN_VARIANT_35B=ON`) |
| GPU | 1× V100-SXM2 32 GB, 31.6 GiB resident |
| Host | 2× Xeon E5-2680 v4, 512 GB DDR4 ECC, NVMe |
| Context | 20,480 with MTP drafting, 32,768 without (KV int8) |
| Decode | **47.6 tok/s** with the MTP drafter at 20K, **33–35 tok/s** without |
| Prefill | **15–17 tok/s** on short prompts, cold |
| Load | ~60–90 s (31.9 GiB expert arena at 2.8–4.4 GiB/s) |

## Why a variant build

Maya's `maya` engine is specialised at **compile time** to one qwen4exp geometry (Qwen3.8-Flash-Next:
2560 / 640 / 512 experts / top-10 / PLE 160). Qwen4-35B is 2048 / 512 / 256 / top-8 / PLE 128, so the
canonical binary refuses the pack with:

```
native_experts.txt: layer 0 blob is 3342336 B but its formats make 5222400
```

PR #1539 adds `-DMAYA_QWEN_VARIANT_35B`, which compiles the same sources for the 35B geometry
(`include/maya/core/qwen_variant.hpp`). The canonical build is unchanged.

## Build

```sh
git clone https://github.com/mw00/project-maya.git
cd project-maya
git fetch origin pull/1539/head:qwen4-35b
git checkout qwen4-35b

cmake -S . -B build-qwen4 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_CUDA=ON -DMAYA_ENABLE_HIP=OFF -DMAYA_NATIVE_EXPERTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DMAYA_QWEN_VARIANT_35B=ON
ninja -C build-qwen4 -j 48 maya
```

Notes that cost time to find: CUDA 12.9 refuses GCC 15 (`unsupported GNU version`), so the host compiler
must be pinned to `g++-13`; and `sm_70` triggers a deprecation warning that is harmless.

## Pack

```sh
MODEL=/path/to/Qwen4-35B-A3B-Heretic-Q8_0

# 1. the engine's index of the model (dense floats, tokenizer, expert table)
python tools/iq_pack.py --gguf $MODEL/Qwen4-35B-A3B-Heretic-Q8_0.gguf \
                        --out  $MODEL/pack --compat-bf16

# 2. the native-dense file the prompt path needs (see the patch below)
python tools/qwen4_native_dense.py --pack $MODEL/pack --out $MODEL/native-dense-q8.gguf \
                                   --model-gguf $MODEL/Qwen4-35B-A3B-Heretic-Q8_0.gguf

# 3. mark the served projections as native rows — MUST come after step 2
python tools/qwen4_native_rows.py --pack $MODEL/pack

# 4. an expert profile (the residency table the decode path reads)
python tools/make_profile.py --no-base --n-expert 256 --n-layer 40 --out $MODEL/pack/expert-profile.bin
```

Step 2 needs the patch in [`patches/`](patches) — the stock tool only converts float rows, and a Q8_0
model's rows are already quantized, so nothing gets written and the load stops at
`blk.0.ssm_out.weight: this pack holds the tensor only in its GGUF form`. The patch copies those rows
byte for byte (and slices the fused `attn_qkv_gate` / `ssm_beta_alpha` / `hc_*_down_inject` parents).

Step 3 must not run first: it rewrites those rows to kind 0 and zeroes their `dense.bin` offsets, which
destroys the only copy of the float rows and forces a rebuild.

## Run

```sh
$ENGINE --pack $MODEL/pack \
        --native $MODEL/Qwen4-35B-A3B-Heretic-Q8_0.gguf \
        --native-dense-gguf $MODEL/native-dense-q8.gguf \
        --ple-gguf $MODEL/Qwen4-35B-A3B-Heretic-Q8_0.gguf \
        --expert-profile $MODEL/pack/expert-profile.bin \
        --spec 2 --expert-cache auto --prefill 1024 --kv int8 --max-context 32768 \
        --tokens "760,6511,314,9338,369" --max-new 16
```

`--spec 2` is the minimum the verify window accepts (2..8). Drafting above one token per window is the
PR's documented first-row bug on this variant, so leave it at 2.

Prompt `760 6511 314 9338 369` ("The capital of France is") continues `11751 13 561 6511 …`
(" Paris. The capital of …"), which is the reference prefix quoted in PR #1539.

For the OpenAI-compatible server, run `serve/server.py --engine maya --config <json> --port 8211` from
the PR checkout — the tokenizer there knows the `qwen4` pre-tokenizer, which older trees reject with
`the 'qwen4' pre-tokenizer is not transcribed`.

## Known issues

1. **MTP drafting faults above ~20K cells.** The drafter builds (after the geometry patch in
   `patches/`) and works: **47.6 tok/s** decode through the OpenAI API at 20,480 context versus 33
   without, 97 % expert-cache hit. But it dies with `mtp draft: an illegal memory access was
   encountered` once the session capacity passes ~20,480 cells:

   | `--max-context` | 4096 | 8192 | 16384 | 18432 | 20480 | 24576 | 32768 |
   |---|---|---|---|---|---|---|---|
   | `--mtp` | ok | ok | ok | ok | ok | **fault** | **fault** |

   Ruled out as the cause: VRAM headroom (still faults with 2.3 GiB free, `--vram-reserve-mib 2500`),
   KV format (int8 and fp16), the prefill chunk (256 and 1024), cache lending
   (`--no-prefill-borrow`), and the drafter's own attention window (`--mtp-window 16384`). The fault
   tracks cell capacity alone, so the round graph is addressing a buffer sized for a shorter session.
   Until that is understood the engine refuses the drafter above 20480 cells and says so, rather than
   crashing mid-answer — commit `5e8872f8` on the `qwen4-mtp-tool-geometry` branch.
2. **`reasoning_effort` vocabulary.** `serve/frontend.py` rewrites the canonical level through
   Qwen3.8's words (`high → medium`), and Qwen4's template only knows `low / high / xhigh / off`, so any
   request at `high` returns 400 `Unexpected reasoning effort medium`. Reported upstream as
   [issue #1541](https://github.com/mw00/project-maya/issues/1541). Local workaround: widen the pack's
   `tokenizer/chat_template.jinja` to accept `medium` (wrong layer, but it unblocks the model).
3. **PLE table is read through mmap.** The 20.3 GiB per-layer-embedding table is Q8_0 in this GGUF
   while the engine's streaming reader is written for 90-byte IQ4_NL rows, so it falls back to mmap.
   Correct, not optimal.
4. **No vision yet.** `mmproj-Qwen4-35B-A3B-Heretic-BF16.gguf` downloads fine; the variant has not been
   wired to `maya-vision`.

## Credit

The variant itself is gopinath87607's work in PR #1539. This repository is the field report: what it
takes to actually run it on a V100 from a Q8_0 GGUF, and what still breaks.
