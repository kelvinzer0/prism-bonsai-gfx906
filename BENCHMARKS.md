# Benchmark — Radeon VII (gfx906) + PrismML Ternary-Bonsai-2.5-27B

Measured 2026-12-10/11 on host `192.168.20.10` (Debian 13). All numbers below are
from this session's runs; raw `llama-bench` outputs are in `benchmarks/raw/`.

## Hardware / software

| Component | Value |
|---|---|
| GPU | AMD Radeon VII — Vega 20, gfx906, 16 GiB HBM2 (60 CU exposed) |
| CPU | Intel Core i3-4160 (2C/4T, Haswell, AVX2) |
| RAM | 15 GiB |
| OS / kernel | Debian 13 (trixie), kernel 6.12 |
| ROCm | 5.7.31921-0 (Debian packages; hipcc = clang 17) |
| Vulkan | Mesa RADV 25.0.7 (device: `AMD Radeon VII (RADV VEGA20)`) |
| Model | Ternary-Bonsai-2.5-27B **Uncensored** PTQ1_0-MTP (5.9 GiB GGUF), Qwen3.8-27B hybrid arch, 16 attention layers of 64 |
| Vision projector | `Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf` (sha256 `6807ede61d570bb86ba34b756a0fa109edc33668604de867c6ea6d8f1d631903`), CPU-offloaded |
| KV bias | Self-calibrated `--kv-mean-center` file for the Uncensored GGUF, calibrated with `LLAMA_ATTN_ROT_DISABLE=1 -ctk q4_0` (16 layers, 65 KiB) |
| Code base | PrismML-Eng/llama.cpp commit `03ec600` (this snapshot) + local patches in `patches/` |

## llama-bench results (pp2048 / tg256, -b 1024 -ub 256, q4_0 KV, FA on, -t 4)

| Build | pp2048 t/s | tg256 t/s | Notes |
|---|---:|---:|---|
| Vulkan (`/opt/prism-vk`, prebuilt) | 80.90 ± 0.14 | 29.46 ± 0.11 | int-dot MMVQ shader |
| HIP baseline (our build, ROCm 5.7) | 135.17 ± 0.17 | 20.51 ± 0.01 | DP4a/sdot4 path |
| HIP + Vega MMQ tile config (milpster cherry-pick) | 135.25 ± 0.23 | 20.39 ± 0.01 | neutral for PTQ1_0 |
| HIP + Vulkan warptile experiment (GCN 128x128) | 80.30 ± 0.06 | 29.42 ± 0.12 | Vulkan build, neutral, reverted |
| HIP mmvq iter1: GCN 4 warps / 2 rows | not measured | 14.59 ± 0.00 | **regression**, rejected |
| HIP mmvq iter2: GCN 1 warp / 1 row | 135.18 ± 0.25 | 25.71 ± 0.00 | +26% decode vs baseline |
| **HIP mmvq iter3: warp-per-row 4 warps (deployed)** | **135.52 ± 0.19** | **26.34 ± 0.02** | +29% decode vs baseline |
| HIP mmvq iter4: warp-per-row 8 warps | 135.14 ± 0.21 | 26.19 ± 0.01 | rejected (below iter3) |

## Server-level results (llama-server, ctx 262144, MTP draft on)

| Metric | Vulkan service | HIP service (final) |
|---|---:|---:|
| Prefill (2.8K tok prompt) | 88.1 t/s | 122.7–127.3 t/s |
| Chat decode (256 tok, temp 0) | 30.3 t/s | 26.9–29.2 t/s |
| Completion decode (short) | 33.5 t/s | 34.2 t/s |
| Vision (256px image, mmproj Q8_0 CPU) | 6.6 s, correct | 6.4–7.7 s, correct |
| VRAM at ctx 262144 | 11.3 GiB | 13.7 GiB |

## Runtime env experiments (llama-bench, Vulkan binary)

| Variant | pp2048 | tg256 | Verdict |
|---|---:|---:|---|
| Baseline | 80.90 | 29.46 | reference (stock env) |
| `GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1` (SDMA) | 80.61 | 29.32 | neutral |
| `GGML_VK_ALLOW_GRAPHICS_QUEUE=1` | 78.89 | 28.54 | worse |
| `RADV_PERFTEST=aco` | 80.09 | 29.33 | neutral |

## Context / memory findings

- Model trained context: **262144 tokens** (`n_ctx_train`). Production uses `-c 262144`.
- VRAM at ctx 262144: Vulkan 11.3 GiB, HIP 13.7 GiB (of 15.98 GiB usable).
- Disaggregated prototype (HIP prefill-only instance → slot save/restore → Vulkan decode
  instance, co-resident): works end-to-end (prefill 122.7 t/s, slot save/restore of
  522 MB in ~0.25 s each, Vulkan decode 37.9 t/s on repetitive text) but co-residency
  only fits at ctx 65536 (15.0 GiB total), so it was not deployed.

## MTP on HIP: crash root cause and fix

- Symptom: GPU page fault on first chat/long-prompt request with `--spec-type draft-mtp`
  on HIP; without MTP the same server is stable. Short completions (~6 tokens) survive.
- Isolated by matrix testing: not `--fit`, not HIP graphs (env-off still crashed),
  not KV bias, not mmproj, not draft KV type, not `n-max`, not ctx size.
- **Root cause:** executing the draft (MTP) context with ubatch > 8 rows faults
  (prompt catch-up in `flush_deferred()` decodes all prompt rows through the draft
  context). `--spec-draft-n-ubatch 16` crashes, `8` is stable.
- **Fix (deployed):** `--spec-draft-n-ubatch 8` in the service definition.
- `LLAMA_MTP_CHAIN=1` chained drafts also crash on HIP (with `p_min=0`); keep chain off,
  `p_min 0.1` as in the target card.

## Display / RAS / XNACK hardening (persistent)

`/etc/modprobe.d/amdgpu-headless.conf`:

```
options amdgpu dc=0
options amdgpu ras_enable=0
```

Verified live after module reload: `dc=0`, `ras_enable=0`, Radeon display connectors
absent from `/sys/class/drm/`, no RAS init / EEPROM error in kernel log (previously:
`RAS INFO: ras initialized…` + `Failed to initialize ras recovery! (-5)`),
HSA agent reports `gfx906:sramecc-:xnack-`. Kernel log shows `MEM ECC is not presented`
and `SRAM ECC is not presented` on this consumer card (no ECC path exists to fall back to).
Service also sets `HSA_XNACK=0`.

## Build commands used

HIP-only production build (in `build-hip/`, Make):

```bash
AMDGPU_TARGETS=gfx906 GPU_TARGETS=gfx906 cmake -B build-hip \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/clang-17 \
  -DCMAKE_CXX_COMPILER=/usr/bin/hipcc \
  -DCMAKE_PREFIX_PATH=/usr/lib/x86_64-linux-gnu \
  -DGGML_HIP=ON -DGGML_VULKAN=OFF -DGGML_HIP_MMQ_MFMA=OFF \
  -DGGML_CUDA_FORCE_MMQ=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON
cmake --build build-hip -j4 --target llama-server llama-bench
```

Hybrid HIP+Vulkan build (in `build-hybrid/`, Ninja, used for A/B experiments):
same flags plus `-G Ninja -DGGML_VULKAN=ON`.

Local source patches vs upstream `03ec600` are in `patches/all-local-patches.patch`
(ROCm 5.7 compatibility, Vega MMQ config, PTQ1 multi-column HIP kernel, GCN MMVQ
launch geometry) and were applied by the scripts in `patches/scripts/`.

| HIP + DPP warp reductions (GGC DPP exchange instead of ds_bpermute/LDS) | 134.99 ± 0.20 | 26.90 ± 0.01 | test-backend-ops 275/275; deployed to /opt/prism-hip |
| HIP + PTQ1 AOS_ISUM exact activation sum (drop sumu dp4a recompute in vec_dot) | 135.11 ± 0.15 | 28.43 ± 0.01 | test-backend-ops MUL_MAT ptq1_0 255/255; mirror test exact; deployed |

Notes (2026-12-12): q4_0/q4_1 MUL_MAT ERR=inf failures and a mul_mat_q
"no device code for arch 1300" abort in full test-backend-ops runs are
pre-existing on this build (reproduced with the pre-isum production lib);
PTQ1_0 paths are unaffected.

| HIP ub1024 @100W cap | 149.30 ± 0.21 | 24.83 ± 0.02 | pp was 186.02 @150W cap |
| HIP ub2048 (production) @100W cap | 159.58 ± 0.08 | 24.71 ± 0.04 | pp was 203.29 @150W cap; `-b 2048 -ub 2048` |
| Live server @150W cap | 175.7 prefill (3.5k tok warm) | 22.9–23.7 decode | chat API, draft+LoRA active |
| Live server @100W cap | 139.7 prefill (5.1k tok) | 19.9 decode | persistent cap now 100W; GPU 44–46 °C under load |

Notes (2026-12-12): aggressive static undervolt (1801MHz@1050mV) showed ~0 measured
gain and a slash-degeneration symptom in a later tool-call session; reverted to stock
voltages (729/818/1130 mV) and moved undervolt into ggml-cuda init behind
GGML_CUDA_UNDERVOLT (default off, readback-logged). Owner keeps the 100W cap:
agentic workloads remain comfortable at ~20 t/s decode.
