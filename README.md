# PrismML Ternary-Bonsai-2.5-27B on Radeon VII (gfx906) — HIP Benchmarks & Notes

Private backup of a tuned PrismML llama.cpp (commit `03ec600`) running
`Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-MTP` on a **Radeon VII (Vega20, gfx906)**
under ROCm/HIP, plus local gfx906 patches and deployment units.

![Benchmarks](assets/benchmarks.svg)

> **Owner note:** "menurut saya ini model yang tepat dan stabil, saya
> membuktikan bisa menggunakan manfaat dari perangkat usang"
>
> Translation: in my view this is the right and stable model for this host,
> and proof that obsolete hardware can still be put to good use. The Radeon
> VII is a 2019 Vega20 card with no matrix cores and an old ROCm stack, yet
> with the right ternary model (PTQ1_0, fits comfortably in 16 GB) and tuned
> gfx906 kernels it runs daily agentic work stably within a 100W cap. Model
> fit matters more than chasing newer hardware.

## Hardware / software

| Component | Value |
|---|---|
| GPU | AMD Radeon VII — Vega20, gfx906, 16 GiB HBM2 (60 CU exposed) |
| CPU / RAM | Intel i3-4160 (2C/4T) / 15 GiB |
| OS | Debian 13, kernel 6.12 |
| ROCm | 5.7 (hipcc = clang 17) |
| Model | Ternary-Bonsai-2.5-27B Uncensored PTQ1_0-MTP (5.9 GiB GGUF) |
| Production backend | HIP single instance, port 8001, ctx 65536, `-b 2048 -ub 2048` |

## Benchmark results

`llama-bench -p 2048 -n 256`, q4_0 KV, flash-attn on, `-t 4`:

| Build | pp2048 t/s | tg256 t/s | Notes |
|---|---:|---:|---|
| Vulkan fallback | 80.90 | 29.46 | prebuilt `/opt/prism-vk` |
| HIP baseline | 135.17 | 20.51 | DP4a/sdot4 path |
| + mmvq GCN geometry (iter2/iter3) | 135.2 | 26.34 | warp-per-row decode |
| + DPP warp reductions | 134.99 | 26.90 | DPP instead of `ds_bpermute` LDS roundtrips |
| + PTQ1 AOS_ISUM exact-sum | 135.11 (ub256) | 28.43 | drops `sumu` dp4a recomputation |
| ub1024 | 149.30 | 24.83 | @100W cap (was 186.02 pp @150W) |
| **ub2048 (production)** | **159.58** | **24.71** | @100W cap; +6.9% prefill vs ub1024 (was 203.29 pp @150W) |

Note: ub1024/ub2048 rows re-measured @100W cap on 2026-12-12; earlier rows were measured @150W cap.

Live server measurements (chat API, draft MTP + LoRA active):

| Config | Decode | Prefill (long prompt) |
|---|---:|---:|
| Power cap 150W | 22.9–23.7 t/s | 175.7 t/s (3.5k tok, warm) |
| **Power cap 100W** | **19.9 t/s** | **139.7 t/s** (5.1k tok) |

Full history and raw outputs: see `BENCHMARKS.md` and `benchmarks/raw/`.

## Power management (100W cap)

Electricity cost is the binding constraint on this host, so board power is capped
persistently at **100W** (`deploy/gpu-powercap.sh` + `gpu-powercap.service`, applied
at boot, verified `power1_cap=100000000`).

Measured trade-off vs the previous 150W cap: decode −13%, prefill −19% (live numbers
above), maximum GPU draw −33%. GPU temperature under load ≈ 44–46 °C. The owner
keeps 100W: agentic tool-call workloads remain comfortable at ~20 t/s decode — the
agent bottleneck is tool round-trips and prefill of cached context, not raw decode.

## Undervolt notes (in-code, env-gated, default OFF)

A `GGML_CUDA_UNDERVOLT` hook in `ggml_cuda_init()` (`ggml/src/ggml-cuda/ggml-cuda.cu`)
can apply a VDDC curve at backend init, e.g.:

```bash
GGML_CUDA_UNDERVOLT="1801:1080,1304:795" llama-server ...
```

It reads the applied curve back from `pp_od_clk_voltage` and logs before/after mV per
point (measured, not assumed), and does nothing when the variable is unset.

**Warning:** an aggressive static undervolt (1801 MHz @ 1050 mV, i.e. −80 mV) was
tested on this card. Measured gain was ≈0 within noise, and a degeneration symptom
(repeated `/` tokens after tool results) was observed in a session run hours later —
consistent with silent compute errors from a marginal voltage. That curve was fully
reverted to stock (729/818/1130 mV) and the boot-time undervolt unit disabled. If you
experiment, stay conservative (≤ −50 mV) and treat any output garbage as a voltage
problem first, not a model problem.

## Local patches (on top of PrismML 03ec600)

- mmvq GCN geometry tuning (warp-per-row decode)
- PTQ1_0 multi-column HIP kernel (shared trit unpack across columns)
- Vega MMQ tile configuration cherry-picked from a community gfx906 fork
- GCN DPP warp reductions for int/float/float2/max
- `GGML_CUDA_Q8_1_AOS_ISUM` activation layout for HIP PTQ1_0 (exact integer sums in
  `ds.y`, eliminates the `sumu` dp4a recomputation; bit-exact)
- Env-gated in-code undervolt hook (above, default off)

See `patches/` for cumulative patch files.

## Production launch args (spilled in full)

Verbatim from `deploy/prism-llama.service` (`WorkingDirectory=/opt/prism-hip`, runs as root):

```ini
Environment="LD_LIBRARY_PATH=/opt/prism-hip"
Environment="LLAMA_ATTN_ROT_DISABLE=1"
Environment="HSA_XNACK=0"
```

```bash
/opt/prism-hip/llama-server \
  -m /mnt/models/colibri-models/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-MTP.gguf \
  --alias bonsai,bonsai-2.5-27b,Ternary-Bonsai-2.5-27B-MTP \
  --host 0.0.0.0 --port 8001 --jinja \
  --no-reasoning-preserve --reasoning off \
  -np 1 --flash-attn on -ngl 99 \
  --threads -1 --threads-batch -1 \
  -c 65536 -b 2048 -ub 2048 \
  -ctk q4_0 -ctv q4_0 \
  --kv-mean-center /mnt/models/colibri-models/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-MTP-kv-bias.gguf \
  --mmproj /mnt/models/colibri-models/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf \
  --no-mmproj-offload \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.1 \
  --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 --spec-draft-n-ubatch 8 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --load-mode none --keep 8192 \
  --lora-scaled /mnt/models/colibri-models/bonsai-2.5-27b/bonsai25-opencode-v4b7-sft-ep1-r8-f16.gguf:0.5 \
  --presence-penalty 1.5 \
  --reasoning-budget 1024 \
  --reasoning-budget-message "Thinking budget exhausted: stop reasoning now and emit the tool call or final answer." \
  --image-max-tokens 1024
```

Key points: ctx 65536 with `-b/-ub 2048`, q4_0 KV cache plus a self-calibrated
`--kv-mean-center` bias file, Q8_0 mmproj kept on CPU (`--no-mmproj-offload`),
MTP draft capped at ubatch 8 (larger draft ubatches fault on gfx906), LoRA v4b7
at scale 0.5, reasoning off with presence-penalty 1.5 to match the adapter regime.

## Deploy

```bash
cp deploy/prism-llama.service /etc/systemd/system/
cp deploy/gpu-powercap.sh /usr/local/bin/ && chmod +x /usr/local/bin/gpu-powercap.sh
cp deploy/gpu-powercap.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now gpu-powercap.service prism-llama.service
```

Production details (LoRA adapter, KV bias file, MTP draft settings, ctx 65536,
`--spec-draft-n-ubatch 8`, reasoning off, presence-penalty 1.5) are in
`deploy/prism-llama.service` and `GFX906-BACKUP.md`.
