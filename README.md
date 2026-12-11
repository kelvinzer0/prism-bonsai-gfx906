# PrismML Ternary-Bonsai-2.5-27B on Radeon VII (gfx906) — HIP Benchmarks & Notes

Private backup of a tuned PrismML llama.cpp (commit `03ec600`) running
`Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-MTP` on a **Radeon VII (Vega20, gfx906)**
under ROCm/HIP, plus local gfx906 patches and deployment units.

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
| ub1024 (10% step) | 186.02 | — | prefill scales with ubatch |
| **ub2048 (production)** | **203.29** | — | +9.3% prefill vs ub1024 |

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
