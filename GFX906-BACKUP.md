# PrismML llama.cpp snapshot — gfx906/HIP local patches (backup)

Backup of the PrismML llama.cpp fork as deployed on 192.168.20.10
(Radeon VII / Vega 20, gfx906) on 2026-12-10/11, including all local patches
that are **not** in the upstream repository.

- Base: `PrismML-Eng/llama.cpp` commit `03ec600` (Merge PR #459)
- This snapshot = upstream tree at that commit + the local patches below,
  committed as a single snapshot commit (upstream history is not included;
  see upstream repo for full history).
- Hardware, benchmarks, and operational findings: [`BENCHMARKS.md`](BENCHMARKS.md)
- Production systemd unit: [`deploy/prism-llama.service`](deploy/prism-llama.service)
- Reviewable diff vs upstream: [`patches/all-local-patches.patch`](patches/all-local-patches.patch)

## Local patches vs upstream `03ec600`

| File | Change |
|---|---|
| `ggml/src/ggml-hip/CMakeLists.txt` | Relax HIP version gate 6.1 → 5.5 (host has ROCm 5.7 Debian packages) |
| `ggml/src/ggml-cuda/allreduce.cu`, `ggml-cuda.cu` | Add flags argument to 7 `cudaStreamWaitEvent` call sites (HIP 5.7 signature) |
| `ggml/src/ggml-cuda/solve_tri.cu` | Cast for hipBLAS 5.5 `StrsmBatched` const signature (HIP only) |
| `ggml/src/ggml-cuda/mmq-config-vega.cuh` (new) | gfx906 MMQ tile config cherry-picked from milpster/gfx906-llama-cpp, plus PTQ1_0 cases |
| `ggml/src/ggml-cuda/mmq.cuh`, `ggml/CMakeLists.txt` | `GGML_CUDA_VEGA_TUNE_MMQ` option + dispatch to the Vega config for `__gfx906__` |
| `ggml/src/ggml-cuda/vecdotq.cuh` | New `vec_dot_ptq1_0_q8_1_multi_hip`: multi-column PTQ1 dot sharing packed-weight unpack across columns (amdgcn_perm + sdot4) |
| `ggml/src/ggml-cuda/mmvq.cu` | Hook the multi-column kernel into the generic MMVQ loop (HIP, PTQ1_0, ncols>1); GCN launch geometry for PTQ1_0: ncols==1 → 4 warps with warp-per-row execution (rows == nwarps), ncols 2–4 → 1 warp |

Applying the patches to a pristine `03ec600` checkout:
`git apply patches/all-local-patches.patch`
(The individual generator scripts used during development are kept in
`patches/scripts/` for reference; the exported diff above is authoritative.)

## Production configuration (summary)

HIP single-instance service on port 8001, ctx 262144, MTP on with
`--spec-draft-n-ubatch 8` (required: draft-context ubatch > 8 faults on HIP —
see BENCHMARKS.md), KV q4_0 + self-calibrated `--kv-mean-center` bias,
mmproj Q8_0 on CPU. Full unit in `deploy/`.

Persistent driver hardening on the host (`/etc/modprobe.d/amdgpu-headless.conf`):
`amdgpu dc=0`, `amdgpu ras_enable=0` (display core and RAS off; XNACK off and
locked with `HSA_XNACK=0` in the service).

## License

Upstream llama.cpp/PrismML code remains under its original license
(see `LICENSE` in this tree). Local patches and benchmark data in this
repository are provided as-is for backup/reproducibility.
