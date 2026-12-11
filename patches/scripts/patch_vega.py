#!/usr/bin/env python3
"""Cherry-pick milpster gfx906 MMQ Vega tile tuning into Prism source (remote paths).
Usage: patch_vega.py apply|revert
Requires mmq-config-vega-prism.cuh already copied next to other mmq-config-*.cuh files.
"""
import sys
mode = sys.argv[1]
mmq = "/mnt/models/prism-src/ggml/src/ggml-cuda/mmq.cuh"
cmake = "/mnt/models/prism-src/ggml/CMakeLists.txt"

MMQ_INC_OLD = '#include "mmq-config-gcn.cuh"\n#include "mmq-config-cdna.cuh"'
MMQ_INC_NEW = ('#include "mmq-config-gcn.cuh"\n'
               '#if GGML_CUDA_VEGA_TUNE_MMQ\n#include "mmq-config-vega.cuh"\n#endif\n'
               '#include "mmq-config-cdna.cuh"')
MMQ_DISP_OLD = """#ifdef GGML_USE_HIP
#ifdef GCN
    return ggml_cuda_mmq_get_config_gcn(type, J, fallback);"""
MMQ_DISP_NEW = """#ifdef GGML_USE_HIP
#if defined(__gfx906__) && GGML_CUDA_VEGA_TUNE_MMQ
    return ggml_cuda_mmq_get_config_vega(type, J, fallback);
#elif defined(GCN)
    return ggml_cuda_mmq_get_config_gcn(type, J, fallback);"""
CMAKE_OLD = 'option(GGML_HIP_MMQ_MFMA                    "ggml: enable MFMA MMA for CDNA in MMQ"           ON)'
CMAKE_NEW = CMAKE_OLD + """
option(GGML_CUDA_VEGA_TUNE_MMQ             "ggml: Vega 20 (gfx906) MMQ tile tuning"            ON)
if (GGML_CUDA_VEGA_TUNE_MMQ)
    add_compile_definitions(GGML_CUDA_VEGA_TUNE_MMQ=1)
else()
    add_compile_definitions(GGML_CUDA_VEGA_TUNE_MMQ=0)
endif()"""

def sub(path, old, new, tag):
    s = open(path).read()
    n = s.count(old)
    assert n == 1, f"{tag}: count={n} in {path}"
    open(path, "w").write(s.replace(old, new))
    print(f"{tag}: patched")

if mode == "apply":
    sub(mmq, MMQ_INC_OLD, MMQ_INC_NEW, "mmq-includes")
    sub(mmq, MMQ_DISP_OLD, MMQ_DISP_NEW, "mmq-dispatch")
    sub(cmake, CMAKE_OLD, CMAKE_NEW, "cmake-option")
elif mode == "revert":
    sub(mmq, MMQ_INC_NEW, MMQ_INC_OLD, "mmq-includes")
    sub(mmq, MMQ_DISP_NEW, MMQ_DISP_OLD, "mmq-dispatch")
    sub(cmake, CMAKE_NEW, CMAKE_OLD, "cmake-option")
else:
    sys.exit(f"usage: {sys.argv[0]} apply|revert")
print("OK", mode)
