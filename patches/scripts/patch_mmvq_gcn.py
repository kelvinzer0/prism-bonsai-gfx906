#!/usr/bin/env python3
"""GCN (gfx906) PTQ1_0 MMVQ geometry tuning: 4 warps (ncols<=4) + 2 rows/block (ncols==1).
Usage: patch_mmvq_gcn.py apply|revert
"""
import sys
mode = sys.argv[1]
path = "/mnt/models/prism-src/ggml/src/ggml-cuda/mmvq.cu"
src = open(path).read()

NW_OLD = """    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;"""
NW_NEW = """    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        if (type == GGML_TYPE_PTQ1_0 && ncols_dst <= 4) {
            return 4;
        }
        switch (ncols_dst) {
            case 1:
                return 2;"""

ROWS_OLD = """                return table_id == MMVQ_PARAMETERS_GENERIC && mmvq_two_rows_ncols1(type) ? (type == GGML_TYPE_Q1_0 ? 4 : 2) : 1;"""
ROWS_NEW = """                if (table_id == MMVQ_PARAMETERS_GCN && type == GGML_TYPE_PTQ1_0) {
                    return 2;
                }
                return table_id == MMVQ_PARAMETERS_GENERIC && mmvq_two_rows_ncols1(type) ? (type == GGML_TYPE_Q1_0 ? 4 : 2) : 1;"""

def sub(old, new, tag):
    global src
    n = src.count(old)
    assert n == 1, f"{tag}: count={n}"
    src = src.replace(old, new)
    print(f"{tag}: patched")

if mode == "apply":
    sub(NW_OLD, NW_NEW, "calc_nwarps-gcn-ptq1")
    sub(ROWS_OLD, ROWS_NEW, "calc_rows-gcn-ptq1")
elif mode == "revert":
    sub(NW_NEW, NW_OLD, "calc_nwarps-gcn-ptq1")
    sub(ROWS_NEW, ROWS_OLD, "calc_rows-gcn-ptq1")
else:
    sys.exit(f"usage: {sys.argv[0]} apply|revert")
open(path, "w").write(src)
print("OK", mode)
