#!/usr/bin/env python3
"""GCN warptile experiment: enlarge m-tile for integer MMQ (PTQ1_0 prefill path) 64x64 -> 128x128."""
import sys
path = "/mnt/models/prism-src/ggml/src/ggml-vulkan/ggml-vulkan.cpp"
mode = sys.argv[1] if len(sys.argv) > 1 else "apply"
src = open(path).read()
OLD = """            m_warptile_mmq = m_warptile_mmq_int = { 256, 64, 64, 32, 16, 16, 2, 2, 2, 1, 16 };
            m_warptile_mmqid = m_warptile_mmqid_int = { 256, 64, 64, 32, 16, 16, 2, 2, 2, 1, 16 };"""
NEW = """            m_warptile_mmq = { 256, 64, 64, 32, 16, 16, 2, 2, 2, 1, 16 };
            m_warptile_mmq_int = { 256, 128, 128, 32, 16, 16, 2, 2, 2, 1, 16 };
            m_warptile_mmqid = { 256, 64, 64, 32, 16, 16, 2, 2, 2, 1, 16 };
            m_warptile_mmqid_int = { 256, 128, 128, 32, 16, 16, 2, 2, 2, 1, 16 };"""
if mode == "apply":
    assert src.count(OLD) == 1, f"OLD count={src.count(OLD)}"
    open(path, "w").write(src.replace(OLD, NEW))
    print("patched")
elif mode == "revert":
    assert src.count(NEW) == 1, f"NEW count={src.count(NEW)}"
    open(path, "w").write(src.replace(NEW, OLD))
    print("reverted")
else:
    print("usage: patch_gcn.py apply|revert"); sys.exit(1)
