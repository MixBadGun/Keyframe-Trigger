"""Regenerate GPU/KTriggerPtx.h, the kernel embedded in the Windows plug-in.

Run `python GPU/ptx.py` after changing Composite.cu or Batch.h and commit the
result. Uses nvcc when CUDA_PATH is set, otherwise the NVRTC that ships with a
CUDA build of PyTorch. No GPU is needed to compile."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent


def embed(header):
    with tempfile.TemporaryDirectory() as tmp:
        ptx = Path(tmp) / "kt.ptx"
        if not os.environ.get("CUDA_PATH"):
            import runpy
            experiment = runpy.run_path(str(here.parent / "experiments/cuda/run.py"))
            source = (here / "Composite.cu").read_bytes().replace(
                b'#include "Batch.h"', (here / "Batch.h").read_bytes().replace(b"#pragma once", b""))
            experiment["compile_nvrtc"](ptx, source)
        else:
            nvcc = Path(os.environ["CUDA_PATH"]) / "bin/nvcc.exe"
            subprocess.run([nvcc, "--ptx", "--std=c++14", "--gpu-architecture=compute_75",
                            here / "Composite.cu", "-o", ptx], cwd=tmp, check=True)
        data = ptx.read_bytes() + b"\0"
        lines = [",".join(map(str, data[i:i+32])) for i in range(0, len(data), 32)]
        header.write_text("// Generated from Composite.cu by GPU/ptx.py. Do not edit.\n"
                          "static const unsigned char kTriggerPtx[] = {\n" +
                          ",\n".join(lines) + "\n};\n", encoding="ascii")


if __name__ == "__main__":
    embed(Path(sys.argv[1]) if len(sys.argv) > 1 else here / "KTriggerPtx.h")
