"""Build the Windows CUDA variant's self-contained PTX header."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent


def embed(header, test=False):
    with tempfile.TemporaryDirectory() as tmp:
        ptx = Path(tmp) / "kt.ptx"
        if test and not os.environ.get("CUDA_PATH"):
            # Mock-device tests can run on a CUDA-enabled PyTorch installation.
            import runpy
            experiment = runpy.run_path(str(here.parent / "experiments/cuda/run.py"))
            source = (here / "Composite.cu").read_bytes().replace(
                b'#include "Batch.h"', (here / "Batch.h").read_bytes().replace(b"#pragma once", b""))
            experiment["compile_nvrtc"](ptx, source)
        else:
            nvcc = Path(os.environ.get("CUDA_PATH", "")) / "bin/nvcc.exe"
            if not nvcc.is_file():
                raise SystemExit("CUDA build requires CUDA_PATH pointing at the CUDA Toolkit.")
            subprocess.run([nvcc, "--ptx", "--std=c++14", "--gpu-architecture=compute_75",
                            here / "Composite.cu", "-o", ptx], cwd=tmp, check=True)
        data = ptx.read_bytes() + b"\0"
        lines = [",".join(map(str, data[i:i+32])) for i in range(0, len(data), 32)]
        header.write_text("static const unsigned char kTriggerPtx[] = {\n" +
                          ",\n".join(lines) + "\n};\n", encoding="ascii")


if __name__ == "__main__":
    embed(Path(sys.argv[1]))
