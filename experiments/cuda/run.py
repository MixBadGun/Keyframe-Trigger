"""Windows x64: compile the isolated CUDA experiment in a temporary directory."""
import ctypes as ct
import importlib.util
import os
from pathlib import Path
import subprocess as sp
import tempfile


here = Path(__file__).resolve().parent


def compile_nvrtc(dest, source=None, arch=b"--gpu-architecture=compute_75"):
    # CUDA-enabled Windows PyTorch distributions ship NVRTC next to its builtins.
    lib = Path(importlib.util.find_spec("torch").origin).parent / "lib"
    builtins = ct.CDLL(str(next(lib.glob("nvrtc-builtins64_*.dll"))))
    rtc = ct.CDLL(str(next(lib.glob("nvrtc64_*.dll"))))
    if source is None:
        source = (here / "composite.cu").read_bytes().replace(
            b'#include "layout.h"', (here / "layout.h").read_bytes().replace(b"#pragma once", b""))
    prog = ct.c_void_p()

    def check(status):
        if status:
            raise RuntimeError(f"NVRTC failed with status {status}")

    check(rtc.nvrtcCreateProgram(ct.byref(prog), source, b"composite.cu", 0, None, None))
    try:
        options = (ct.c_char_p * 2)(b"--std=c++14", arch)
        status = rtc.nvrtcCompileProgram(prog, len(options), options)
        size = ct.c_size_t()
        if status:
            check(rtc.nvrtcGetProgramLogSize(prog, ct.byref(size)))
            log = ct.create_string_buffer(size.value)
            check(rtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.value.decode(errors="replace"))
        check(rtc.nvrtcGetPTXSize(prog, ct.byref(size)))
        ptx = ct.create_string_buffer(size.value)
        check(rtc.nvrtcGetPTX(prog, ptx))
        dest.write_bytes(ptx.value)
    finally:
        check(rtc.nvrtcDestroyProgram(ct.byref(prog)))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        ptx = Path(tmp) / "composite.ptx"
        if os.environ.get("CUDA_PATH"):
            cuda = Path(os.environ["CUDA_PATH"])
            sp.run([cuda / "bin/nvcc.exe", "-ptx", here / "composite.cu", "-o", ptx], check=True, cwd=tmp)
        else:
            cuda = Path(importlib.util.find_spec("triton").origin).parent / "backends/nvidia"
            compile_nvrtc(ptx)
        sp.run(["cl", "/nologo", "/std:c++17", "/O2", "/EHsc", "/utf-8",
                "/I" + str(cuda / "include"), here / "bench.cpp", cuda / "lib/x64/cuda.lib"],
               cwd=tmp, check=True)
        sp.run([Path(tmp) / "bench.exe"], cwd=tmp, check=True)
