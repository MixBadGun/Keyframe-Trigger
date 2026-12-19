"""Run with Python 3 in a VS x64 Native Tools prompt. No SDK or AE required."""
from pathlib import Path
import importlib.util
import os
import runpy
import sys
import subprocess
import tempfile

here = Path(__file__).resolve().parent
repo = here.parent


def source(path):
    return (repo / path).read_text(encoding="utf-8")


header = source("KTrigger.h")
cpp = source("KTrigger.cpp")
# Use the real parameter indices, math, planner, frame setup and both render paths.
code = header[header.index("enum {"):header.index('extern "C"')]
code += source("KTrigger_Func.cpp").replace('#include "KTrigger.h"', '')
# Include the actual popup-to-transfer table, not a mock numeric mapping.
table = cpp.rindex("typedef struct {", 0, cpp.index("} XferTable;"))
code += cpp[table:cpp.index('extern "C" DllExport')]
emu = "--emu" in sys.argv
gpu = emu or "--cuda" in sys.argv
if gpu:
    # Exercise the actual selector switch, not just the individual handlers.
    code += cpp[cpp.rindex("PF_Err\nEffectMain("):]
with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp) / "source.inc").write_text(code, encoding="utf-8")
    options = ["/I" + tmp, "/I" + str(repo), "/DKTRIGGER_DIAGNOSTICS"]
    if emu:
        # The device path and the kernel source, executed on the CPU.
        options += ["/DKTRIGGER_CUDA", "/DKT_CUDA_EMU", "/DNOMINMAX"]
    elif gpu:
        runpy.run_path(str(repo / "GPU/ptx.py"))["embed"](Path(tmp) / "KTriggerPtx.h")
        cuda = (Path(os.environ["CUDA_PATH"]) if os.environ.get("CUDA_PATH") else
                Path(importlib.util.find_spec("triton").origin).parent / "backends/nvidia")
        options += ["/DKTRIGGER_CUDA", "/DNOMINMAX", "/I" + str(cuda / "include"),
                    str(cuda / "lib/x64/cuda.lib")]
    if "--benchmark" in sys.argv:
        options += ["/DKT_BENCHMARK"]
    subprocess.run(["cl", "/nologo", "/EHsc", "/O2", "/std:c++14", "/utf-8", "/W4",
                    *options, str(here / "render.cpp")], cwd=tmp, check=True)
    subprocess.run([str(Path(tmp) / "render.exe")], cwd=tmp, check=True)
