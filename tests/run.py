"""Run with Python 3 in a VS x64 Native Tools prompt. No SDK or AE required."""
from pathlib import Path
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
code += cpp[cpp.index("struct Source {"):cpp.index('extern "C" DllExport')]
with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp) / "source.inc").write_text(code, encoding="utf-8")
    subprocess.run(["cl", "/nologo", "/EHsc", "/O2", "/std:c++14", "/utf-8", "/W4",
                    "/I" + tmp, str(here / "render.cpp")], cwd=tmp, check=True)
    subprocess.run([str(Path(tmp) / "render.exe")], cwd=tmp, check=True)
