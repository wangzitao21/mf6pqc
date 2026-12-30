"""Resolve the MODFLOW library and executable for the examples."""

import os
import sys
from pathlib import Path

DEFAULT_BIN = Path(__file__).resolve().parents[1] / "bin" / "mf6.8.0"


def modflow_paths() -> tuple[Path, str]:
    """Prefer individual overrides, then MF6PQC_BIN, then the repository binaries."""
    folder = Path(os.environ.get("MF6PQC_BIN", DEFAULT_BIN)).expanduser().resolve()
    library_name = {"win32": "libmf6.dll", "darwin": "libmf6.dylib"}.get(sys.platform, "libmf6.so")
    library = Path(os.environ.get("MF6PQC_LIBMF6", folder / library_name)).expanduser()
    executable = folder / ("mf6.exe" if sys.platform == "win32" else "mf6")
    # FloPy can also find mf6 on PATH when only the shared library was supplied.
    default_exe = str(executable) if "MF6PQC_BIN" in os.environ or executable.is_file() else "mf6"
    return library.resolve(), os.environ.get("MF6PQC_MF6_EXE", default_exe)
