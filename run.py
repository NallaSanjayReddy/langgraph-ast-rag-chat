#!/usr/bin/env python3
"""Launch the LangGraph Hybrid AST + BM25 + Qdrant RAG Chat localhost server."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _reexec_in_venv_if_available() -> None:
    """If invoked with global Python while a local .venv exists, re-run cleanly inside .venv."""
    candidates = [
        ROOT / ".venv" / "Scripts" / "python.exe",
        ROOT / ".venv" / "bin" / "python",
    ]
    current = Path(sys.executable).resolve()
    for venv_py in candidates:
        if venv_py.exists() and venv_py.resolve() != current:
            proc = subprocess.Popen([str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]])
            try:
                raise SystemExit(proc.wait())
            except KeyboardInterrupt:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise SystemExit(0) from None


try:
    import uvicorn
    from dotenv import load_dotenv
except ModuleNotFoundError as exc:
    _reexec_in_venv_if_available()
    print(
        f"Missing dependency ({exc.name}). Run:\n"
        f"  .venv\\Scripts\\python.exe run.py\n"
        f"or install dependencies with:\n"
        f"  pip install -r requirements.txt",
        file=sys.stderr,
    )
    raise SystemExit(1) from None

load_dotenv()


def main() -> None:
    if "--check" in sys.argv:
        print(f"OK: running with {sys.executable} (uvicorn {uvicorn.__version__})")
        return
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    host = os.environ.get("APP_HOST", "127.0.0.1")
    port = int(os.environ.get("APP_PORT", "8000"))
    reload_enabled = os.environ.get("APP_RELOAD", "1").strip().lower() not in ("0", "false", "no")
    print(f"\n  LangGraph AST RAG Chat running at http://{host}:{port}\n", flush=True)
    uvicorn.run(
        "app.main:create_app",
        factory=True,
        host=host,
        port=port,
        reload=reload_enabled,
        reload_dirs=[str(ROOT / "app")] if reload_enabled else None,
        log_level="info",
    )


if __name__ == "__main__":
    main()
