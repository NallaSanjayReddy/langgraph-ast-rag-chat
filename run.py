#!/usr/bin/env python3
"""Launch the LangGraph Hybrid AST + BM25 + Qdrant RAG Chat localhost server."""
import os
import sys
import uvicorn
from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    host = os.environ.get("APP_HOST", "127.0.0.1")
    port = int(os.environ.get("APP_PORT", "8000"))
    print(f"\n  LangGraph AST RAG Chat running at http://{host}:{port}\n", flush=True)
    uvicorn.run("app.main:create_app", factory=True, host=host, port=port, reload=False, log_level="info")


if __name__ == "__main__":
    main()
