from __future__ import annotations

"""Compatibility wrapper for the previous server entry point.

The project originally exposed a lightweight ``http.server`` application from this
module. The production-style upgrade now uses FastAPI + Uvicorn. This file stays
in place so older imports continue to work while directing callers to the new app.
"""

from api import create_app


def run_server(host: str = "127.0.0.1", port: int = 8012) -> None:
    """Run the FastAPI application through Uvicorn.

    This preserves backward compatibility for scripts that still import
    ``src.server.run_server``.
    """

    try:
        import uvicorn
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "uvicorn is not installed. Run `python -m pip install -r requirements.txt` first."
        ) from exc

    uvicorn.run(create_app(), host=host, port=port)
