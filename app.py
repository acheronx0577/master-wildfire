#!/usr/bin/env python3
"""Launch the local MASTER wildfire web app (Oreana-styled FastAPI UI)."""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    os.chdir(ROOT)
    sys.path.insert(0, os.path.join(ROOT, "code"))
    import uvicorn
    from app_server import app

    uvicorn.run(app, host="127.0.0.1", port=7860, reload=False)


if __name__ == "__main__":
    main()