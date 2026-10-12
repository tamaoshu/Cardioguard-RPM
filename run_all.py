
from __future__ import annotations

import sys

def main() -> int:
    print(
        "This launcher is obsolete.\n"
        "Use: docker compose up --build\n"
        "Or:  cd ai-dsp-service && uvicorn app.main:app --port 8081\n"
        "See README.md.",
        file=sys.stderr,
    )
    return 1

if __name__ == "__main__":
    raise SystemExit(main())
