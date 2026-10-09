
from __future__ import annotations

import sys

def main() -> int:
    print(
        "run_all.py is deprecated after Sprint 1 monorepo migration.\n"
        "Use: docker compose up --build\n"
        "Or:  cd ai-dsp-service && uvicorn app.main:app --port 8081\n"
        "See README.md for details.",
        file=sys.stderr,
    )
    return 1

if __name__ == "__main__":
    raise SystemExit(main())
