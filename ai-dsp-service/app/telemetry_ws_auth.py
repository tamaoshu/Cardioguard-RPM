"""HMAC + TTL gate for /ws/telemetry/{telemetry_token} ingest.

The path UUID remains the stable patient telemetry_token (Kafka/Influx key).
Query params ``exp`` (unix seconds) and ``sig`` (hex HMAC-SHA256 of
``{token}|{exp}``) prove knowledge of TELEMETRY_WS_SECRET within TTL.
Not one-time; reusable until exp. Does not look up Postgres.
"""

from __future__ import annotations

import hmac
import hashlib
import time
from uuid import UUID


def sign_telemetry_ws(token: UUID | str, exp: int, secret: str) -> str:
    payload = f"{token}|{exp}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def verify_telemetry_ws(
    token: UUID | str,
    exp_raw: str | None,
    sig: str | None,
    secret: str,
    *,
    now: float | None = None,
) -> tuple[bool, str]:
    if not secret:
        return False, "missing_secret"
    if exp_raw is None or str(exp_raw).strip() == "":
        return False, "missing_exp"
    if sig is None or str(sig).strip() == "":
        return False, "missing_sig"
    try:
        exp = int(str(exp_raw).strip())
    except ValueError:
        return False, "bad_exp"
    current = time.time() if now is None else float(now)
    if exp < current:
        return False, "expired"
    expected = sign_telemetry_ws(token, exp, secret)
    provided = str(sig).strip().lower()
    if not hmac.compare_digest(expected, provided):
        return False, "bad_sig"
    return True, "ok"


def issue_query(token: UUID | str, secret: str, ttl_sec: int = 3600) -> str:
    exp = int(time.time()) + max(1, int(ttl_sec))
    sig = sign_telemetry_ws(token, exp, secret)
    return f"exp={exp}&sig={sig}"
