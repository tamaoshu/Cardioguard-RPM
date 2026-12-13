from __future__ import annotations

import time
from uuid import UUID

from app.telemetry_ws_auth import issue_query, sign_telemetry_ws, verify_telemetry_ws

TOKEN = UUID("9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d")
OTHER = UUID("11111111-1111-1111-1111-111111111111")
SECRET = "cardioguard-telemetry-ws-dev-secret"


def test_verify_accepts_valid_signature() -> None:
    exp = int(time.time()) + 600
    sig = sign_telemetry_ws(TOKEN, exp, SECRET)
    ok, reason = verify_telemetry_ws(TOKEN, str(exp), sig, SECRET)
    assert ok and reason == "ok"


def test_verify_rejects_missing_and_bad_sig() -> None:
    exp = int(time.time()) + 600
    assert verify_telemetry_ws(TOKEN, None, "x", SECRET)[0] is False
    assert verify_telemetry_ws(TOKEN, str(exp), None, SECRET)[0] is False
    assert verify_telemetry_ws(TOKEN, str(exp), "deadbeef", SECRET)[1] == "bad_sig"


def test_verify_rejects_expired() -> None:
    exp = int(time.time()) - 10
    sig = sign_telemetry_ws(TOKEN, exp, SECRET)
    ok, reason = verify_telemetry_ws(TOKEN, str(exp), sig, SECRET)
    assert ok is False
    assert reason == "expired"


def test_verify_rejects_foreign_token_signature() -> None:
    exp = int(time.time()) + 600
    # Signature bound to OTHER must not authorize TOKEN.
    sig = sign_telemetry_ws(OTHER, exp, SECRET)
    ok, reason = verify_telemetry_ws(TOKEN, str(exp), sig, SECRET)
    assert ok is False
    assert reason == "bad_sig"


def test_issue_query_roundtrip() -> None:
    q = issue_query(TOKEN, SECRET, ttl_sec=120)
    assert "exp=" in q and "sig=" in q
    parts = dict(p.split("=", 1) for p in q.split("&"))
    ok, _ = verify_telemetry_ws(TOKEN, parts["exp"], parts["sig"], SECRET)
    assert ok
