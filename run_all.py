
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
DIST = FRONTEND / "dist"
PYTHON = sys.executable

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start CardioECG backend + React dashboard + sensor emulator."
    )
    parser.add_argument(
        "--profile",
        default="normal",
        choices=("normal", "arrhythmia", "noise"),
        help="Initial emulator patient profile (default: normal)",
    )
    parser.add_argument(
        "--backend-port",
        type=int,
        default=8000,
        help="FastAPI / uvicorn port (default: 8000)",
    )
    parser.add_argument(
        "--ui-port",
        type=int,
        default=5173,
        help="Vite dev-server port when --dev is set (default: 5173)",
    )
    parser.add_argument(
        "--control-port",
        type=int,
        default=8001,
        help="Emulator HTTP control port (default: 8001)",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Also start Vite dev server (hot reload); open :5173 instead of :8000",
    )
    parser.add_argument(
        "--no-build",
        action="store_true",
        help="Skip automatic ``npm run build`` when dist/ is missing",
    )
    parser.add_argument(
        "--no-emulator",
        action="store_true",
        help="Skip starting the sensor emulator",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open a browser tab",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Run uvicorn with --reload (dev only)",
    )
    return parser.parse_args()

def _wait_http(url: str, timeout_s: float = 45.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if 200 <= int(resp.status) < 500:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.4)
    return False

def _spawn(
    label: str,
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> subprocess.Popen[bytes]:
    print(f"[run_all] starting {label}: {' '.join(cmd)}")
    creationflags = 0
    if sys.platform == "win32":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
    return subprocess.Popen(
        cmd,
        cwd=str(cwd or ROOT),
        env=env,
        creationflags=creationflags,
    )

def _terminate(proc: subprocess.Popen[bytes], label: str, timeout_s: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    print(f"[run_all] stopping {label} (pid={proc.pid})")
    try:
        if sys.platform == "win32":
            proc.send_signal(signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
        else:
            proc.send_signal(signal.SIGTERM)
    except OSError:
        pass

    try:
        proc.wait(timeout=timeout_s)
        return
    except subprocess.TimeoutExpired:
        pass

    print(f"[run_all] force-killing {label} (pid={proc.pid})")
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass

def _ensure_frontend_build() -> None:
    if not FRONTEND.is_dir():
        raise SystemExit(f"frontend directory missing: {FRONTEND}")
    if (DIST / "index.html").is_file():
        print("[run_all] SPA build found at frontend/dist")
        return

    print("[run_all] SPA build missing — running npm install && npm run build")
    npm = "npm.cmd" if sys.platform == "win32" else "npm"
    install = subprocess.run([npm, "install"], cwd=str(FRONTEND), check=False)
    if install.returncode != 0:
        raise SystemExit("npm install failed")
    build = subprocess.run([npm, "run", "build"], cwd=str(FRONTEND), check=False)
    if build.returncode != 0:
        raise SystemExit("npm run build failed")
    if not (DIST / "index.html").is_file():
        raise SystemExit("frontend/dist/index.html was not produced")

def main() -> int:
    args = _parse_args()
    os.chdir(ROOT)

    if not args.dev and not args.no_build:
        _ensure_frontend_build()
    elif args.dev:
        print("[run_all] --dev mode: Vite will serve the UI (build not required)")

    procs: list[tuple[str, subprocess.Popen[bytes]]] = []
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    backend_cmd = [
        PYTHON,
        "-m",
        "uvicorn",
        "backend.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.backend_port),
    ]
    if args.reload or args.dev:
        backend_cmd.append("--reload")

    try:
        procs.append(("backend", _spawn("backend", backend_cmd, env=env)))

        health = f"http://127.0.0.1:{args.backend_port}/health"
        print(f"[run_all] waiting for backend health at {health} ...")
        if not _wait_http(health):
            print("[run_all] ERROR: backend did not become healthy in time", file=sys.stderr)
            return 1
        print("[run_all] backend is up")

        ui_url = f"http://127.0.0.1:{args.backend_port}/"
        if args.dev:
            npm = "npm.cmd" if sys.platform == "win32" else "npm"
            if not (FRONTEND / "node_modules").is_dir():
                print("[run_all] installing frontend deps …")
                subprocess.run([npm, "install"], cwd=str(FRONTEND), check=True)
            vite_cmd = [npm, "run", "dev", "--", "--host", "127.0.0.1", "--port", str(args.ui_port)]
            procs.append(("vite", _spawn("vite", vite_cmd, env=env, cwd=FRONTEND)))
            ui_url = f"http://127.0.0.1:{args.ui_port}/"
            if not _wait_http(ui_url, timeout_s=60.0):
                print("[run_all] WARNING: Vite not reachable yet", file=sys.stderr)

        if not args.no_emulator:
            emu_cmd = [
                PYTHON,
                "sensor_emulator.py",
                "--profile",
                args.profile,
                "--ws-url",
                f"ws://127.0.0.1:{args.backend_port}/ws/telemetry",
                "--control-host",
                "127.0.0.1",
                "--control-port",
                str(args.control_port),
            ]
            time.sleep(0.5)
            procs.append(("emulator", _spawn("emulator", emu_cmd, env=env)))

            control = f"http://127.0.0.1:{args.control_port}/status"
            print(f"[run_all] waiting for emulator control at {control} ...")
            if _wait_http(control, timeout_s=60.0):
                print("[run_all] emulator is up")
            else:
                print(
                    "[run_all] WARNING: emulator control API not reachable yet "
                    "(it may still be loading MIT-BIH CSVs)",
                    file=sys.stderr,
                )

        print()
        print("=" * 60)
        print("  CardioECG stack is running")
        print(f"  Backend   : http://127.0.0.1:{args.backend_port}/health")
        print(f"  Dashboard : {ui_url}")
        if not args.no_emulator:
            print(f"  Emulator  : http://127.0.0.1:{args.control_port}/status")
            print(f"  Profile   : {args.profile}")
        print("  Press Ctrl+C to stop everything")
        print("=" * 60)
        print()

        if not args.no_browser:
            try:
                webbrowser.open(ui_url)
            except Exception:
                pass

        while True:
            for label, proc in procs:
                code = proc.poll()
                if code is not None:
                    print(f"[run_all] {label} exited with code {code}")
                    return int(code) if code != 0 else 0
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n[run_all] Ctrl+C received — shutting down")
        return 0
    finally:
        for label, proc in reversed(procs):
            _terminate(proc, label)

if __name__ == "__main__":
    raise SystemExit(main())
