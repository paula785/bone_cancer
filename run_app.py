"""One-click launcher that prepares BTXRD models, owns the server process, and guarantees clean shutdown."""

from __future__ import annotations

import argparse
import atexit
import ctypes
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

BASE_DIR = Path(__file__).resolve().parent
PID_FILE = BASE_DIR / ".bonescan_server.pid"

REQUIRED_ASSETS = [
    BASE_DIR / "models" / "btxrd_yolov8" / "YOLOv8.pt",
    BASE_DIR / "models" / "btxrd_effnet_b3" / "EfficientNet-B3.pt",
    BASE_DIR / "models" / "btxrd_effnet_v2s" / "e2_focal_loss.pth",
    BASE_DIR / "models" / "btxrd_effnet_v2s" / "e3_roi_metadata.pth",
    BASE_DIR / "static" / "samples" / "malignant_1.jpeg",
]

_SHUTDOWN_LOCK = threading.Lock()
_SHUTDOWN_STARTED = False
_CTRL_HANDLER_REF = None  # Keep ctypes callback alive for process lifetime
_ACTIVE_SERVER: uvicorn.Server | None = None
_ACTIVE_APP = None


def ensure_models_and_samples() -> None:
    """Verify or download paula_samy trained BTXRD checkpoints, training references, and test X-rays if missing."""
    missing = [p for p in REQUIRED_ASSETS if not p.is_file()]
    if not missing:
        return
    print("Missing Bone Cancer model checkpoints or sample images detected:")
    for m in missing:
        print(f"  - {m.relative_to(BASE_DIR)}")
    print("Running scripts/download_models.py ...")
    subprocess.check_call([sys.executable, str(BASE_DIR / "scripts" / "download_models.py")])


def _is_health_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1.0) as resp:
            return resp.status == 200
    except Exception:
        return False


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _kill_pid(pid: int) -> None:
    if pid <= 0 or pid == os.getpid():
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def _stop_stale_server(host: str, port: int) -> None:
    """Terminate any leftover BoneScan server so this terminal window owns the active backend & models."""
    if PID_FILE.is_file():
        try:
            old_pid = int(PID_FILE.read_text(encoding="utf-8").strip())
            _kill_pid(old_pid)
        except Exception:
            pass
        PID_FILE.unlink(missing_ok=True)

    if _port_in_use(host, port) and os.name == "nt":
        ps_cmd = (
            f"Get-NetTCPConnection -LocalPort {int(port)} -State Listen -ErrorAction SilentlyContinue "
            f"| ForEach-Object {{ if ($_.OwningProcess -ne {os.getpid()}) {{ Stop-Process -Id $_.OwningProcess -Force }} }}"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(15):
            if not _port_in_use(host, port):
                break
            time.sleep(0.2)


def _remove_pid_file() -> None:
    try:
        if PID_FILE.is_file() and PID_FILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
            PID_FILE.unlink(missing_ok=True)
    except Exception:
        pass


def shutdown_everything(hard_exit: bool = False) -> None:
    """Unload all PyTorch/YOLO models, signal uvicorn exit, and remove PID lock."""
    global _SHUTDOWN_STARTED
    with _SHUTDOWN_LOCK:
        if _SHUTDOWN_STARTED:
            return
        _SHUTDOWN_STARTED = True

        print("\n[BoneScan PACS] Shutting down server and unloading all models...")
        if _ACTIVE_SERVER is not None:
            _ACTIVE_SERVER.should_exit = True
            _ACTIVE_SERVER.force_exit = True

        try:
            if _ACTIVE_APP is not None and hasattr(_ACTIVE_APP.state, "service"):
                _ACTIVE_APP.state.service.unload()
        except Exception:
            pass

        _remove_pid_file()
        print("[BoneScan PACS] All models unloaded cleanly.")

    if hard_exit:
        os._exit(0)


def _install_shutdown_hooks() -> None:
    """Bind atexit, POSIX/Windows signals, and Win32 console close events to shutdown_everything()."""
    global _CTRL_HANDLER_REF
    atexit.register(shutdown_everything, False)

    def _sig_handler(_signum, _frame):
        shutdown_everything(hard_exit=False)

    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _sig_handler)
            except Exception:
                pass

    if os.name == "nt":
        try:
            handler_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_uint)

            def _win_ctrl_handler(ctrl_type: int) -> bool:
                # CTRL_C_EVENT=0, CTRL_BREAK_EVENT=1, CTRL_CLOSE_EVENT=2, CTRL_LOGOFF_EVENT=5, CTRL_SHUTDOWN_EVENT=6
                if ctrl_type in (0, 1, 2, 5, 6):
                    is_console_close = ctrl_type in (2, 5, 6)
                    shutdown_everything(hard_exit=is_console_close)
                    return True
                return False

            _CTRL_HANDLER_REF = handler_type(_win_ctrl_handler)
            ctypes.windll.kernel32.SetConsoleCtrlHandler(_CTRL_HANDLER_REF, True)
        except Exception:
            pass


def _open_browser_when_ready(host: str, port: int) -> None:
    base_url = f"http://{host}:{port}"
    health_url = f"{base_url}/api/health"
    for _ in range(120):
        if _SHUTDOWN_STARTED:
            return
        if _is_health_ok(health_url):
            print(f"\n[BoneScan PACS] Ready -> Opening {base_url}")
            webbrowser.open(base_url)
            return
        time.sleep(0.5)


def main() -> None:
    global _ACTIVE_SERVER, _ACTIVE_APP

    parser = argparse.ArgumentParser(description="Launch BoneScan PACS Bone Cancer backend, models, and frontend.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser.")
    args = parser.parse_args()

    os.chdir(BASE_DIR)
    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))

    ensure_models_and_samples()
    _stop_stale_server(args.host, args.port)
    _install_shutdown_hooks()

    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")

    from app.main import app as fastapi_app

    _ACTIVE_APP = fastapi_app
    base_url = f"http://{args.host}:{args.port}"

    print("=" * 70)
    print("  BoneScan PACS - BTXRD Bone Cancer Detection, Segmentation & XAI")
    print(f"  Server URL : {base_url}")
    print(f"  Server PID : {os.getpid()}")
    print("  Shutdown   : Close this terminal window or press CTRL+C")
    print("=" * 70)

    if not args.no_browser:
        threading.Thread(
            target=_open_browser_when_ready, args=(args.host, args.port), daemon=True
        ).start()

    config = uvicorn.Config(fastapi_app, host=args.host, port=args.port, log_level="info")
    server = uvicorn.Server(config)
    _ACTIVE_SERVER = server

    try:
        server.run()
    finally:
        shutdown_everything(hard_exit=False)


if __name__ == "__main__":
    main()
