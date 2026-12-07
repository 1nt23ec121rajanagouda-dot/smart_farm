import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

root = Path(__file__).resolve().parents[1]
os.chdir(root)
api_port = int(os.getenv("FARM_API_PORT", "8000"))
ui_port = int(os.getenv("FARM_UI_PORT", "8501"))
host = os.getenv("FARM_BIND", "127.0.0.1")
if api_port == ui_port:
    sys.exit("Choose distinct API and dashboard ports.")
for ip, port in [(host, api_port), ("127.0.0.1", ui_port)]:
    try:
        with socket.socket() as sock:
            sock.bind((ip, port))
    except OSError:
        sys.exit(
            f"Port {port} unavailable. Set FARM_API_PORT or FARM_UI_PORT and retry."
        )
local_api_host = "127.0.0.1" if host == "0.0.0.0" else host
os.environ["FARM_API_URL"] = f"http://{local_api_host}:{api_port}"
os.environ.setdefault("OMP_NUM_THREADS", "1")
children = []
try:
    children.append(
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                host,
                "--port",
                str(api_port),
            ]
        )
    )
    for i in range(120):
        if children[0].poll() is not None:
            sys.exit("Backend startup failed")
        try:
            with urlopen(os.environ["FARM_API_URL"] + "/api/v1/health", timeout=1):
                break
        except OSError:
            time.sleep(0.5)
    else:
        sys.exit("Backend did not become healthy within 60 seconds")
    children.append(
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "frontend/app.py",
                "--server.address",
                "127.0.0.1",
                "--server.port",
                str(ui_port),
            ]
        )
    )
    print(
        f"Dashboard http://localhost:{ui_port}  |  API docs http://localhost:{api_port}/docs",
        flush=True,
    )
    while all(c.poll() is None for c in children):
        time.sleep(0.5)
except KeyboardInterrupt:
    pass
finally:
    for c in reversed(children):
        if c.poll() is None:
            c.terminate()
    for c in children:
        c.wait()
