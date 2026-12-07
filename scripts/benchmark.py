"""Measure the complete local HTTP path on a disposable database and port."""

import json, os, sys, time, tempfile, socket, secrets, subprocess
from pathlib import Path
from statistics import median
import requests, numpy as np

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as temp, socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    token = secrets.token_urlsafe(24)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        env=os.environ
        | {"FARM_DATA": temp, "FARM_ADMIN_KEY": token, "OMP_NUM_THREADS": "1"},
        cwd=root,
    )
    base = f"http://127.0.0.1:{port}/api/v1/"
    try:
        for i in range(120):
            try:
                if requests.get(base + "health", timeout=1).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(0.25)
        with requests.Session() as session:
            session.headers.update({"X-API-Key": token})

            def post(path, body=None, **params):
                r = session.post(base + path, json=body, params=params, timeout=120)
                r.raise_for_status()
                return r.json()

            def get(path):
                r = session.get(base + path, timeout=15)
                r.raise_for_status()
                return r.json()

            latency = []
            accepted = 0
            for seed in range(100):
                start = time.perf_counter()
                result = post("simulation/generate", {"count": 1, "seed": seed})
                latency.append((time.perf_counter() - start) * 1000)
                accepted += result["stored"]
            # Independent simulation with a fixed seed and class mix.
            session.delete(
                base + "simulation/reset", params={"confirm": True}
            ).raise_for_status()
            post("simulation/generate", {"count": 400, "seed": 778, "stress": 0.68})
            candidate = post("threshold/optimize")
            verdict = (
                post(
                    "threshold/validate",
                    threshold_id=candidate["threshold_id"],
                    apply=True,
                )
                if candidate["status"] == "proposed"
                else candidate
            )
            batch = get("threshold/metrics")
            sample = get("predictions/latest")
            # Repeat inference on the identical observation to separate numerical
            # determinism from physical sensing repeatability.
            payload = {
                k: sample[k]
                for k in [
                    "sample_id",
                    "plant_id",
                    "field_id",
                    "zone_id",
                    "gps_fix",
                    "latitude",
                    "longitude",
                    "timestamp",
                    "spectral_data",
                    "measurement_type",
                    "data_source",
                ]
            }
            repeated = [
                post("predict", payload)["prediction"]["stress_score"]
                for _ in range(20)
            ]
            report = dict(
                requests=len(latency),
                stored=accepted,
                median_http_ms=median(latency),
                p95_http_ms=float(np.percentile(latency, 95)),
                maximum_http_ms=max(latency),
                software_repeat_score_range=max(repeated) - min(repeated),
                repeats=20,
                learning=dict(
                    data_source="simulation",
                    seed=778,
                    stress_proportion=0.68,
                    initial=batch["previous_threshold"],
                    candidate=batch["candidate_threshold"],
                    optimization_records=batch["training_record_count"],
                    validation_records=batch["validation_record_count"],
                    **verdict,
                ),
            )
            (root / "docs/benchmark.json").write_text(json.dumps(report, indent=2))
    finally:
        proc.terminate()
        proc.wait(timeout=15)
