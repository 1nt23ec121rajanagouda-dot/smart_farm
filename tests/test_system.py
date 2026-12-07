import io
import json
import sqlite3
import subprocess
import sys
import time

import pandas as pd
import pytest

from backend.schema import BANDS, C, Y
from backend.service import artifact
from backend.store import DATA, DB, ROOT, init, tx
from ml.pipeline import Features, demo_data, resample

A = {"X-API-Key": "test-admin"}
D = {"X-API-Key": "test-rover"}
P = "/api/v1"


def get(c, path, **params):
    r = c.get(P + "/" + path, params=params)
    assert r.status_code == 200, r.text
    return r.json()


def post(c, path, data=None, h=A, **params):
    r = c.post(P + "/" + path, json=data, params=params, headers=h)
    assert r.status_code in (200, 201), r.text
    return r.json()


def payload():
    return json.loads((ROOT / "firmware/example.json").read_text())


def learn_batch(c):
    # Isolate the fixed-seed shifted population from pre-seeded observations.
    assert c.delete(P + "/simulation/reset?confirm=true", headers=A).is_success
    post(c, "simulation/generate", dict(count=400, seed=778, stress=0.68))
    r = post(c, "threshold/optimize")
    assert r["status"] == "proposed"
    return r["threshold_id"]


def test_TS01_execution(client):
    """Backend starts and all project modules compile."""
    import compileall

    for name in ["backend", "frontend", "ml", "scripts"]:
        assert compileall.compile_dir(ROOT / name, quiet=1)
    assert get(client, "health")["status"] == "ok"


def test_TS02_calibrate_features(client):
    """Known references yield exact reflectance; SNV is finite on constant inputs."""
    b = payload()
    c = dict(
        calibration_id="CAL",
        sensor_id=b["sensor_id"],
        sensor_gain=16,
        integration_time_ms=100,
        dark_reference=dict.fromkeys(BANDS, 10),
        white_reference=dict.fromkeys(BANDS, 1010),
    )
    post(client, "calibrations", c)
    b["calibration_id"] = "CAL"
    post(client, "samples", b, D)
    row = get(client, "samples/" + b["sample_id"])
    assert row["calibrated"]["410"] == 0.11 and row["spectral_data"]["410"] == 120
    assert Features().transform([[0.2] * 17]).shape == (1, 20)


def test_TS03_evaluation(client):
    """Three models have genuine grouped CV, test curves and disjoint held-out plants."""
    ms = get(client, "models")
    assert {x["model_name"] for x in ms} == {"Random Forest", "SVM", "XGBoost"}
    for m in ms:
        a = artifact(m["model_path"])
        df = demo_data()
        assert set(df.iloc[a["learning_indices"]].plant_id).isdisjoint(a["excluded"])
        assert len(m["metrics"]["group_cv_f1"]) == 3 and 0 <= m["metrics"]["auc"] <= 1


def test_TS04_heartbeat(client):
    """Authenticated heartbeat connects; stale heartbeat disconnects."""
    post(
        client,
        "rover/heartbeat",
        dict(
            rover_id="R1",
            firmware_version="test",
            sensor_status="ready",
            gps_status="no fix",
        ),
        D,
    )
    assert get(client, "rover/status")["connected"]
    with tx(True) as c:
        c.execute("update rover_status set last_seen='2020-01-01T00:00:00+00:00'")
    assert not get(client, "rover/status")["connected"]


def test_TS05_motor_contract(client):
    """Documented pin map and stop timeout retained; API exposes no motion route."""
    m = json.loads((ROOT / "firmware/motor_contract.json").read_text())
    assert (
        list(m["pins"].values()) == [25, 26, 27, 14]
        and m["command_timeout_ms"] == 700
        and not m["enabled"]
    )
    assert not any("/motor" in p for p in client.get("/openapi.json").json()["paths"])


@pytest.mark.skip(reason="Physical L298N, motor, battery and rover unavailable")
def test_TS06_motor_driver():
    pass


def test_TS07_sensor_contract(client):
    """Receiver retains 18 channels; uncalibrated counts are unclassified."""
    b = payload()
    r = post(client, "samples", b, D)
    assert r["prediction"] is None
    assert len(get(client, "samples/" + b["sample_id"])["spectral_data"]) == 18


def test_TS08_prediction(client):
    """Inference uses continuous probability and stored threshold for classification."""
    r = get(client, "samples/latest")
    b = payload() | dict(
        spectral_data=r["spectral_data"],
        measurement_type="reflectance",
        data_source="simulation",
    )
    p = post(client, "predict", b)["prediction"]
    assert p["classification"] == (Y if p["stress_score"] >= p["threshold_used"] else C)


def test_TS09_mapping(client):
    """GeoJSON uses longitude first and preserves source and zone."""
    pts = get(client, "map/points")
    geo = get(client, "map/geojson")
    assert len(geo["features"]) == len(pts) > 0
    for f, r in zip(geo["features"], pts):
        assert (
            f["geometry"]["coordinates"] == [r["longitude"], r["latitude"]]
            and f["properties"]["zone_id"] == r["zone_id"]
        )
    assert sum(r["samples"] for r in get(client, "map/zones")) == 64


def test_TS10_verify(client):
    """Independently supplied verification is retained with human attribution."""
    b = payload()
    post(client, "samples", b, D)
    post(
        client,
        "samples/" + b["sample_id"] + "/verify",
        dict(
            verified_condition=Y,
            verification_method="water treatment log",
            verified_by="Agronomist",
        ),
    )
    assert (
        get(client, "verified", source="live_rover")[0]["verified_by"] == "Agronomist"
    )


def test_TS11_optimize(client):
    """Candidate sweep evaluates actual historical labels and leaves threshold unchanged."""
    tid = learn_batch(client)
    r = get(client, "threshold/metrics")
    assert (
        r["threshold_id"] == tid
        and len(r["curve"]) == 91
        and get(client, "threshold/current")["threshold"] == 0.5
    )


def test_TS12_validation(client):
    """Independent holdout rejects seed-data proposal that trades away precision."""
    r = post(client, "threshold/optimize")
    v = post(client, "threshold/validate", threshold_id=r["threshold_id"], apply=True)
    assert (
        v["status"] == "rejected"
        and get(client, "threshold/current")["threshold"] == 0.5
    )


def test_TS13_insufficient(client):
    """Unlabelled or insufficient examples cannot change the decision threshold."""
    r = post(client, "threshold/optimize", source="live_rover")
    assert (
        r["status"] == "rejected"
        and get(client, "threshold/current", source="live_rover")["threshold"] == 0.5
    )


def approved(c):
    tid = learn_batch(c)
    v = post(c, "threshold/validate", threshold_id=tid)
    assert v["status"] == "validated", v
    assert (
        post(c, "threshold/validate", threshold_id=tid, apply=True)["status"]
        == "approved"
    )
    return tid


def test_TS14_persistence(client):
    """Independent process reads persisted approval; new prediction records its version."""
    tid = approved(client)
    cmd = "from backend.service import *\nwith tx() as c: print(current(c,'simulation',model(c,'simulation'))[1])"
    assert (
        subprocess.check_output(
            [sys.executable, "-c", cmd], cwd=ROOT, text=True
        ).strip()
        == tid
    )
    post(client, "simulation/generate", {"count": 1})
    assert get(client, "predictions/latest")["threshold_version"] == tid


def test_TS15_auth(client):
    """Device and administrator credentials are independently enforced."""
    assert client.post(P + "/samples", json=payload()).status_code == 401
    assert (
        client.post(P + "/simulation/generate", json={}, headers=D).status_code == 401
    )


def test_TS16_duplicates(client):
    b = payload()
    post(client, "samples", b, D)
    assert client.post(P + "/samples", json=b, headers=D).status_code == 409


def test_TS17_missing_gps(client):
    b = payload() | dict(latitude=11, longitude=73)
    post(client, "samples", b, D)
    assert get(client, "samples/latest", source="live_rover")[
        "latitude"
    ] is None and not get(client, "map/points", source="live_rover")


def test_TS18_backup(client, tmp_path):
    """Backup consistently includes the store and model artifacts."""
    dest = tmp_path / "backup"
    subprocess.run(
        [sys.executable, "scripts/manage.py", "backup", str(dest)],
        check=True,
        cwd=ROOT,
        timeout=30,
    )
    with sqlite3.connect(dest / DB.name) as c:
        assert c.execute("select count(*) from samples").fetchone()[0] == 64
    assert len(list((dest / "artifacts").glob("*.joblib"))) >= 3


def test_TS19_dashboard(client):
    before = get(client, "dashboard/overview")
    post(client, "simulation/generate", dict(count=5, field_id="South"))
    assert get(client, "dashboard/overview")["samples"] == before["samples"] + 5
    assert get(client, "dashboard/trends", field="South")[0]["samples"] == 5


def test_TS20_exports(client):
    for kind in ["samples", "predictions", "threshold-history"]:
        r = client.get(P + "/export/" + kind)
        assert r.status_code == 200 and "text/csv" in r.headers["content-type"]
    assert len(pd.read_csv(io.BytesIO(client.get(P + "/export/samples").content))) == 64
    assert (
        get(client, "export/project-report")["summary"]["samples"] == 64
        and get(client, "export/geojson")["features"]
    )


def test_TS21_timer(client):
    post(client, "simulation/start", dict(count=1, interval=0.5))
    time.sleep(1.1)
    post(client, "simulation/stop")
    n = get(client, "dashboard/overview")["samples"]
    time.sleep(0.6)
    assert n > 64 and n == get(client, "dashboard/overview")["samples"]


def test_TS22_reset_separation(client):
    post(client, "samples", payload(), D)
    assert client.delete(P + "/simulation/reset", headers=A).status_code == 400
    assert (
        client.delete(P + "/simulation/reset?confirm=true", headers=A).status_code
        == 200
    )
    assert (
        get(client, "dashboard/overview")["samples"] == 0
        and get(client, "dashboard/overview", source="live_rover")["samples"] == 1
    )


def test_TS23_import_export(client, tmp_path):
    m = get(client, "models")[0]
    file = tmp_path / "bundle.joblib"
    file.write_bytes(
        client.get(P + "/models/" + m["model_id"] + "/export", headers=A).content
    )
    subprocess.run(
        [sys.executable, "scripts/manage.py", "import-model", str(file)],
        check=True,
        cwd=ROOT,
    )
    assert len(get(client, "models")) == 4


def test_TS24_rollback(client):
    tid = approved(client)
    post(client, "simulation/generate", {"count": 1})
    r = get(client, "predictions/latest")
    post(client, "threshold/rollback")
    assert get(client, "threshold/current")["threshold"] == 0.5
    assert get(client, "predictions/" + r["prediction_id"])["threshold_version"] == tid


def test_TS25_compatibility(client):
    with pytest.raises(ValueError):
        Features().transform([[1] * 18])
    m = get(client, "models")[0]
    assert (
        client.post(
            P + "/models/activate",
            params=dict(model_id=m["model_id"], validate_live=True),
            headers=A,
        ).status_code
        == 422
    )
    assert m["feature_order"] == BANDS[:-1]


def test_TS26_invalid_calibration(client):
    common = dict(
        calibration_id="BAD",
        sensor_id="AS",
        sensor_gain=16,
        integration_time_ms=100,
        dark_reference=dict.fromkeys(BANDS, 5),
        white_reference=dict.fromkeys(BANDS, 5),
    )
    assert client.post(P + "/calibrations", json=common, headers=A).status_code == 422
    assert (
        client.post(
            P + "/samples", json=payload() | {"calibration_id": "missing"}, headers=D
        ).status_code
        == 404
    )


def test_TS27_invalid_requests(client):
    assert client.get(P + "/samples/unknown").status_code == 404
    for bad in [
        dict(latitude=91),
        dict(timestamp="yesterday"),
        dict(spectral_data={"410": 1}),
        dict(spectral_data=dict.fromkeys(BANDS, 65535)),
    ]:
        assert (
            client.post(P + "/samples", json=payload() | bad, headers=D).status_code
            == 422
        )


def test_TS28_csv(client):
    small = demo_data(90)
    assert (
        client.post(
            P + "/datasets/upload",
            files={"file": ("bad.csv", "label,410\n0,0.2")},
            headers=A,
        ).status_code
        == 422
    )
    small = small.drop(columns="940")
    r = client.post(
        P + "/datasets/upload",
        files={"file": ("labelled.csv", small.to_csv(index=False))},
        headers=A,
    )
    assert r.status_code == 200, r.text
    did = r.json()["id"]
    ids = post(client, "models/train", {"dataset_id": did})["model_ids"]
    post(client, "models/activate", model_id=ids[0])
    assert post(client, "datasets/" + did + "/predict")["stored"] == 90
    assert post(client, "datasets/" + did + "/predict")["already_present"] == 90
    assert 0 < get(client, "threshold/current", source="dataset")["eligible"] < 90
    s = get(client, "samples/latest", source="dataset")
    assert "940" not in s["spectral_data"]
    assert (
        get(client, "dashboard/spectral-analysis", source="dataset")[0]["mean"][-1]
        is None
    )


def test_TS29_disconnected_ui():
    from streamlit.testing.v1 import AppTest

    a = AppTest.from_file(str(ROOT / "frontend/app.py"), default_timeout=30)
    a.session_state["api_url"] = "http://127.0.0.1:1"
    a.run()
    assert not a.exception and any("Backend unavailable" in e.value for e in a.error)


def test_TS30_end_to_end(client, record_property):
    start = time.perf_counter()
    out = post(client, "simulation/generate", dict(count=100, seed=7))
    elapsed = time.perf_counter() - start
    record_property("batch_seconds", round(elapsed, 4))
    record_property("stored", out["stored"])
    assert out["stored"] == 100
    single = time.perf_counter()
    post(client, "simulation/generate", dict(count=1))
    record_property(
        "single_response_ms", round((time.perf_counter() - single) * 1000, 3)
    )
    latest = get(client, "predictions/latest")
    assert (
        latest["classification"] in (C, Y)
        and latest["processing_time_ms"] >= 0
        and get(client, "dashboard/overview")["samples"] == 165
    )
    for k in (
        "system/status",
        "system/config",
        "datasets",
        "threshold/metrics",
        "simulation/status",
        "dashboard/spectral-analysis",
        "dashboard/zone-summary",
        "models/metrics",
        "explain/" + latest["sample_id"],
    ):
        get(client, k)


def test_fault_injection(client):
    for attr, keyname in [
        ("missing", "invalid"),
        ("invalid", "invalid"),
        ("disconnect", "disconnected"),
    ]:
        r = post(client, "simulation/generate", dict(count=3, **{attr: 1}))
        assert r[keyname] == 3 and r["stored"] == 0


def test_periodic_learning(client):
    cfg = get(client, "threshold/current")["configuration"]
    post(client, "threshold/config", cfg | {"automatic": True, "interval": 30})
    time.sleep(1)
    assert get(client, "threshold/history")[0]["update_status"] in (
        "rejected",
        "approved",
    )


def test_resampling_and_missing(client):
    df = demo_data(40).drop(columns="940")
    df = df.rename(columns={"535": "533nm", "705": "706nm"})
    d = resample(df, "plant_id", "label")
    assert list(d.columns[:17]) == BANDS[:-1]
    df.loc[0, "533nm"] = None
    with pytest.raises(ValueError):
        resample(df, "plant_id", "label")


def test_live_validation_and_source_separation(client):
    """A field-validated dataset model accepts calibrated live data; label entry is independent."""
    data = demo_data(100)
    r = client.post(
        P + "/datasets/upload",
        headers=A,
        files={"file": ("test.csv", data.to_csv(index=False))},
    )
    ids = post(client, "models/train", {"dataset_id": r.json()["id"]})["model_ids"]
    post(client, "models/activate", model_id=ids[2], validate_live=True)
    b = payload()
    b.update(
        spectral_data=data.iloc[0][BANDS].to_dict(),
        measurement_type="reflectance",
        gps_fix=True,
        latitude=13,
        longitude=77,
    )
    result = post(client, "samples", b, D)
    assert result["prediction"]["model_version"] == ids[2]
    assert get(client, "threshold/current", source="live_rover")["eligible"] == 0
    explain = get(client, "explain/" + b["sample_id"])
    assert explain["contributions"]
    assert get(client, "map/geojson", source="live_rover")["features"][0]["geometry"][
        "coordinates"
    ] == [77, 13]


def test_concurrent_duplicate(client):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(2) as pool:
        responses = list(
            pool.map(
                lambda _: (
                    client.post(P + "/samples", json=payload(), headers=D).status_code
                ),
                range(2),
            )
        )
    assert sorted(responses) == [201, 409]


def test_filter_pagination(client):
    a = get(client, "samples", limit=4)
    b = get(client, "samples", limit=4, offset=4)
    assert set(r["sample_id"] for r in a).isdisjoint(r["sample_id"] for r in b)
    assert not get(client, "samples", start="2099-01-01") and not get(
        client, "samples", field="no such field"
    )


def test_migration_preserves_records(client):
    with tx(True) as c:
        c.execute("alter table samples drop column sensor_id")
        c.execute("pragma user_version=1")
    init()
    assert get(client, "dashboard/overview")["samples"] == 64 and list(
        DATA.glob("pre-v2-*.db")
    )


def test_unlabelled_csv_geolocation(client):
    """Unlabelled CSV can be scored by a dataset model without generating truth."""
    df = demo_data(80)
    did = client.post(
        P + "/datasets/upload",
        headers=A,
        files={"file": ("training.csv", df.to_csv(index=False))},
    ).json()["id"]
    post(client, "models/train", {"dataset_id": did})
    unlabelled = df.iloc[:3].drop(columns=["label", "940"]).copy()
    unlabelled["gps_fix"] = True
    unlabelled["latitude"] = 13.01
    unlabelled["longitude"] = 77.01
    unlabelled["field_id"] = "South"
    unlabelled["zone_id"] = "Experimental"
    r = client.post(
        P + "/datasets/upload",
        headers=A,
        files={"file": ("unknown.csv", unlabelled.to_csv(index=False))},
        data={"label": ""},
    )
    assert r.status_code == 200, r.text
    assert post(client, "datasets/" + r.json()["id"] + "/predict")["stored"] == 3
    assert get(client, "threshold/current", source="dataset")["verified"] == 0
    assert len(get(client, "map/points", source="dataset", field="South")) == 3


def test_offline_swagger(client):
    r = client.get("/docs")
    assert r.status_code == 200 and "/swagger-assets/swagger-ui-bundle.js" in r.text
    assert client.get("/swagger-assets/swagger-ui-bundle.js").status_code == 200
