import json
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import joblib
import numpy as np
from fastapi import HTTPException

from backend.schema import BANDS, C, Learn, Sample, Sim, Train, Y
from backend.store import ART, DATA, dump, init, log, now, tx, uid
from ml.pipeline import demo_data, synthetic, train_models


def one(c, sql, args=(), message="Record unavailable"):
    v = c.execute(sql, args).fetchone()
    if v is None:
        raise HTTPException(404, message)
    return dict(v)


def config(c, source):
    r = c.execute(
        "select value from settings where name=?", ("learn:" + source,)
    ).fetchone()
    return Learn.model_validate_json(r[0]) if r else Learn()


def model(c, source):
    family = "simulation" if source == "simulation" else "dataset"
    r = c.execute(
        "select * from models where dataset_source=? and active_status=1", (family,)
    ).fetchone()
    return dict(r) if r and (source != "live_rover" or r["live_validated"]) else None


def current(c, source, m):
    version = m["model_version"] if m else ""
    r = c.execute(
        "select approved_threshold,threshold_id from threshold_history where model_version=? and data_source=? and update_status in ('approved','rollback','baseline') order by rowid desc limit 1",
        (version, source),
    ).fetchone()
    return (r[0], r[1]) if r else (config(c, source).initial, "initial")


@lru_cache(maxsize=16)
def artifact(name):
    path = ART / name
    if path.resolve().parent != ART.resolve():
        raise ValueError("Untrusted artifact path")
    a = joblib.load(path)
    if a["feature_order"] != BANDS[:-1] or a["unit"] != "reflectance":
        raise ValueError("Incompatible artifact")
    return a


def register(c, df, cfg, source, grouped=True):
    ids = []
    for name, pipe, metrics, learn, excluded in train_models(df, cfg):
        mid = uid()
        file = mid + ".joblib"
        bundle = dict(
            pipeline=pipe,
            feature_order=BANDS[:-1],
            unit="reflectance",
            excluded=excluded,
            learning_indices=learn.tolist(),
            dataset_id=cfg.dataset_id,
            metrics=metrics,
            name=name,
            source=source,
            grouped=grouped,
            configuration=cfg.model_dump(),
        )
        joblib.dump(bundle, ART / file, compress=3)
        c.execute(
            "insert into models values(?,?,?,?,?,?,?,?,?,?,?)",
            (
                mid,
                name,
                mid,
                file,
                dump(BANDS[:-1]),
                source,
                now(),
                dump(metrics),
                dump(cfg.model_dump() | {"grouped": grouped}),
                0,
                0,
            ),
        )
        ids.append(mid)
    if not model(c, source):
        c.execute("update models set active_status=1 where model_id=?", (ids[1],))
    return ids


def calibration(c, s):
    if not s.calibration_id:
        return s.spectral_data if s.measurement_type == "reflectance" else None
    if s.measurement_type != "raw_counts":
        raise ValueError("Calibration reference is for raw counts")
    r = one(
        c,
        "select * from calibration_records where calibration_id=?",
        (s.calibration_id,),
        "Unknown calibration",
    )
    if (r["sensor_id"], r["sensor_gain"], r["integration_time"]) != (
        s.sensor_id,
        s.sensor_gain,
        s.integration_time_ms,
    ):
        raise ValueError("Incompatible calibration settings")
    d, w = json.loads(r["dark_reference"]), json.loads(r["white_reference"])
    vals = {k: (v - d[k]) / (w[k] - d[k]) for k, v in s.spectral_data.items()}
    if any(not 0 <= v <= 1 for v in vals.values()):
        raise ValueError("Sample outside calibration references")
    return vals


def score(m, values):
    a = artifact(m["model_path"])
    return float(
        a["pipeline"].predict_proba([[values[k] for k in a["feature_order"]]])[0, 1]
    )


def predict(c, s, vals):
    m = model(c, s.data_source)
    if not m or vals is None:
        return None
    start = time.perf_counter()
    v = score(m, vals)
    t, tv = current(c, s.data_source, m)
    return dict(
        prediction_id=uid(),
        sample_id=s.sample_id,
        model_id=m["model_id"],
        model_version=m["model_version"],
        stress_score=v,
        classification=Y if v >= t else C,
        threshold_used=t,
        threshold_version=tv,
        processing_time_ms=(time.perf_counter() - start) * 1000,
        created_at=now(),
    )


def ingest(c, s, truth=None):
    if c.execute("select 1 from samples where sample_id=?", (s.sample_id,)).fetchone():
        raise HTTPException(409, "Duplicate sample ID")
    vals = calibration(c, s)
    p = predict(c, s, vals)
    c.execute(
        "insert or ignore into plants values(?,?,'Tomato',?,?,?)",
        (s.data_source, s.plant_id, s.field_id, s.zone_id, now()),
    )
    status = (
        "classified"
        if p
        else ("awaiting calibration" if vals is None else "awaiting validated model")
    )
    c.execute(
        "insert into samples values(" + ",".join("?" * 20) + ")",
        (
            s.sample_id,
            s.plant_id,
            s.rover_id,
            s.timestamp.isoformat(),
            s.field_id,
            s.zone_id,
            s.latitude,
            s.longitude,
            s.gps_fix,
            dump(s.spectral_data),
            dump(vals) if vals else None,
            s.measurement_type,
            s.sensor_gain,
            s.integration_time_ms,
            s.averaged_readings,
            s.calibration_id,
            s.data_source,
            status,
            now(),
            s.sensor_id,
        ),
    )
    if p:
        c.execute(
            "insert into predictions values(" + ",".join("?" * 10) + ")",
            tuple(p.values()),
        )
    if truth is not None:
        c.execute(
            "insert into verified_outcomes values(?,?,?,?,?,?,?,?)",
            (
                uid(),
                s.sample_id,
                s.plant_id,
                Y if truth else C,
                "simulation generator",
                "simulator",
                now(),
                "Latent synthetic condition",
            ),
        )
    return dict(sample_id=s.sample_id, status=status, prediction=p)


def generate(c, cfg, seed=None, historical=False):
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    prefix = uid()[:12]
    ok = bad = lost = 0
    for i in range(cfg.count):
        sick = rng.random() < cfg.stress
        x, y = rng.random(2)
        fix = rng.random() >= cfg.gps_failure
        values = dict(zip(BANDS, synthetic(rng, sick, cfg.noise)))
        if rng.random() < cfg.disconnect:
            lost += 1
            continue
        if rng.random() < cfg.invalid:
            values["410"] = -1
        if rng.random() < cfg.missing:
            del values["435"]
        try:
            stamp = datetime.now(timezone.utc)
            if historical:
                stamp -= timedelta(hours=(cfg.count - 1 - i) * 2.5)
            s = Sample(
                sample_id=f"SIM-{prefix}-{i:04}",
                plant_id=f"P-{prefix}-{i:04}",
                timestamp=stamp,
                rover_id="Simulation",
                field_id=cfg.field_id,
                zone_id=f"Zone {int(x * cfg.zones) + 1}",
                latitude=13.13 + y * cfg.height_m / 111320,
                longitude=77.587 + x * cfg.width_m / 108425,
                gps_fix=fix,
                measurement_type="reflectance",
                spectral_data=values,
                data_source="simulation",
            )
            ingest(c, s, sick)
            ok += 1
        except ValueError:
            bad += 1
    log(c, "simulation", f"Stored {ok}, invalid {bad}, disconnected {lost}")
    return dict(stored=ok, invalid=bad, disconnected=lost)


def bootstrap():
    init()
    with tx(True) as c:
        if not c.execute("select count(*) from models").fetchone()[0]:
            df = demo_data()
            df.to_csv(DATA / "synthetic_training.csv", index=False)
            register(c, df, Train(dataset_id="synthetic_training"), "simulation")
            generate(c, Sim(count=64, seed=111), historical=True)
        c.execute(
            "update simulation_sessions set status='interrupted',stopped_at=? where status='running'",
            (now(),),
        )
