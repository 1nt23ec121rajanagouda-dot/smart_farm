import io
import json
import os
import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.jobs import worker
from backend.learning import eligible, optimize, record, rollback, validate
from backend.queries import csv_bytes, filters, geo, samples, stats, unpack
from backend.schema import (
    BANDS,
    C,
    Cal,
    Heart,
    Learn,
    Sample,
    Sim,
    Source,
    Train,
    Verify,
    W,
    Y,
)
from backend.security import admin, device, key
from backend.service import (
    artifact,
    bootstrap,
    calibration,
    config,
    current,
    generate,
    ingest,
    model,
    one,
    predict,
    register,
)
from backend.store import ART, DATA, ROOT, dump, log, now, rows, tx, uid
from ml.pipeline import resample


@asynccontextmanager
async def lifespan(app):
    bootstrap()
    key("ADMIN")
    key("ROVER")
    worker.start()
    try:
        yield
    finally:
        worker.stop()


app = FastAPI(
    title="Smart Farm Intelligence", version="1.0", lifespan=lifespan, docs_url=None
)
app.mount(
    "/map-assets",
    StaticFiles(directory=ROOT / "frontend/static/map"),
    name="map-assets",
)
app.mount(
    "/swagger-assets",
    StaticFiles(directory=ROOT / "frontend/static/swagger"),
    name="swagger-assets",
)


@app.get("/docs", include_in_schema=False)
def swagger():
    return get_swagger_ui_html(
        openapi_url="/openapi.json",
        title="Smart Farm Intelligence API",
        swagger_js_url="/swagger-assets/swagger-ui-bundle.js",
        swagger_css_url="/swagger-assets/swagger-ui.css",
        swagger_favicon_url="/swagger-assets/favicon-32x32.png",
    )


app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "FARM_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501"
    ).split(","),
    allow_methods=["GET", "POST", "DELETE", "PUT"],
    allow_headers=["X-API-Key", "Content-Type"],
)
r = APIRouter(prefix="/api/v1")
ADMIN = [Depends(admin)]
DEVICE = [Depends(device)]


@app.exception_handler(ValueError)
async def invalid(req, exc):
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.exception_handler(sqlite3.IntegrityError)
async def conflict(req, exc):
    return JSONResponse(
        {"detail": "Conflicting identifier or relationship"}, status_code=409
    )


@app.middleware("http")
async def audit(req, call_next):
    start = time.perf_counter()
    response = await call_next(req)
    ms = (time.perf_counter() - start) * 1000
    response.headers["Server-Timing"] = f"app;dur={ms:.2f}"
    if response.status_code >= 400:
        with tx(True) as c:
            log(
                c,
                "http",
                f"{req.method} {req.url.path} {response.status_code}",
                "WARNING",
            )
    return response


@r.get("/health")
def health():
    with tx() as c:
        return {"status": "ok", "database": c.execute("select 1").fetchone()[0]}


@r.get("/system/config")
def configuration():
    return dict(
        channels=W,
        model_channels=W[:-1],
        gps_timeout_seconds=30,
        raw_saturation=65535,
        max_csv_bytes=8_000_000,
    )


@r.get("/system/status")
def system():
    return dict(health=health(), rover=rover_status(), simulation=simstatus())


@r.get("/logs", dependencies=ADMIN)
def logs():
    with tx() as c:
        return rows(c, "select * from application_logs order by log_id desc limit 100")


@r.post("/calibrations", dependencies=ADMIN)
def calibration_add(b: Cal):
    with tx(True) as c:
        c.execute(
            "insert into calibration_records values(?,?,?,?,?,?,?)",
            (
                b.calibration_id,
                b.sensor_id,
                dump(b.dark_reference),
                dump(b.white_reference),
                b.sensor_gain,
                b.integration_time_ms,
                now(),
            ),
        )
    return {"calibration_id": b.calibration_id}


@r.post("/samples", dependencies=DEVICE, status_code=201)
def add(b: Sample):
    if b.data_source != "live_rover":
        raise HTTPException(422, "Device endpoint accepts live_rover only")
    with tx(True) as c:
        return ingest(c, b)


@r.post("/predict", dependencies=ADMIN)
def inference(b: Sample):
    with tx() as c:
        return {"prediction": predict(c, b, calibration(c, b))}


@r.get("/samples")
@r.get("/predictions")
def listing(
    request: Request,
    f=Depends(filters),
    limit: int = Query(100, ge=1, le=2000),
    offset: int = Query(0, ge=0),
):
    clause = (
        "and p.prediction_id is not null "
        if request.url.path.endswith("/predictions")
        else ""
    )
    with tx() as c:
        return samples(
            c,
            f,
            clause + "order by s.timestamp desc,s.sample_id limit ? offset ?",
            (limit, offset),
        )


@r.get("/samples/latest")
@r.get("/predictions/latest")
def latest(request: Request, f=Depends(filters)):
    found = listing(request, f, 1, 0)
    if not found:
        raise HTTPException(404, "No records in this selection")
    return found[0]


@r.get("/samples/{sample_id}")
def detail(sample_id: str):
    with tx() as c:
        a = samples(c, (" where s.sample_id=?", [sample_id]))
        if not a:
            raise HTTPException(404, "Unknown sample")
        return a[0]


@r.get("/predictions/{prediction_id}")
def pred_detail(prediction_id: str):
    with tx() as c:
        return one(
            c, "select * from predictions where prediction_id=?", (prediction_id,)
        )


@r.post("/samples/{sample_id}/verify", dependencies=ADMIN)
def verify(sample_id: str, b: Verify):
    with tx(True) as c:
        s = one(c, "select * from samples where sample_id=?", (sample_id,))
        c.execute(
            "insert into verified_outcomes values(?,?,?,?,?,?,?,?)",
            (
                uid(),
                sample_id,
                s["plant_id"],
                b.verified_condition,
                b.verification_method,
                b.verified_by,
                now(),
                b.notes,
            ),
        )
    return {"verified": True}


@r.get("/dashboard/overview")
def overview(f=Depends(filters)):
    with tx() as c:
        m = model(c, f[1][0])
        t, v = current(c, f[1][0], m)
        from backend.queries import JOIN

        plant_counts = rows(
            c,
            "select classification,count(*) as n from (select p.classification,row_number() over(partition by s.plant_id order by s.timestamp desc,s.sample_id desc) rank "
            + JOIN
            + f[0]
            + ") where rank=1 group by classification",
            f[1],
        )
        by_class = {x["classification"]: x["n"] for x in plant_counts}
        return stats(c, f)[0] | dict(
            control_plants=by_class.get(C, 0),
            water_deficit_plants=by_class.get(Y, 0),
            threshold=t,
            threshold_version=v,
            model=m["model_name"] if m else None,
        )


@r.get("/dashboard/trends")
def trends(f=Depends(filters)):
    with tx() as c:
        return stats(c, f, "substr(s.timestamp,1,10)")


@r.get("/map/zones")
@r.get("/dashboard/zone-summary")
def zones(f=Depends(filters)):
    with tx() as c:
        return stats(c, f, "s.field_id || ' / ' || s.zone_id")


@r.get("/dashboard/spectral-analysis")
def spectra(f=Depends(filters)):
    with tx() as c:
        data = samples(c, f)
    groups = {}
    for s in data:
        k = (s["measurement_type"], s["classification"] or "Unclassified")
        groups.setdefault(k, []).append(
            [s["spectral_data"].get(b, np.nan) for b in BANDS]
        )
    return [
        dict(
            unit=u,
            classification=l,
            mean=pd.DataFrame(v)
            .mean()
            .astype(object)
            .where(lambda x: x.notna(), None)
            .tolist(),
        )
        for (u, l), v in groups.items()
    ]


@r.get("/map/points")
def points(f=Depends(filters)):
    with tx() as c:
        return samples(c, f, "and s.gps_fix=1 order by s.timestamp")


@r.get("/map/geojson")
@r.get("/export/geojson")
def geojson(f=Depends(filters)):
    return geo(points(f))


@r.post("/threshold/config", dependencies=ADMIN)
def configure_threshold(b: Learn, source: Source = "simulation"):
    with tx(True) as c:
        if (
            b.initial != config(c, source).initial
            and c.execute(
                "select 1 from predictions p join samples s using(sample_id) where data_source=? limit 1",
                (source,),
            ).fetchone()
        ):
            raise HTTPException(409, "Initial threshold locked after first prediction")
        c.execute(
            "insert or replace into settings values(?,?)",
            ("learn:" + source, b.model_dump_json()),
        )
    return b


@r.get("/threshold/current")
def threshold(source: Source = "simulation"):
    with tx() as c:
        m = model(c, source)
        t, v = current(c, source, m)
        count = c.execute(
            "select count(*) from verified_outcomes join samples using(sample_id) where data_source=?",
            (source,),
        ).fetchone()[0]
        return dict(
            threshold=t,
            version=v,
            model_version=m["model_version"] if m else None,
            configuration=config(c, source).model_dump(),
            verified=count,
            eligible=len(eligible(c, source, m)),
        )


@r.get("/threshold/history")
def history(source: Source = "simulation"):
    with tx() as c:
        return [
            unpack(r)
            for r in rows(
                c,
                "select * from threshold_history where data_source=? order by rowid desc",
                (source,),
            )
        ]


@r.get("/threshold/metrics")
def learn_metrics(source: Source = "simulation"):
    return (history(source) or [{}])[0]


@r.post("/threshold/optimize", dependencies=ADMIN)
def propose(source: Source = "simulation"):
    with tx(True) as c:
        return optimize(c, source)


@r.post("/threshold/validate", dependencies=ADMIN)
def check_candidate(
    threshold_id: str, source: Source = "simulation", apply: bool = False
):
    with tx(True) as c:
        return validate(c, source, threshold_id, apply)


@r.post("/threshold/rollback", dependencies=ADMIN)
def restore(source: Source = "simulation"):
    with tx(True) as c:
        return rollback(c, source)


@r.post("/simulation/generate", dependencies=ADMIN)
def sim(b: Sim):
    with tx(True) as c:
        return generate(c, b)


@r.get("/simulation/status")
def simstatus():
    with tx() as c:
        s = c.execute(
            "select * from simulation_sessions order by rowid desc limit 1"
        ).fetchone()
        return unpack(dict(s)) if s else {"status": "stopped"}


@r.post("/simulation/start", dependencies=ADMIN)
def simstart(b: Sim):
    with tx(True) as c:
        if c.execute(
            "select 1 from simulation_sessions where status='running'"
        ).fetchone():
            raise HTTPException(409, "Simulation already running")
        c.execute(
            "insert into simulation_sessions values(?,?,?,?,null,'running')",
            (uid(), b.seed, b.model_dump_json(), now()),
        )
    return simstatus()


@r.post("/simulation/stop", dependencies=ADMIN)
def simstop():
    with tx(True) as c:
        c.execute(
            "update simulation_sessions set status='stopped',stopped_at=? where status='running'",
            (now(),),
        )
    return simstatus()


@r.delete("/simulation/reset", dependencies=ADMIN)
def reset(confirm: bool = False):
    if not confirm:
        raise HTTPException(400, "Explicit confirmation required")
    with tx(True) as c:
        c.execute(
            "update simulation_sessions set status='stopped', stopped_at=? where status='running'",
            (now(),),
        )
        for table in ("samples", "plants", "threshold_history"):
            c.execute(f"delete from {table} where data_source='simulation'")
        log(c, "simulation", "Confirmed simulation reset")
    return {"reset": "simulation"}


@r.post("/datasets/upload", dependencies=ADMIN)
async def upload(
    request: Request,
    file: UploadFile = File(),
    plant: str = Form("plant_id"),
    label: str = Form("label"),
):
    data = await file.read(8_000_001)
    if len(data) > 8_000_000:
        raise HTTPException(413, "8 MB CSV limit")
    try:
        df = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig", dtype=str)
    except Exception as e:
        raise ValueError("Invalid UTF-8 CSV") from e
    # Preserve an intentionally blank mapping (FastAPI otherwise substitutes the form default).
    form = await request.form()
    plant = str(form.get("plant", plant))
    label = str(form.get("label", label))
    processed = resample(df, plant, label)
    did = uid()
    desc = dict(
        name=(file.filename or "dataset")[:150],
        rows=len(df),
        grouped=bool(plant),
        plant_column=plant,
        label_column=label,
        missing=int(df.isna().sum().sum()),
        channels=list(processed.columns),
        warning="" if plant else "Plant-level leakage prevention cannot be guaranteed",
    )
    processed.to_csv(DATA / (did + ".csv"), index=False)
    with tx(True) as c:
        c.execute("insert into datasets values(?,?,?)", (did, now(), dump(desc)))
    return desc | {"id": did}


@r.get("/datasets")
def datasets():
    with tx() as c:
        return [
            dict(id=r["id"], **json.loads(r["description"]))
            for r in rows(c, "select * from datasets order by rowid desc")
        ]


@r.post("/models/train", dependencies=ADMIN)
def train(b: Train):
    with tx(True) as c:
        info = one(c, "select description from datasets where id=?", (b.dataset_id,))
        df = pd.read_csv(DATA / (b.dataset_id + ".csv"), dtype={"plant_id": str})
        return {
            "model_ids": register(
                c, df, b, "dataset", json.loads(info["description"])["grouped"]
            )
        }


@r.get("/models")
@r.get("/models/metrics")
def models():
    with tx() as c:
        return [unpack(r) for r in rows(c, "select * from models order by rowid desc")]


@r.post("/models/activate", dependencies=ADMIN)
def activate(model_id: str, validate_live: bool = False):
    with tx(True) as c:
        m = one(c, "select * from models where model_id=?", (model_id,))
        a = artifact(m["model_path"])
        if validate_live and (m["dataset_source"] != "dataset" or not a["grouped"]):
            raise HTTPException(
                422,
                "Live use requires group-evaluated dataset model and operator field validation",
            )
        if not m["active_status"]:
            for src in (
                ["simulation"]
                if m["dataset_source"] == "simulation"
                else ["dataset", "live_rover"]
            ):
                old, base = current(c, src, m)
                record(
                    c,
                    src,
                    m,
                    "baseline",
                    "Model activation requires a fresh learning batch",
                    old,
                    base,
                    approved=config(c, src).initial,
                )
        c.execute(
            "update models set active_status=0 where dataset_source=?",
            (m["dataset_source"],),
        )
        c.execute(
            "update models set active_status=1,live_validated=? where model_id=?",
            (validate_live, model_id),
        )
    return {"active": model_id, "live_validated": validate_live}


@r.get("/models/{model_id}/export", dependencies=ADMIN)
def download_model(model_id: str):
    with tx() as c:
        m = one(c, "select * from models where model_id=?", (model_id,))
    return FileResponse(ART / m["model_path"], filename=m["model_path"])


@r.post("/datasets/{did}/predict", dependencies=ADMIN)
def dataset_predictions(did: str):
    with tx(True) as c:
        one(c, "select * from datasets where id=?", (did,))
        m = model(c, "dataset")
        if not m:
            raise HTTPException(409, "Activate a dataset model first")
        df = pd.read_csv(DATA / (did + ".csv"), dtype={"plant_id": str})
        ids = []
        skipped = 0
        for i, row in df.iterrows():
            sid = f"DS-{did}-{i}"
            if c.execute("select 1 from samples where sample_id=?", (sid,)).fetchone():
                skipped += 1
                continue
            data = {k: float(row[k]) for k in BANDS if k in row and pd.notna(row[k])}
            # Dataset spectra may have 17 channels. Retain measured values only.
            s = Sample(
                sample_id=sid,
                plant_id=str(row.plant_id),
                rover_id="Dataset",
                timestamp=row["timestamp"]
                if pd.notna(row.get("timestamp"))
                else datetime.now(timezone.utc),
                field_id=str(row["field_id"])
                if pd.notna(row.get("field_id"))
                else "Uploaded dataset",
                zone_id=str(row["zone_id"])
                if pd.notna(row.get("zone_id"))
                else "Unassigned",
                gps_fix=row["gps_fix"] if pd.notna(row.get("gps_fix")) else False,
                latitude=row["latitude"] if pd.notna(row.get("latitude")) else None,
                longitude=row["longitude"] if pd.notna(row.get("longitude")) else None,
                measurement_type="reflectance",
                spectral_data=data,
                data_source="dataset",
            )
            ingest(c, s)
            if pd.notna(row.label):
                c.execute(
                    "insert into verified_outcomes values(?,?,?,?,?,?,?,?)",
                    (
                        uid(),
                        sid,
                        s.plant_id,
                        Y if row.label else C,
                        "dataset label",
                        did,
                        now(),
                        "Uploaded reference label",
                    ),
                )
            ids.append(sid)
        return {"stored": len(ids), "already_present": skipped}


@r.post("/rover/heartbeat", dependencies=DEVICE)
def heartbeat(b: Heart):
    with tx(True) as c:
        c.execute(
            "insert or replace into rover_status values(?,?,?,?,?,?,'live_rover')",
            (
                b.rover_id,
                now(),
                b.firmware_version,
                b.sensor_status,
                b.gps_status,
                b.battery_voltage,
            ),
        )
    return {"received": True}


@r.get("/rover/status")
def rover_status():
    with tx() as c:
        rr = rows(c, "select * from rover_status order by last_seen desc")
        last = c.execute(
            "select max(timestamp) from samples where data_source='live_rover'"
        ).fetchone()[0]
    for row in rr:
        row["connected"] = (
            datetime.now(timezone.utc) - datetime.fromisoformat(row["last_seen"])
        ).total_seconds() < 30
    return {
        "connected": any(r["connected"] for r in rr),
        "rovers": rr,
        "last_sample": last,
    }


@r.get("/export/{kind}")
def export(kind: str, f=Depends(filters), format: Literal["csv", "json"] = "csv"):
    if kind == "threshold-history":
        data = history(f[1][0])
    elif kind == "project-report":
        summary = overview(f)
        data = {
            "title": "AI-Driven Smart Farm Monitoring and Crop Stress Prediction Using a Mobile Spectral Sensing Rover",
            "date_range": dict(first=summary["earliest"], last=summary["latest"]),
            "source": f[1][0],
            "summary": summary,
            "zones": zones(f),
            "models": [
                m
                for m in models()
                if m["dataset_source"]
                == ("simulation" if f[1][0] == "simulation" else "dataset")
            ],
            "threshold_changes": history(f[1][0]),
            "observations": "Stress percentage uses classified samples only.",
            "limitations": "Synthetic measurements demonstrate software behavior. Field validation and GPS precision require hardware.",
        }
        return Response(
            json.dumps(data, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=project-report.json"},
        )
    elif kind in ("samples", "predictions"):
        with tx() as c:
            data = samples(
                c, f, "and p.prediction_id is not null" if kind == "predictions" else ""
            )
    else:
        raise HTTPException(404, "Unknown export")
    return Response(
        csv_bytes(data) if format == "csv" else dump(data),
        media_type="text/csv" if format == "csv" else "application/json",
        headers={"Content-Disposition": f"attachment; filename={kind}.{format}"},
    )


@r.get("/verified")
def verified(
    f=Depends(filters),
    limit: int = Query(100, ge=1, le=2000),
    offset: int = Query(0, ge=0),
):
    with tx() as c:
        return samples(
            c,
            f,
            "and v.outcome_id is not null order by s.timestamp desc limit ? offset ?",
            (limit, offset),
        )


@r.get("/explain/{sample_id}")
def explain(sample_id: str):
    s = detail(sample_id)
    if not s["model_version"]:
        raise HTTPException(409, "Sample has no model prediction")
    with tx() as c:
        m = one(c, "select * from models where model_version=?", (s["model_version"],))
    a = artifact(m["model_path"])
    pipe = a["pipeline"]
    x = [[s["calibrated"][k] for k in BANDS[:-1]]]
    if a["name"] == "SVM":
        return {"message": "Tree explanations are unavailable for SVM."}
    if a["name"] == "XGBoost":
        from xgboost import DMatrix

        out = (
            pipe[-1]
            .get_booster()
            .predict(DMatrix(pipe[:-1].transform(x)), pred_contribs=True)[0]
        )
        return {
            "message": "Tree SHAP contributions in log-odds, relative to the model bias.",
            "contributions": dict(zip(a["metrics"]["features"], map(float, out[:-1]))),
        }
    try:
        import shap

        out = np.asarray(
            shap.TreeExplainer(pipe[-1]).shap_values(pipe[:-1].transform(x))
        )
        vals = out[0, :, 1] if out.ndim == 3 else out[0]
        return {
            "message": "Tree SHAP contributions to the positive class.",
            "contributions": dict(zip(a["metrics"]["features"], map(float, vals))),
        }
    except (ImportError, ValueError, TypeError, AttributeError):
        return {
            "message": "Optional SHAP runtime unavailable for this forest. Global tree feature importance is shown above."
        }


app.include_router(r)
