import csv
import io
import json

from backend.schema import Source
from backend.store import dump, rows

JOIN = """from samples s left join predictions p using(sample_id) left join verified_outcomes v using(sample_id)"""


def filters(
    source: Source = "simulation",
    field: str = "",
    zone: str = "",
    classification: str = "",
    start: str = "",
    end: str = "",
    search: str = "",
):
    clauses = ["s.data_source=?"]
    args = [source]
    for col, val in [
        ("s.field_id", field),
        ("s.zone_id", zone),
        ("p.classification", classification),
    ]:
        if val:
            clauses.append(col + "=?")
            args.append(val)
    if start:
        clauses.append("substr(s.timestamp,1,10)>=?")
        args.append(start)
    if end:
        clauses.append("substr(s.timestamp,1,10)<=?")
        args.append(end)
    if search:
        clauses.append("(s.plant_id like ? or s.sample_id like ?)")
        args.extend(["%" + search + "%"] * 2)
    return " where " + " and ".join(clauses), args


def unpack(r):
    for k in (
        "spectral_data",
        "calibrated",
        "configuration",
        "metrics",
        "feature_order",
        "before_metrics",
        "after_metrics",
        "curve",
    ):
        if r.get(k):
            r[k] = json.loads(r[k])
    r.pop("validation_data", None)
    return r


def samples(c, f, extra="", params=()):
    return [
        unpack(r)
        for r in rows(
            c,
            "select s.*,p.prediction_id,p.model_version,p.stress_score,p.classification,p.threshold_used,p.threshold_version,p.processing_time_ms,v.verified_condition,v.verification_method,v.verified_by,v.notes "
            + JOIN
            + f[0]
            + " "
            + extra,
            (*f[1], *params),
        )
    ]


def stats(c, f, group=""):
    select = (group + " as bucket,") if group else ""
    sql = f"""select {select} count(*) samples,count(distinct s.plant_id) plants,
    count(case when p.classification='Control' then 1 end) control,
    count(case when p.classification='Water-Deficit' then 1 end) water_deficit,
    round(100.0*sum(case when p.classification='Water-Deficit' then 1 else 0 end)/count(p.prediction_id),2) stress_percent,
    avg(p.stress_score) average_score,avg(p.processing_time_ms) average_ms,min(s.timestamp) earliest,max(s.timestamp) latest,
    s.data_source data_source {JOIN} {f[0]}"""
    return rows(
        c, sql + (" group by " + group + " order by bucket" if group else ""), f[1]
    )


def geo(records):
    return dict(
        type="FeatureCollection",
        features=[
            dict(
                type="Feature",
                geometry=dict(
                    type="Point", coordinates=[r["longitude"], r["latitude"]]
                ),
                properties={
                    k: r[k]
                    for k in (
                        "sample_id",
                        "plant_id",
                        "field_id",
                        "zone_id",
                        "timestamp",
                        "stress_score",
                        "classification",
                        "threshold_used",
                        "data_source",
                        "rover_id",
                    )
                },
            )
            for r in records
            if r["gps_fix"]
        ],
    )


def csv_bytes(records):
    buf = io.StringIO()
    w = csv.writer(buf)
    keys = list(records[0]) if records else ["sample_id"]
    w.writerow(keys)
    for r in records:
        vals = [dump(r[k]) if isinstance(r[k], (dict, list)) else r[k] for k in keys]
        w.writerow(
            [
                "'" + v
                if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                else v
                for v in vals
            ]
        )
    return buf.getvalue()
