"""A candidate carries its own frozen, plant-disjoint validation observations."""

import json

import numpy as np
from fastapi import HTTPException
from ml.pipeline import metrics

from backend.schema import BANDS, Y
from backend.service import artifact, config, current, model, one
from backend.store import dump, now, rows, uid
from ml.pipeline import splits


def eligible(c, src, m):
    if not m:
        return []
    a = artifact(m["model_path"])
    excluded = set(a["excluded"])
    data = rows(
        c,
        "select s.plant_id,s.calibrated,v.verified_condition from samples s join verified_outcomes v using(sample_id) where s.data_source=? and s.calibrated is not null order by s.plant_id,s.sample_id",
        (src,),
    )
    return [r for r in data if r["plant_id"] not in excluded]


def record(
    c,
    src,
    m,
    status,
    reason,
    old,
    base,
    candidate=None,
    approved=None,
    curve=None,
    val=None,
    ntrain=0,
    before=None,
    after=None,
):
    tid = uid()
    cfg = config(c, src)
    val = val or {}
    c.execute(
        "insert into threshold_history values(" + ",".join("?" * 17) + ")",
        (
            tid,
            m["model_version"] if m else "",
            src,
            old,
            candidate,
            approved,
            cfg.objective,
            ntrain,
            len(val.get("y", [])),
            dump(before or {}),
            dump(after or {}),
            dump(curve or []),
            status,
            reason,
            now(),
            base,
            dump(val),
        ),
    )
    return dict(threshold_id=tid, status=status, reason=reason, candidate=candidate)


def optimize(c, src):
    m = model(c, src)
    cfg = config(c, src)
    t, base = current(c, src, m)
    data = eligible(c, src, m)

    def reject(reason):
        return record(c, src, m, "rejected", reason, t, base)

    if len(data) < cfg.minimum:
        return reject("Insufficient independent labels")
    y = np.array([int(r["verified_condition"] == Y) for r in data])
    if np.bincount(y, minlength=2).min() < cfg.per_class:
        return reject("Insufficient class representation")
    try:
        tr, va = splits(y, np.array([r["plant_id"] for r in data]), 2, 51)
    except ValueError:
        return reject("Cannot form plant-disjoint, two-class subsets")
    if (
        min(
            np.bincount(y[tr], minlength=2).min(), np.bincount(y[va], minlength=2).min()
        )
        < cfg.per_class
    ):
        return reject("Too few samples per class in an independent partition")
    a = artifact(m["model_path"])
    x = [[json.loads(r["calibrated"])[k] for k in BANDS[:-1]] for r in data]
    scores = a["pipeline"].predict_proba(x)[:, 1]
    curve = [
        dict(threshold=float(k), **metrics(y[tr], scores[tr], k))
        for k in np.round(np.arange(cfg.low, cfg.high + 1e-10, cfg.step), 6)
    ]
    valid = [
        r
        for r in curve
        if abs(r["threshold"] - t) <= cfg.max_change + 1e-10
        and r["accuracy"] >= cfg.accuracy
        and r["precision"] >= cfg.precision
    ]
    if not valid:
        return reject("No candidates met optimization constraints")
    k = max(valid, key=lambda r: (r[cfg.objective], -abs(t - r["threshold"])))[
        "threshold"
    ]
    val = dict(y=y[va].tolist(), scores=scores[va].tolist(), settings=cfg.model_dump())
    return record(
        c,
        src,
        m,
        "proposed",
        "Awaiting independent validation",
        t,
        base,
        k,
        curve=curve,
        val=val,
        ntrain=len(tr),
    )


def validate(c, src, tid, apply=False):
    m = model(c, src)
    r = one(
        c,
        "select * from threshold_history where threshold_id=? and data_source=?",
        (tid, src),
    )
    t, base = current(c, src, m)
    cfg = config(c, src)
    if (
        not m
        or r["model_version"] != m["model_version"]
        or base != r["base_version"]
        or r["update_status"] not in ("validated", "proposed")
    ):
        raise HTTPException(409, "Expired or resolved candidate")
    v = json.loads(r["validation_data"])
    k = r["candidate_threshold"]
    if v["settings"] != cfg.model_dump():
        raise HTTPException(409, "Settings changed; run a new batch")
    before = metrics(v["y"], v["scores"], t)
    after = metrics(v["y"], v["scores"], k)
    passed = (
        after[cfg.objective] > before[cfg.objective] + 1e-12
        and after["precision"] >= cfg.precision
        and after["accuracy"] >= cfg.accuracy
    )
    status = ("approved" if apply else "validated") if passed else "rejected"
    reason = (
        "Independent holdout improved and passed constraints"
        if passed
        else "No qualifying improvement on independent validation plants"
    )
    c.execute(
        "update threshold_history set update_status=?,rejection_reason=?,approved_threshold=?,before_metrics=?,after_metrics=? where threshold_id=?",
        (
            status,
            reason,
            k if status == "approved" else None,
            dump(before),
            dump(after),
            tid,
        ),
    )
    return dict(status=status, reason=reason, before=before, after=after)


def rollback(c, src):
    m = model(c, src)
    t, base = current(c, src, m)
    if base == "initial":
        raise HTTPException(409, "No approved threshold to roll back")
    r = one(c, "select * from threshold_history where threshold_id=?", (base,))
    if r["update_status"] == "rollback":
        target = json.loads(r["validation_data"]).get("restored_version", "initial")
        if target == "initial":
            raise HTTPException(409, "Already at initial threshold")
        r = one(c, "select * from threshold_history where threshold_id=?", (target,))
    if r["update_status"] == "baseline":
        raise HTTPException(409, "Model is at its activation baseline")
    target = r["base_version"]
    if target != "initial":
        prev = one(c, "select * from threshold_history where threshold_id=?", (target,))
        if prev["update_status"] == "rollback":
            target = json.loads(prev["validation_data"]).get(
                "restored_version", "initial"
            )
    return record(
        c,
        src,
        m,
        "rollback",
        "Operator restored previous threshold",
        t,
        base,
        approved=r["previous_threshold"],
        val={"restored_version": target},
    )
