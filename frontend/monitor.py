import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from ui import (
    GREEN,
    RED,
    S,
    api,
    chart,
    classified_map,
    export_button,
    fmt,
    gauge,
    metrics,
    plot_spectra,
    simple,
    table,
)

from backend.schema import BANDS, C, W, Y
from ml.pipeline import Features


def overview(f):
    o = api("dashboard/overview", params=f)
    z = api("map/zones", params=f)
    tr = api("dashboard/trends", params=f)
    metrics(
        [
            ("Spectral samples", o["samples"]),
            ("Unique plants", o["plants"]),
            ("Water-deficit samples", o["water_deficit"]),
            ("Stress prevalence", fmt(o["stress_percent"], 1) + "%"),
        ]
    )
    a, b = st.columns([1, 1.65])
    with a.container(border=True):
        st.subheader("Crop condition")
        counts = [
            o["control"],
            o["water_deficit"],
            o["samples"] - o["control"] - o["water_deficit"],
        ]
        if sum(counts):
            fig = go.Figure(
                go.Pie(
                    labels=[C, Y, "Unclassified"],
                    values=counts,
                    hole=0.72,
                    marker_colors=[GREEN, RED, "#a7afa7"],
                    sort=False,
                    textinfo="none",
                )
            )
            fig.add_annotation(
                text=str(sum(counts)), showarrow=False, font_size=30, x=0.5, y=0.5
            )
            chart(fig, 220)
        else:
            st.info("No samples in this selection.")
    with b.container(border=True):
        st.subheader("Stress by field zone")
        if z:
            fig = go.Figure()
            for k, l, color in [("control", C, GREEN), ("water_deficit", Y, RED)]:
                fig.add_bar(
                    name=l,
                    x=[r["bucket"] for r in z],
                    y=[r[k] for r in z],
                    marker_color=color,
                )
            fig.update_layout(barmode="stack")
            chart(fig, 220)
        else:
            st.caption("Zone counts appear after ingestion.")
    metrics(
        [
            ("Active model", o["model"] or "Unavailable"),
            ("Decision threshold", fmt(o["threshold"])),
            ("Mean inference", fmt(o["average_ms"]) + " ms"),
            ("Rover", "Connected" if api("rover/status")["connected"] else "Offline"),
        ]
    )
    st.caption(
        f"Latest observation per plant · {o['control_plants']} Control · {o['water_deficit_plants']} Water-Deficit"
    )
    st.caption("Latest measurement · " + str(o["latest"] or "No measurements"))
    a, b = st.columns(2)
    with a.container(border=True):
        st.subheader("Stress detection trend")
        if tr:
            chart(
                px.line(
                    pd.DataFrame(tr),
                    x="bucket",
                    y="stress_percent",
                    markers=True,
                    labels={
                        "bucket": "Date (UTC)",
                        "stress_percent": "Classified samples under stress (%)",
                    },
                ),
                240,
            )
    with b.container(border=True):
        st.subheader("Sampling locations")
        classified_map(api("map/points", params=f), "overview-map", True)
    st.subheader("Latest predictions")
    simple(api("predictions", params=f | {"limit": 6}))
    h = api("threshold/metrics", params={"source": f["source"]})
    st.caption(
        "Latest threshold update · "
        + (h.get("update_status", "No learning batch yet"))
        + " "
        + h.get("timestamp", "")
    )


def live(f):
    auto = st.toggle("Auto-refresh", value=True)

    @st.fragment(run_every=S.get("refresh", 10) if auto else None)
    def panel():
        rows = api("samples", params=f | {"limit": 1})
        rover = api("rover/status")
        if f["source"] == "live_rover" and not rover["connected"]:
            st.warning(
                "No current rover heartbeat. Displayed measurements retain their acquisition timestamps."
            )
        if not rows:
            st.info("Waiting for the first sample in this source.")
            return
        r = rows[0]
        st.caption("Last measurement · " + r["timestamp"])
        metrics(
            [
                ("Latest condition", r["classification"] or "Unclassified"),
                ("Stress score", fmt(r["stress_score"])),
                ("Applied threshold", fmt(r["threshold_used"])),
                ("Inference", fmt(r["processing_time_ms"]) + " ms"),
            ]
        )
        plot_spectra([(r["plant_id"], r["spectral_data"])], "", r["measurement_type"])
        st.json(
            {
                k: r[k]
                for k in (
                    "sample_id",
                    "plant_id",
                    "latitude",
                    "longitude",
                    "gps_fix",
                    "rover_id",
                    "validation_status",
                )
            }
        )
        st.json(rover)

    panel()


def spectral(f):
    rows = api("samples", params=f | {"limit": 500})
    if not rows:
        st.info("No spectra available.")
        return
    by = {r["sample_id"]: r for r in rows}
    selected = st.multiselect(
        "Compare samples (latest 500)", list(by), default=list(by)[:1]
    )
    for unit in ("reflectance", "raw_counts"):
        picks = [
            (i, by[i]["spectral_data"])
            for i in selected
            if by[i]["measurement_type"] == unit
        ]
        if picks:
            plot_spectra(picks, "", unit)
    cal = [
        (i, by[i]["calibrated"])
        for i in selected
        if by[i]["measurement_type"] == "raw_counts" and by[i]["calibrated"]
    ]
    if cal:
        st.subheader("After reference calibration")
        plot_spectra(cal, "", "Reflectance")
    if selected:
        r = by[selected[0]]
        if r["calibrated"]:
            st.subheader("Preprocessed spectrum")
            x = [[r["calibrated"][k] for k in BANDS[:-1]]]
            st.caption("Smoothed and SNV-normalized · unitless")
            chart(
                px.line(
                    x=W[:-1],
                    y=Features().transform(x)[0, :17],
                    labels={"x": "Wavelength (nm)", "y": "SNV"},
                )
            )
    st.subheader("Mean spectrum by predicted condition")
    av = api("dashboard/spectral-analysis", params=f)
    for unit in sorted({a["unit"] for a in av}):
        plot_spectra(
            [
                (a["classification"], dict(zip(BANDS, a["mean"])))
                for a in av
                if a["unit"] == unit
            ],
            "",
            unit,
        )
    from models_ui import importance

    importance(f)
    export_button("samples", f)


def verification(r):
    rid = r["sample_id"]
    st.subheader("Independent verification")
    if r["verified_condition"]:
        st.write(r["verified_condition"], "·", r["verification_method"])
        st.caption(r["notes"])
    else:
        with st.form("verification"):
            lab = st.selectbox("Verified condition", [C, Y])
            method = st.selectbox(
                "Evidence",
                [
                    "field observation",
                    "water treatment log",
                    "laboratory measurement",
                    "dataset label",
                ],
            )
            name = st.text_input("Verified by")
            note = st.text_area("Notes")
            if st.form_submit_button("Save verification"):
                api(
                    "samples/" + rid + "/verify",
                    "POST",
                    body=dict(
                        verified_condition=lab,
                        verification_method=method,
                        verified_by=name,
                        notes=note,
                    ),
                )
                st.rerun()


def predictions(f):
    query = st.text_input("Search by plant or sample ID")
    page = st.number_input("Page", 1, step=1)
    rows = api(
        "predictions",
        params=f | {"search": query, "offset": (page - 1) * 50, "limit": 50},
    )
    simple(rows)
    export_button("predictions", f | {"search": query})
    if not rows:
        return
    rid = st.selectbox("Inspect prediction", [r["sample_id"] for r in rows])
    r = next(i for i in rows if i["sample_id"] == rid)
    a, b = st.columns(2)
    with a:
        st.subheader(r["classification"])
        gauge(r)
        st.caption("Amber line marks the applied threshold.")
    with b:
        verification(r)
    with st.expander("Prediction details"):
        st.json(r)


def mapping(f):
    st.subheader("Sampling route")
    classified_map(api("map/points", params=f), "field-map")
    st.subheader("Offline field zones")
    z = api("map/zones", params=f)
    if z:
        cols = st.columns(min(4, len(z)))
        for i, item in enumerate(z):
            with cols[i % len(cols)].container(border=True):
                st.write(item["bucket"])
                st.metric("Sampled stress", fmt(item["stress_percent"], 1) + "%")
                st.caption(f"{item['samples']} samples · {item['plants']} plants")
        choice = st.selectbox("Inspect zone", ["All"] + [x["bucket"] for x in z])
        d = pd.DataFrame([x for x in z if choice in ("All", x["bucket"])])
        chart(
            px.bar(
                d,
                x="bucket",
                y="stress_percent",
                color="stress_percent",
                range_color=[0, 100],
                color_continuous_scale=["#b9d9b7", RED],
                labels={"bucket": "Field / zone", "stress_percent": "Stress (%)"},
            )
        )
        table(d)
    export_button("geojson", f)


def reports(f):
    typ = st.radio(
        "Records",
        [
            "Samples",
            "Predictions",
            "Verified outcomes",
            "Threshold updates",
            "Model training",
        ],
        horizontal=True,
    )
    if typ in ("Threshold updates", "Model training"):
        table(
            api("threshold/history", params={"source": f["source"]})
            if typ == "Threshold updates"
            else [
                r
                for r in api("models")
                if r["dataset_source"]
                == ("simulation" if f["source"] == "simulation" else "dataset")
            ]
        )
    else:
        pg = st.number_input("History page", 1, step=1)
        r = api(
            "verified" if typ == "Verified outcomes" else typ.lower(),
            params=f | dict(offset=(pg - 1) * 100, limit=100),
        )
        simple(r)
        if typ == "Samples" and r:
            with st.expander("Verify a historical sample"):
                rid = st.selectbox("Sample to verify", [row["sample_id"] for row in r])
                verification(next(row for row in r if row["sample_id"] == rid))
    for kind in [
        "samples",
        "predictions",
        "threshold-history",
        "geojson",
        "project-report",
    ]:
        export_button(kind, f, S.get("export_fmt", "csv"))
