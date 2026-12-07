import html
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium

from backend.schema import BANDS, C, W, Y
from backend.security import key

S = st.session_state
BASE = os.getenv("FARM_API_URL", "http://127.0.0.1:8000")
GREEN = "#248560"
RED = "#bf553e"
AMBER = "#d8a849"


def api(path, method="GET", params=None, body=None, raw=False, **kw):
    base = S.get("api_url", BASE).rstrip("/")
    token = S.get("api_key", "") or (key("ADMIN") if base == BASE else "")
    try:
        res = requests.request(
            method,
            base + "/api/v1/" + path,
            params=params,
            json=body,
            headers={"X-API-Key": token},
            timeout=(3, 180),
            allow_redirects=False,
            **kw,
        )
        if not res.ok:
            st.error(f"{res.status_code} · {res.text[:650]}")
            st.stop()
        return res.content if raw else res.json()
    except requests.RequestException:
        st.error(
            "Backend unavailable. Check the API address in Settings and that the backend is running."
        )
        st.stop()


def chart(fig, height=290):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=12, b=12),
        font=dict(family="Arial", size=12),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h"),
        colorway=[GREEN, RED, AMBER, "#54849a"],
        hovermode="closest",
    )
    st.plotly_chart(
        fig,
        width="stretch",
        config={"displaylogo": False, "displayModeBar": S.get("tools", False)},
    )


def table(data):
    st.dataframe(pd.DataFrame(data), width="stretch", hide_index=True)


def fmt(v, places=2):
    return "—" if v is None else f"{v:.{places}f}"


def metrics(items):
    for col, (name, value) in zip(st.columns(len(items)), items):
        with col.container(border=True):
            st.metric(name, value)


def simple(rows):
    cols = [
        "sample_id",
        "plant_id",
        "timestamp",
        "field_id",
        "zone_id",
        "stress_score",
        "threshold_used",
        "classification",
        "verified_condition",
        "model_version",
        "data_source",
        "processing_time_ms",
    ]
    table([{k: r.get(k) for k in cols} for r in rows])


def export_button(kind, params, fmt="csv"):
    if st.button("Prepare " + kind + " export", key="prepare" + kind):
        content = api("export/" + kind, params=params | {"format": fmt}, raw=True)
        st.download_button(
            "Download " + kind,
            content,
            kind + "." + ("json" if kind in ("geojson", "project-report") else fmt),
            key="download" + kind,
        )


def classified_map(data, keyname, small=False):
    valid = [r for r in data if r["gps_fix"]]
    if not valid:
        st.info("No GPS fixes in this selection.")
        return
    coords = [[r["latitude"], r["longitude"]] for r in valid]
    m = folium.Map(location=coords[0], tiles=None, zoom_start=18, control_scale=True)
    folium.TileLayer("OpenStreetMap", show=not small).add_to(m)
    if all(r["data_source"] == "simulation" for r in valid):
        footprints = folium.FeatureGroup(name="Simulated zone extents").add_to(m)
        groups = {}
        for row in valid:
            groups.setdefault((row["field_id"], row["zone_id"]), []).append(
                [row["latitude"], row["longitude"]]
            )
        for (field, zone), xy in groups.items():
            folium.Rectangle(
                [np.min(xy, axis=0).tolist(), np.max(xy, axis=0).tolist()],
                color="#71977b",
                weight=1,
                fill=True,
                fill_color="#a5c493",
                fill_opacity=0.3,
                tooltip=html.escape(f"{field} / {zone} · simulated sample extent"),
            ).add_to(footprints)
    cluster = MarkerCluster(
        name="Sampling points", disable_clustering_at_zoom=18, max_cluster_radius=35
    ).add_to(m)
    route = folium.FeatureGroup(name="Sampling routes", show=False).add_to(m)
    heat = []
    paths = {}
    for r in sorted(valid, key=lambda s: s["timestamp"]):
        xy = [r["latitude"], r["longitude"]]
        paths.setdefault((r["field_id"], r["rover_id"]), []).append(xy)
        lab = r["classification"] or "Unclassified"
        color = {C: GREEN, Y: RED}.get(lab, "#778078")
        tip = "<br>".join(
            html.escape(str(t))
            for t in [
                r["plant_id"],
                lab,
                r["timestamp"],
                "Score "
                + fmt(r["stress_score"])
                + " · threshold "
                + fmt(r["threshold_used"]),
                str(xy),
            ]
        )
        folium.CircleMarker(
            xy, radius=6, color=color, fill=True, fill_opacity=0.9, tooltip=tip
        ).add_to(cluster)
        if lab == Y:
            heat.append(xy)
    for path in paths.values():
        if len(path) > 1:
            folium.PolyLine(path, color=GREEN, weight=2).add_to(route)
    if heat:
        HeatMap(heat, name="Sampled stress density", show=False, radius=17).add_to(m)
    # Load Leaflet and plugins locally so GPS points still render without tile access.
    host = S.get("api_url", BASE).rstrip("/") + "/map-assets/"
    m.default_js = [
        ("leaflet", host + "leaflet.js"),
        ("jquery", host + "jquery.min.js"),
    ]
    m.default_css = [("leaflet", host + "leaflet.css")]
    cluster.default_js = [("cluster", host + "leaflet.markercluster.js")]
    cluster.default_css = [
        ("cluster", host + "MarkerCluster.css"),
        ("cluster-default", host + "MarkerCluster.Default.css"),
    ]
    for layer in m._children.values():
        if isinstance(layer, HeatMap):
            layer.default_js = [("heat", host + "leaflet-heat.js")]
    m.fit_bounds(
        [np.min(coords, axis=0).tolist(), np.max(coords, axis=0).tolist()], max_zoom=19
    )
    folium.LayerControl().add_to(m)
    st_folium(
        m,
        key=keyname,
        height=240 if small else 480,
        use_container_width=True,
        returned_objects=[],
    )
    st.caption(
        "🟢 Control　🔴 Water-Deficit　⚪ Unclassified · Density represents sampled observations."
    )


def plot_spectra(rows, field, unit):
    fig = go.Figure()
    for label, d in rows:
        if d is not None:
            fig.add_scatter(
                x=W, y=[d.get(b) for b in BANDS], mode="lines+markers", name=label
            )
    fig.update_xaxes(title="Wavelength (nm)")
    fig.update_yaxes(title=unit)
    chart(fig)


def gauge(row):
    if row.get("stress_score") is not None:
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=row["stress_score"],
                number={"valueformat": ".3f"},
                gauge=dict(
                    axis=dict(range=[0, 1]),
                    bar=dict(color=RED if row["classification"] == Y else GREEN),
                    threshold=dict(
                        value=row["threshold_used"], line=dict(color=AMBER, width=4)
                    ),
                ),
            )
        )
        chart(fig, 190)
